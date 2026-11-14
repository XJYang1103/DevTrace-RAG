"""服务生命周期内复用的 FlashRAG 检索器及可选重排模型。"""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter


def load_runtime_settings(root):
    return json.loads((Path(root) / "configs/devtrace_runtime.json").read_text(encoding="utf-8"))


class ResidentRetriever:
    def __init__(self, root, device="cpu", index_dir=None, reranker_device=None):
        self.resources = ExitStack()
        self.root, self.device = Path(root), device
        self.reranker_device = reranker_device or device
        started = perf_counter()
        try:
            self.execution = load_runtime_settings(self.root)
            self.index_dir = self.root / (index_dir or self.execution["index_dir"])
            use_fp16 = device == "cuda" and self.execution["use_fp16_on_cuda"]
            self.settings = json.loads((self.index_dir / "config.json").read_text(encoding="utf-8"))
            corpus = (self.index_dir / "corpus.jsonl").read_bytes()
            self.corpus = [json.loads(line) for line in corpus.decode("utf-8").splitlines() if line.strip()]
            if hashlib.sha256(corpus).hexdigest() != self.settings["corpus_sha256"]:
                raise ValueError("索引语料指纹不匹配。")
            local = json.loads((self.root / "configs/local_models.json").read_text(encoding="utf-8"))
            self.embedding_path = (self.root / local["embedding_model_path"]).resolve()
            self.reranker_path = (self.root / local["reranker_model_path"]).resolve()
            self.temp_dir = self.resources.enter_context(tempfile.TemporaryDirectory(prefix="devtrace_service_"))
            staged = Path(self.temp_dir) / "index"
            shutil.copytree(self.index_dir, staged)
            os.environ["HF_DATASETS_CACHE"] = str(Path(self.temp_dir) / "datasets")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from flashrag.config import Config
            from flashrag.utils import get_retriever
            common = {"corpus_path": str(staged / "corpus.jsonl"), "retrieval_topk": 5, "silent_retrieval": True,
                "retrieval_device": device, "bm25_mmap": False}
            entries = [
                {**common, "retrieval_method": "bm25", "index_path": str(staged / "bm25"), "bm25_backend": "bm25s"},
                {**common, "retrieval_method": "m3", "index_path": str(staged / "dense.faiss"),
                 "retrieval_model_path": str(self.embedding_path), "use_sentence_transformer": True, "instruction": None},
            ]
            config = Config(str(self.root / "configs/flashrag_dense_dev_v0.yaml"), config_dict={
                "use_multi_retriever": True, "retrieval_query_max_length": self.settings["max_seq_length"],
                "retrieval_model_path": str(self.embedding_path),
                "retrieval_device": device,
                "bm25_mmap": False,
                "retrieval_use_fp16": use_fp16,
                "retrieval_batch_size": self.execution["retrieval_batch_size"],
                "multi_retriever_setting": {"merge_method": "rrf", "topk": 3, "retriever_list": entries},
            })
            self.retriever = get_retriever(config)
            bm25, dense = self.retriever.retriever_list
            for array in bm25.searcher.scores.values():
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    self.resources.callback(mapping.close)
            bm25.searcher.backend = "numpy"
            if dense.index.ntotal != self.settings["count"] or dense.index.d != self.settings["dimension"]:
                raise ValueError("FAISS 数量或维度不匹配。")
            dense.encoder.model.max_seq_length = self.settings["max_seq_length"]
            dense.encoder.model.to(device)
            from devtrace.retrieval.evidence import EvidenceAssembler
            self.assembler = EvidenceAssembler(self.corpus, dense.encoder.model.tokenizer)
            self.reranker = None
            if (self.reranker_path / "model.safetensors").exists():
                import torch
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(str(self.reranker_path), device=self.reranker_device,
                    max_length=self.execution["reranker_max_length"],
                    activation_fn=torch.nn.Identity(), trust_remote_code=False, local_files_only=True,
                    model_kwargs={"torch_dtype": torch.float16 if self.reranker_device == "cuda" and self.execution["use_fp16_on_cuda"] else torch.float32})
            self.model_load_count = 1
            self.load_seconds = perf_counter() - started
        except BaseException as error:
            try:
                self.close()
            except OSError as cleanup_error:
                error.add_note(f"临时索引清理失败：{cleanup_error}")
            raise

    def prepare(self, candidate_depth, merge_topk):
        self.retriever.final_topk = merge_topk
        for retriever in self.retriever.retriever_list:
            retriever.topk = candidate_depth
        return self.retriever

    def close(self):
        self.retriever = None
        self.reranker = None
        self.resources.close()
