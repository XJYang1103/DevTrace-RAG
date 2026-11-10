"""使用本地 FlashRAG 的 Config 和 DenseRetriever，复用现有索引评价同一批问题。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import faiss
import numpy as np


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--verify", action="store_true", help="与原文直接编码的 FAISS 查询结果对照")
    parser.add_argument("--output-dir", type=Path, default=root / "results/flashrag_dense_dev_v0")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("结果目录已存在；请先阅读已有结果，或指定新的 --output-dir")

    index_dir = root / "indexes/cuda_memory_bge_m3_flat"
    baseline_dir = root / "results/bm25_dev_v0"
    saved = json.loads((index_dir / "config.json").read_text(encoding="utf-8"))
    baseline = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
    corpus_bytes = (index_dir / "corpus.jsonl").read_bytes()
    corpus_hash = hashlib.sha256(corpus_bytes).hexdigest()
    expected = baseline["inputs_sha256"][baseline["config"]["corpus"]]
    if corpus_hash != saved["corpus_sha256"] or corpus_hash != expected:
        raise ValueError("索引语料副本与 BM25 基线不一致。")
    if not saved["normalize_embeddings"]:
        raise ValueError("本轮 FlashRAG STEncoder 使用归一化向量，需要匹配的文档索引。")
    corpus = read_jsonl(index_dir / "corpus.jsonl")
    cases = read_jsonl(baseline_dir / "topk.jsonl")
    queries = [case["question"]["query"] for case in cases]

    # 缓存和 Windows 路径适配副本都在临时目录，退出时自动清理。
    with tempfile.TemporaryDirectory(prefix="devtrace_flashrag_") as temp:
        temp_dir = Path(temp)
        os.environ["HF_DATASETS_CACHE"] = str(temp_dir / "datasets")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


        import flashrag
        from flashrag.config import Config
        from flashrag.utils import get_retriever
        from flashrag.retriever.utils import parse_query


        # 框架使用 faiss.read_index；临时 ASCII 路径副本绕开 Windows 中文路径问题。
        index_bytes = (index_dir / "index.faiss").read_bytes()
        temporary_index = temp_dir / "index.faiss"
        temporary_index.write_bytes(index_bytes)
        config = Config(str(root / "configs/flashrag_dense_dev_v0.yaml"), config_dict={
            "index_path": str(temporary_index),
            "corpus_path": str(index_dir / "corpus.jsonl"),
            "retrieval_model_path": saved["model_path"],
            "retrieval_query_max_length": saved["max_seq_length"],
        })
        if parse_query(config["retrieval_method"], queries, config["instruction"]) != queries:
            raise ValueError("BGE-M3 本轮应使用原文查询，不应添加前缀。")


        # ****核心接入：框架负责加载语料、索引、编码器并执行检索。
        """
        retriever = get_retriever(config)： 读取配置

        results, scores = retriever.batch_search(queries,return_score=True)  批量检索

        """
        retriever = get_retriever(config)
        if retriever.index.ntotal != len(corpus) or retriever.index.d != saved["dimension"]:
            raise ValueError("索引数量、维度与语料不匹配。")
        # 当前 fork 的 STEncoder 未将 max_length 写入模型，在项目入口显式设置。
        retriever.encoder.model.max_seq_length = config["retrieval_query_max_length"]
        retriever.encoder.model.to(args.device)


        results, scores = retriever.batch_search(queries, 
        return_score=True)


        print("FlashRAG:", flashrag.__file__)
        print(f"Retriever: {type(retriever).__name__}; queries={len(results)}; Top-K=3")

        verified = None
        if args.verify:
            # 仅用于本轮框架适配检查；正常运行不需要重复编码问题。
            vectors = retriever.encoder.model.encode(
                queries, batch_size=8, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
            reference = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
            reference_scores, positions = reference.search(np.ascontiguousarray(vectors, dtype=np.float32), 3)
            expected_ids = [[corpus[int(i)]["id"] for i in row] for row in positions]
            actual_ids = [[record["id"] for record in row] for row in results]
            verified = expected_ids == actual_ids and bool(np.allclose(scores, reference_scores, rtol=1e-5, atol=1e-6))
            if not verified:
                raise ValueError("FlashRAG 与原文直接编码检索结果不一致。")
            print("Same Top-3 and close scores as direct FAISS:", verified)

        rows = []
        for case, top_records, top_scores in zip(cases, results, scores):
            gold = set(case["question"]["gold_chunk_ids"])
            top_ids = [record["id"] for record in top_records]
            if not gold or not gold <= {record["id"] for record in corpus}:
                raise ValueError("标准证据为空或不在语料中。")
            row = {
                "group": case["group"], "question": case["question"],
                "top_k": [{"rank": rank, "id": record["id"], "score": float(score)}
                          for rank, (record, score) in enumerate(zip(top_records, top_scores), start=1)],
                "recall_1": len(gold & set(top_ids[:1])) / len(gold),
                "recall_3": len(gold & set(top_ids)) / len(gold),
            }
            rows.append(row)
            print(f"{case['question']['id']}: " + " -> ".join(x.removeprefix("pt214-cuda-memory-") for x in top_ids))

        summary = {}
        for group in baseline["config"]["evaluation_sets"]:
            selected = [row for row in rows if row["group"] == group]
            if selected:
                summary[group] = {"count": len(selected), **{
                    key: sum(row[key] for row in selected) / len(selected)
                    for key in ["recall_1", "recall_3"]}}
                print(f"{group}: Recall@1={summary[group]['recall_1']:.3f}, Recall@3={summary[group]['recall_3']:.3f}")
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "topk.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        write_json(args.output_dir / "summary.json", summary)
        write_json(args.output_dir / "manifest.json", {
            "status": "development_only_labels_keep_original_review_status",
            "flashrag_source": flashrag.__file__, "device": args.device,
            "retriever": type(retriever).__name__, "config_file": "configs/flashrag_dense_dev_v0.yaml",
            "model_path": saved["model_path"], "max_seq_length": saved["max_seq_length"],
            "normalize_embeddings": True, "use_fp16": False, "query_instruction": "",
            "retrieval_topk": 3, "index_path": str(index_dir / "index.faiss"),
            "corpus_sha256": corpus_hash, "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "cases_sha256": hashlib.sha256((baseline_dir / "topk.jsonl").read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256((root / "configs/flashrag_dense_dev_v0.yaml").read_bytes()).hexdigest(),
            "direct_faiss_check_passed": verified,
            "excluded_cases": "results/bm25_dev_v0/excluded.jsonl",
        })
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
