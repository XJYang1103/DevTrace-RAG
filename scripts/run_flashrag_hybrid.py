"""通过 FlashRAG 的 MultiRetrieverRouter 执行 BM25 + Dense + RRF 开发评价。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile

from run_flashrag_dense import read_jsonl, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=root / "results/flashrag_hybrid_dev_v0")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("结果目录已存在，请阅读已有结果或选择新的 --output-dir")

    dense_dir = root / "indexes/cuda_memory_bge_m3_flat"
    baseline_dir = root / "results/bm25_dev_v0"
    saved = json.loads((dense_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
    corpus_bytes = (dense_dir / "corpus.jsonl").read_bytes()
    corpus_hash = hashlib.sha256(corpus_bytes).hexdigest()
    if corpus_hash != saved["corpus_sha256"] or corpus_hash != manifest["inputs_sha256"][manifest["config"]["corpus"]]:
        raise ValueError("两路语料与原基线不一致。")
    corpus = read_jsonl(dense_dir / "corpus.jsonl")
    cases = read_jsonl(baseline_dir / "topk.jsonl")
    dense_baseline = read_jsonl(root / "results/flashrag_dense_dev_v0/topk.jsonl")
    queries = [case["question"]["query"] for case in cases]
    if [case["question"] for case in cases] != [case["question"] for case in dense_baseline]:
        raise ValueError("Dense 基线的问题或标注不一致。")

    with tempfile.TemporaryDirectory(prefix="devtrace_hybrid_") as temp, ExitStack() as resources:
        temp_dir = Path(temp)
        os.environ["HF_DATASETS_CACHE"] = str(temp_dir / "datasets")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import bm25s
        import Stemmer
        import yaml
        import flashrag
        from flashrag.config import Config
        from flashrag.utils import get_retriever

        # 旧练习索引没有保存框架要求的 tokenizer 文件，在临时目录生成兼容索引。
        # 参数沿用原 BM25 基线；不覆盖用户的旧索引。
        tokenizer = bm25s.tokenization.Tokenizer(stopwords="en", stemmer=Stemmer.Stemmer("english"))
        tokens = tokenizer.tokenize([record["contents"] for record in corpus], return_as="tuple", show_progress=False)
        bm25 = bm25s.BM25(**manifest["config"]["bm25"])
        bm25.index(tokens, show_progress=False)
        bm25_path = temp_dir / "bm25"
        bm25.save(bm25_path)
        tokenizer.save_vocab(bm25_path)
        tokenizer.save_stopwords(bm25_path)
        dense_path = temp_dir / "index.faiss"
        dense_path.write_bytes((dense_dir / "index.faiss").read_bytes())

        hybrid_config = yaml.safe_load((root / "configs/flashrag_hybrid_dev_v0.yaml").read_text(encoding="utf-8"))
        entries = hybrid_config["multi_retriever_setting"]["retriever_list"]
        for entry in entries:
            entry["corpus_path"] = str(dense_dir / "corpus.jsonl")
            entry["silent_retrieval"] = True
            entry["index_path"] = str(bm25_path if entry["retrieval_method"] == "bm25" else dense_path)
        entries[1]["retrieval_model_path"] = saved["model_path"]
        hybrid_config.update({"retrieval_model_path": saved["model_path"],
                              "retrieval_query_max_length": saved["max_seq_length"]})
        config = Config(str(root / "configs/flashrag_dense_dev_v0.yaml"), config_dict=hybrid_config)

        # 与单路使用同一接口；配置决定返回的是多检索器路由对象。
        retriever = get_retriever(config)
        bm25_retriever, dense_retriever = retriever.retriever_list
        # Windows 要先关闭 mmap 文件句柄，再由 TemporaryDirectory 删除临时索引。
        for array in bm25_retriever.searcher.scores.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                resources.callback(mapping.close)
        bm25_retriever.searcher.backend = "numpy"
        dense_retriever.encoder.model.max_seq_length = saved["max_seq_length"]
        dense_retriever.encoder.model.to(args.device)
        results, scores = retriever.batch_search(queries, return_score=True)
        if len(results) != len(cases) or any(len(row) != 3 for row in results):
            raise ValueError("框架未返回每道题的三条融合结果，请检查子检索器错误。")

        # 核对实际两路排名与原基线，并独立检查融合分数；复用路由器已编码的问题。
        bm25_docs, _ = bm25_retriever.batch_search(queries, return_score=True)
        # Dense 排名用已保存的同配置基线作为参照，不重复编码问题。
        rows = []
        for case, dense_case, bm25_row, result, score_row in zip(cases, dense_baseline, bm25_docs, results, scores):
            bm25_ids = [record["id"] for record in bm25_row]
            if bm25_ids != [record["id"] for record in case["top_k"]]:
                raise ValueError("框架 BM25 排名与原基线不同，请检查分词和索引参数。")
            expected_scores = {}
            for ranking in [case["top_k"], dense_case["top_k"]]:
                for rank, item in enumerate(ranking, start=1):
                    expected_scores[item["id"]] = expected_scores.get(item["id"], 0.0) + 1 / (60 + rank)
            # 允许框架采用不同的并列顺序，但不能漏掉分数更高的候选。
            actual_ids = [item["id"] for item in result]
            remaining = set(expected_scores)
            for chunk_id, score in zip(actual_ids, score_row):
                if chunk_id not in remaining or abs(score - expected_scores[chunk_id]) > 1e-10:
                    raise ValueError("融合候选或 RRF 分数与两路基线不一致。")
                if expected_scores[chunk_id] < max(expected_scores[x] for x in remaining) - 1e-10:
                    raise ValueError("融合排名与两路基线不一致。")
                remaining.remove(chunk_id)
            gold = set(case["question"]["gold_chunk_ids"])
            rows.append({"group": case["group"], "question": case["question"],
                         "top_k": [{"rank": rank, "id": item["id"], "score": float(score)}
                                   for rank, (item, score) in enumerate(zip(result, score_row), start=1)],
                         "recall_1": len(gold & set(actual_ids[:1])) / len(gold),
                         "recall_3": len(gold & set(actual_ids)) / len(gold)})
            print(f"{case['question']['id']}: " + " -> ".join(x.removeprefix("pt214-cuda-memory-") for x in actual_ids))

        summary = {}
        for group in manifest["config"]["evaluation_sets"]:
            selected = [row for row in rows if row["group"] == group]
            if selected:
                summary[group] = {"count": len(selected), **{
                    key: sum(row[key] for row in selected) / len(selected)
                    for key in ["recall_1", "recall_3"]}}
                print(group, summary[group])
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "topk.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        write_json(args.output_dir / "summary.json", summary)
        write_json(args.output_dir / "manifest.json", {
            "status": "development_only_labels_keep_original_review_status",
            "retriever": type(retriever).__name__, "flashrag_source": flashrag.__file__,
            "device": args.device, "model_path": saved["model_path"], "corpus_sha256": corpus_hash,
            "merge_method": "rrf", "rank_constant": 60, "candidate_depth_per_retriever": 3, "final_topk": 3,
            "bm25": manifest["config"]["bm25"], "bm25_index": "temporary_compatible_index_auto_cleaned",
            "baseline_agreement_check": True,
            "cases_sha256": hashlib.sha256((baseline_dir / "topk.jsonl").read_bytes()).hexdigest(),
            "dense_baseline_sha256": hashlib.sha256((root / "results/flashrag_dense_dev_v0/topk.jsonl").read_bytes()).hexdigest(),
            "hybrid_config_sha256": hashlib.sha256((root / "configs/flashrag_hybrid_dev_v0.yaml").read_bytes()).hexdigest(),
        })
    print("FlashRAG hybrid and baseline agreement: passed; temporary files cleaned.")
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
