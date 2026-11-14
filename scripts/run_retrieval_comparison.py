"""读取数据批次，建立新版索引，用 FlashRAG 比较 BM25、Dense 与 RRF。"""

import argparse
from datetime import date
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from check_data_batch import read_records, unique_ids
from run_flashrag_dense import write_json


def jsonl_text(records):
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def measure(gold, candidates, final_k, sufficient_sets=None):
    ids = [record["id"] for record in candidates]
    first_relevant = next((rank for rank, chunk_id in enumerate(ids[:final_k], 1) if chunk_id in gold), None)
    sufficient_sets = sufficient_sets if sufficient_sets is not None else [[chunk_id] for chunk_id in gold]
    return {
        "recall_1": len(gold & set(ids[:1])) / len(gold),
        "recall_3": len(gold & set(ids[:final_k])) / len(gold),
        "mrr_3": 1 / first_relevant if first_relevant else 0.0,
        "candidate_recall": len(gold & set(ids)) / len(gold),
        "evidence_set_hit_3": float(any(set(group) <= set(ids[:final_k]) for group in sufficient_sets)),
    }


def ranked_records(records, scores):
    return [{"rank": rank, "id": record["id"], "score": float(score)}
            for rank, (record, score) in enumerate(zip(records, scores), 1)]


def evaluate_saved_reranker(root, settings, device, config_path):
    """复用开发集候选，模型只加载一次；不重建索引、不修改原标注。"""
    base = root / settings["base_results"]
    index_dir = root / settings["index_dir"]
    output_dir, report = root / settings["output_dir"], root / settings["report"]
    if output_dir.exists() or report.exists():
        raise ValueError("回归结果已存在；请阅读已有结果或使用新的输出配置。")
    baseline_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    corpus_path = index_dir / "corpus.jsonl"
    expected = baseline_manifest["index_sha256"]["corpus.jsonl"]
    if hashlib.sha256(corpus_path.read_bytes()).hexdigest() != expected:
        raise ValueError("保存语料与基线指纹不一致，不能直接对照。")
    for name, digest in baseline_manifest["inputs_sha256"].items():
        if name.startswith("data/") and hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"基线数据已改变：{name}。请先重新固定基线。")
    corpus = read_records(root, [str(corpus_path)])
    unique_ids(corpus, "id")
    by_id = {record["id"]: record for record in corpus}
    scored = read_records(root, [str(base / "topk.jsonl")])
    excluded = read_records(root, [str(base / "excluded.jsonl")])
    unique_ids([row["question"] for row in scored + excluded], "id")
    if not scored or settings["final_topk"] != 3:
        raise ValueError("需要非空计分题及最终 Top-3。")
    local = json.loads((root / settings["local_models_config"]).read_text(encoding="utf-8"))
    model_path = root / local["reranker_model_path"]
    if not model_path.is_dir():
        raise ValueError("本地 Reranker 不存在，请检查模型路径配置。")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    if device == "cuda" and settings.get("gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"])
    from sentence_transformers import CrossEncoder
    sys.path.insert(0, str(root / "src"))
    from devtrace.retrieval.reranker import rerank_documents
    model = CrossEncoder(str(model_path), device=device, max_length=settings["max_length"],
                         activation_fn=torch.nn.Identity(), trust_remote_code=False, local_files_only=True,
                         model_kwargs={"torch_dtype": torch.float16 if settings.get("use_fp16", False) else torch.float32})
    rows, omitted, failures = [], [], []
    for original in scored + excluded:
        question = original["question"]
        gold = set(question["gold_chunk_ids"])
        candidates = original["methods"]["RRF"]["candidates"]
        ids = [item["id"] for item in candidates]
        if len(set(ids)) != len(ids) or not set(ids) <= by_id.keys() or not gold <= by_id.keys():
            raise ValueError("候选或标准证据 ID 重复/缺失。")
        sufficient = question.get("sufficient_evidence_sets")
        _, _, ranking = rerank_documents(question["query"], [by_id[i] for i in ids],
            [item["score"] for item in candidates], model_path, device, 3,
            max_length=settings["max_length"], model=model)
        ordered = [{"rank": item["rerank_rank"], "id": item["id"], "score": item["rerank_score"]}
                   for item in ranking["candidates"]]
        methods = dict(original["methods"])
        old_metrics = measure(gold, candidates, 3, sufficient) if gold else None
        new_metrics = measure(gold, ordered, 3, sufficient) if gold else None
        if gold and old_metrics["candidate_recall"] != new_metrics["candidate_recall"]:
            raise ValueError("重排改变了候选集合，不能按相同召回对照。")
        methods["RRF"] = {**methods["RRF"], "metrics": old_metrics}
        methods["RRF+Reranker"] = {"candidates": ordered, "top_k": ordered[:3], "metrics": new_metrics}
        row = {**original, "methods": methods, "reranking": ranking}
        (rows if gold else omitted).append(row)
        if gold and (new_metrics["mrr_3"] < 1 or new_metrics["evidence_set_hit_3"] < 1):
            groups = sufficient if sufficient is not None else [[chunk_id] for chunk_id in gold]
            complete_in_candidates = any(set(group) <= set(ids) for group in groups)
            stage = "候选缺少完整证据组" if not complete_in_candidates else (
                "候选证据已齐，但最终前三未保留完整证据组" if not new_metrics["evidence_set_hit_3"]
                else "完整证据已在前三，但首位非标准证据")
            failures.append({"question_id": question["id"], "query": question["query"], "stage": stage,
                "gold_chunk_ids": sorted(gold), "sufficient_evidence_sets": groups,
                "rrf_top3": ids[:3], "reranked_top3": [item["id"] for item in ordered[:3]],
                "before": old_metrics, "after": new_metrics})
        print(f"{question['id']}: reranked {len(ids)} candidates")
    keys = ["recall_1", "recall_3", "mrr_3", "candidate_recall", "evidence_set_hit_3"]
    summary = {"corpus_count": len(corpus), "scored": len(rows), "excluded": len(omitted), "methods": {}}
    for name in ["BM25", "Dense", "RRF", "RRF+Reranker"]:
        summary["methods"][name] = {key: sum(r["methods"][name]["metrics"][key] for r in rows) / len(rows)
                                     for key in keys}
    summary["paired_changes"] = {key: {
        "improved": sum(r["methods"]["RRF+Reranker"]["metrics"][key] > r["methods"]["RRF"]["metrics"][key] for r in rows),
        "regressed": sum(r["methods"]["RRF+Reranker"]["metrics"][key] < r["methods"]["RRF"]["metrics"][key] for r in rows),
    } for key in keys}
    output_dir.mkdir(parents=True)
    (output_dir / "topk.jsonl").write_text(jsonl_text(rows), encoding="utf-8")
    (output_dir / "excluded.jsonl").write_text(jsonl_text(omitted), encoding="utf-8")
    (output_dir / "failures.jsonl").write_text(jsonl_text(failures), encoding="utf-8")
    write_json(output_dir / "summary.json", summary)
    inputs = [root / config_path, root / settings["local_models_config"], corpus_path,
              base / "manifest.json", base / "topk.jsonl", base / "excluded.jsonl",
              root / "scripts/run_retrieval_comparison.py", root / "src/devtrace/retrieval/reranker.py"]
    write_json(output_dir / "manifest.json", {"status": "development_only_assistant_labels_not_independent_test",
        "settings": settings, "device": device, "model_path": str(model_path.resolve()),
        "inputs_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "model_weight_hash": "not_computed", "retrieval": "reuse_saved_rrf_candidate_union",
        "generation_api_calls": 0, "index_rebuilt": False})
    lines = ["# PyTorch 文档重排开发集回归", "", f"日期：{date.today().isoformat()}。助手审核标签；不是独立测试集。", "",
        f"语料 {len(corpus)} 条；计分 {len(rows)} 题；证据不足 {len(omitted)} 题保留结果、不计分。",
        "复用原基线每题的 RRF 完整候选并集；两路各 Top-5，重排前后最终均取 3 条。没有重建索引或调用回答 API。", "",
        "| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回 | 完整证据命中@3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, values in summary["methods"].items():
        lines.append(f"| {name} | " + " | ".join(f"{values[key]:.3f}" for key in keys) + " |")
    lines += ["", "候选召回率必须保持不变；重排只改变顺序，不补充缺失候选。完整证据命中按 sufficient_evidence_sets 判断，组内 AND、组间 OR。", "",
              "## 逐题变化", "", "| 指标 | 改善题数 | 下降题数 | 不变题数 |", "| --- | ---: | ---: | ---: |"]
    for key in ["recall_3", "mrr_3", "evidence_set_hit_3"]:
        change = summary["paired_changes"][key]
        lines.append(f"| {key} | {change['improved']} | {change['regressed']} | {len(rows)-change['improved']-change['regressed']} |")
    lines += ["", "## 重排后仍需处理的问题", ""]
    for stage in sorted({failure["stage"] for failure in failures}):
        lines.append(f"- {stage}：{sum(f['stage'] == stage for f in failures)} 题。逐题记录见 `{settings['output_dir']}/failures.jsonl`。")
    lines += ["", "## 输入、输出与调用路线", "", f"- 输入：`{settings['base_results']}/topk.jsonl`、`excluded.jsonl`、`{settings['index_dir']}/corpus.jsonl` 及本地 Reranker。",
              f"- 输出：`{settings['output_dir']}/summary.json`（汇总）、`topk.jsonl`（逐题排名）、`failures.jsonl`（失败阶段）、`excluded.jsonl`、`manifest.json`。",
              "- 调用：run_retrieval_comparison.py → evaluate_saved_reranker() → rerank_documents() → measure() → 保存结果。模型只加载一次。", "",
              "## 结论边界", "", "- 仅说明当前小规模开发集上的变化；不能据此宣称泛化提升或生成答案更正确。",
              "- 标签中的可替代证据并未穷尽；失败分类依据现有标签，不是模型错误原因的最终证明。",
              "- 不足证据题即使获得高分，也不表示可回答；本轮不做相似度阈值拒答。",
              "- 候选缺失应改进召回；候选有完整证据但 Top-3 不完整，应检查排序或上下文预算。"]
    lines += ["", "## 需要掌握与阅读入口", "",
        f"- 学会判断重排收益与退步：看 `{settings['output_dir']}/summary.json` 的 methods、paired_changes。",
        f"- 区分召回缺失和排序丢失：看 `{settings['output_dir']}/failures.jsonl` 的 stage、sufficient_evidence_sets、前后 Top-3。",
        "- 理解充分证据组：看 `data/eval/pytorch_docs_eval_dev_v4.jsonl` 的 gold_chunk_ids、sufficient_evidence_sets、expected_answer_points；组内共同需要，组间可替代。",
        "- 需要改参数时看本次配置；需要理解实现时只看 `scripts/run_retrieval_comparison.py` 的 measure()、evaluate_saved_reranker() 与 `src/devtrace/retrieval/reranker.py` 的 rerank_documents()。无需逐行阅读辅助代码。"]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Report:", report)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval_dev_v1.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    settings = json.loads((root / args.config).read_text(encoding="utf-8"))
    if settings.get("mode") == "rerank_saved":
        evaluate_saved_reranker(root, settings, args.device, args.config)
        return
    data = json.loads((root / settings["data_config"]).read_text(encoding="utf-8"))
    index_dir, output_dir, report_path = (root / settings[key] for key in ["index_dir", "output_dir", "report"])
    if any(path.exists() for path in [index_dir, output_dir, report_path]):
        parser.error("本轮目标已存在，请阅读已有结果；新实验应使用新的配置和输出路径。")
    corpus = read_records(root, data["corpus_files"])
    sources = read_records(root, data["source_files"])
    questions = read_records(root, data["evaluation_files"])
    corpus_ids = unique_ids(corpus, "id")
    source_ids = unique_ids(sources, "source_id")
    unique_ids(questions, "id")
    if {"corpus": len(corpus), "sources": len(sources), "questions": len(questions)} != data["expected_counts"]:
        raise ValueError("数据数量不符合批次清单。")
    for record in corpus:
        if not record.get("contents", "").strip() or record["source_id"] not in source_ids:
            raise ValueError("语料正文或来源关联无效。")
        if not set(record.get("additional_source_ids", [])) <= source_ids:
            raise ValueError("附加来源关联无效。")
    for q in questions:
        if q["annotation_status"] not in {"user_reviewed_relevance", "assistant_reviewed_relevance", "assistant_reviewed_no_sufficient_evidence", "assistant_reviewed_not_human_confirmed"}:
            raise ValueError(f"{q['id']} 尚未审核。")
        if len(q["gold_chunk_ids"]) != len(set(q["gold_chunk_ids"])) or not set(q["gold_chunk_ids"]) <= corpus_ids:
            raise ValueError("标准证据重复或缺失。")
        groups = q.get("sufficient_evidence_sets")
        if groups is not None and (any(not isinstance(group, list) or not group for group in groups)
                                   or {x for group in groups for x in group} != set(q["gold_chunk_ids"])):
            raise ValueError("充分证据组与 gold 不一致。")
    depth, final_k = settings["candidate_depth"], settings["final_topk"]
    if any(q.get("split") == "test" for q in questions):
        raise ValueError("开发对照入口不允许读取保留测试题；正式测试须使用独立验收流程并记录消耗状态。")
    if not 3 == final_k <= depth <= len(corpus) or settings["rrf_constant"] != 60:
        raise ValueError("本入口要求最终 Top-3、候选深度不超过语料数，并沿用框架 RRF 常数 60。")

    with tempfile.TemporaryDirectory(prefix="devtrace_v1_") as temp, ExitStack() as resources:
        temp_dir = Path(temp)
        os.environ["HF_DATASETS_CACHE"] = str(temp_dir / "datasets")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import bm25s
        import faiss
        import numpy as np
        import Stemmer
        import flashrag
        from flashrag.config import Config
        from flashrag.utils import get_retriever
        from flashrag.retriever.utils import parse_query
        if args.device == "cuda" and settings.get("gpu_memory_fraction"):
            import torch
            torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"])

        staged = temp_dir / "indexes"
        staged.mkdir()
        corpus_path = staged / "corpus.jsonl"
        corpus_path.write_text(jsonl_text(corpus), encoding="utf-8")
        tokenizer = bm25s.tokenization.Tokenizer(stopwords="en", stemmer=Stemmer.Stemmer("english"))
        tokens = tokenizer.tokenize([record["contents"] for record in corpus], return_as="tuple", show_progress=False)
        bm25 = bm25s.BM25(**settings["bm25"])
        bm25.index(tokens, show_progress=False)
        bm25_path = staged / "bm25"
        bm25.save(bm25_path)
        tokenizer.save_vocab(bm25_path)
        tokenizer.save_stopwords(bm25_path)
        dense_path = staged / "dense.faiss"
        # 先创建空索引，让框架加载一次模型，随后复用这个模型编码文档与问题。
        faiss.write_index(faiss.IndexFlatIP(settings["dimension"]), str(dense_path))
        common = {"corpus_path": str(corpus_path), "retrieval_topk": depth, "silent_retrieval": True}
        entries = [
            {**common, "retrieval_method": "bm25", "index_path": str(bm25_path), "bm25_backend": "bm25s"},
            {**common, "retrieval_method": "m3", "index_path": str(dense_path),
             "retrieval_model_path": settings["model_path"], "use_sentence_transformer": True, "instruction": None},
        ]
        config = Config(str(root / "configs/flashrag_dense_dev_v0.yaml"), config_dict={
            "retrieval_model_path": settings["model_path"], "index_path": str(dense_path),
            "retrieval_query_max_length": settings["max_seq_length"], "use_multi_retriever": True,
            "retrieval_use_fp16": settings.get("use_fp16", False), "faiss_gpu": False,
            "retrieval_batch_size": settings.get("batch_size", 8),
            "multi_retriever_setting": {"merge_method": "rrf", "topk": final_k, "retriever_list": entries},
        })
        router = get_retriever(config)
        bm25_retriever, dense_retriever = router.retriever_list
        for array in bm25_retriever.searcher.scores.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                resources.callback(mapping.close)
        bm25_retriever.searcher.backend = "numpy"
        model = dense_retriever.encoder.model
        model.max_seq_length = settings["max_seq_length"]
        model.to(args.device)
        document_lengths = [len(model.tokenizer(record["contents"], truncation=False, add_special_tokens=True)["input_ids"])
                            for record in corpus]
        query_lengths = [len(model.tokenizer(q["query"], truncation=False, add_special_tokens=True)["input_ids"])
                         for q in questions]
        if max(document_lengths + query_lengths) > settings["max_seq_length"]:
            raise ValueError("文档或问题超过模型编码上限，拒绝静默截断；请先调整分块或编码配置。")
        vectors = model.encode([record["contents"] for record in corpus], batch_size=settings.get("batch_size", 8),
                               normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        if vectors.shape != (len(corpus), settings["dimension"]):
            raise ValueError("文档向量形状错误。")
        dense_retriever.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        dense_path.write_bytes(faiss.serialize_index(dense_retriever.index).tobytes())
        queries = [q["query"] for q in questions]
        if parse_query("m3", queries, instruction=None) != queries:
            raise ValueError("查询不应被添加指令前缀。")

        # 每路只查询一次，保留候选排名，再调用框架自身的融合方法。
        bm25_docs, bm25_scores = bm25_retriever.batch_search(queries, return_score=True)
        dense_docs, dense_scores = dense_retriever.batch_search(queries, return_score=True)
        if len(bm25_docs) != len(questions) or len(dense_docs) != len(questions):
            raise ValueError("检索结果与问题数量不匹配。")
        router.add_source(bm25_docs, bm25_retriever)
        router.add_source(dense_docs, dense_retriever)
        merged = [left + right for left, right in zip(bm25_docs, dense_docs)]
        # 保留完整候选并集的融合排名，评价时才截取最终 Top-3。
        fused_docs, fused_scores = router.rrf_merge(merged, topk=2 * depth, k=60)
        rows, excluded = [], []
        for i, question in enumerate(questions):
            methods = {
                "BM25": ranked_records(bm25_docs[i], bm25_scores[i]),
                "Dense": ranked_records(dense_docs[i], dense_scores[i]),
                "RRF": ranked_records(fused_docs[i], fused_scores[i]),
            }
            gold = set(question["gold_chunk_ids"])
            row = {"question": question, "methods": {}}
            for name, candidates in methods.items():
                if len({r["id"] for r in candidates}) != len(candidates):
                    raise ValueError("候选中出现重复片段 ID。")
                row["methods"][name] = {"candidates": candidates, "top_k": candidates[:final_k],
                                         "metrics": measure(gold, candidates, final_k, question.get("sufficient_evidence_sets")) if gold else None}
            union = {record["id"] for record in bm25_docs[i] + dense_docs[i]}
            row["union_candidate_recall"] = len(gold & union) / len(gold) if gold else None
            (rows if gold else excluded).append(row)

        summary = {"corpus_count": len(corpus), "question_count": len(questions),
                   "scored": len(rows), "excluded": len(excluded), "methods": {}}
        for name in ["BM25", "Dense", "RRF"]:
            summary["methods"][name] = {key: sum(row["methods"][name]["metrics"][key] for row in rows) / len(rows)
                                        for key in ["recall_1", "recall_3", "mrr_3", "candidate_recall", "evidence_set_hit_3"]}
        summary["union_candidate_recall"] = sum(row["union_candidate_recall"] for row in rows) / len(rows)
        for field in ["language", "topic_family"]:
            groups = {}
            for row in rows:
                groups.setdefault(row["question"].get(field, "en" if field == "language" else "unknown"), []).append(row)
            summary["by_" + field] = {
                group: {"scored": len(selected), "methods": {
                    name: {key: sum(row["methods"][name]["metrics"][key] for row in selected) / len(selected)
                           for key in ["recall_3", "mrr_3", "evidence_set_hit_3"]}
                    for name in ["BM25", "Dense", "RRF"]}}
                for group, selected in groups.items()
            }
        write_json(staged / "config.json", {"model_path": settings["model_path"], "dimension": settings["dimension"],
                   "count": len(corpus), "normalize_embeddings": True, "max_seq_length": settings["max_seq_length"],
                   "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest()})
        # 这些是可复用的项目索引与结果，只有加载缓存属于临时文件。
        shutil.copytree(staged, index_dir)
        output_dir.mkdir(parents=True)
        (output_dir / "topk.jsonl").write_text(jsonl_text(rows), encoding="utf-8")
        (output_dir / "excluded.jsonl").write_text(jsonl_text(excluded), encoding="utf-8")
        write_json(output_dir / "summary.json", summary)
        inputs = [args.config, settings["data_config"], "configs/flashrag_dense_dev_v0.yaml", "scripts/run_retrieval_comparison.py"]
        inputs += data["corpus_files"] + data["source_files"] + data["evaluation_files"]
        write_json(output_dir / "manifest.json", {
            "status": "development_only_assistant_reviewed_not_independent_test",
            "settings": settings, "device": args.device, "flashrag_source": flashrag.__file__,
            "flashrag_retriever_sha256": hashlib.sha256((Path(flashrag.__file__).parent / "retriever/retriever.py").read_bytes()).hexdigest(),
            "inputs_sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in inputs},
            "index_sha256": {str(path.relative_to(index_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in index_dir.rglob("*") if path.is_file()},
            "model_weight_hash": "not_computed", "rrf_tie_policy": "framework stable insertion order, BM25 candidates first",
            "token_lengths": {"max_document": max(document_lengths), "max_query": max(query_lengths),
                              "encoding_limit": settings["max_seq_length"], "over_limit": 0},
            "retrieval": "FlashRAG BM25Retriever and DenseRetriever, then MultiRetrieverRouter.rrf_merge",
        })
        lines = [f"# 新版检索开发对照 {settings.get('run_id', 'v1')}", "", f"日期：{date.today().isoformat()}。助手审核标注；本报告仅运行开发集，不能作为独立测试或泛化效果结论。", "",
                 f"语料 {len(corpus)} 条；问题 {len(questions)} 道；计分 {len(rows)} 道；证据不足排除 {len(excluded)} 道。",
                 f"两路各取 {depth} 条；最终 Top-{final_k}；RRF 常数 60；同一模型和语料顺序。", "",
                 "| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回率 | 完整证据命中@3 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, metrics in summary["methods"].items():
            lines.append(f"| {name} | {metrics['recall_1']:.3f} | {metrics['recall_3']:.3f} | {metrics['mrr_3']:.3f} | {metrics['candidate_recall']:.3f} | {metrics['evidence_set_hit_3']:.3f} |")
        lines += ["", "候选召回率：BM25/Dense 基于各自 Top-5；RRF 基于两路候选并集，并非相同候选数量。", "",
                  "MRR@3：第一条标准证据在前三名的名次倒数，未进前三为 0，再按题平均。", "",
                  "完整证据命中@3：前三条包含至少一个完整 sufficient_evidence_set。组内片段需共同出现，组间是可替代方案；它与召回所有相关片段的 Recall 不同。", "",
                  f"长度检查：文档最长 {max(document_lengths)} tokens，问题最长 {max(query_lengths)} tokens，编码上限 {settings['max_seq_length']}，没有超限输入。", "",
                  "## 需要分析的题目", "", "首位相关与前三条证据完整是不同条件；只记录现象，不将相关性当作错误原因的证明。"]
        for row in rows:
            failures = [name for name in ["BM25", "Dense", "RRF"]
                        if row["methods"][name]["metrics"]["mrr_3"] < 1
                        or row["methods"][name]["metrics"]["evidence_set_hit_3"] < 1]
            if not failures:
                continue
            lines += ["", f"### {row['question']['id']}", "", row["question"]["query"], "",
                      "标准证据：" + ", ".join(row["question"]["gold_chunk_ids"])]
            for name in ["BM25", "Dense", "RRF"]:
                ids = " → ".join(r["id"] for r in row["methods"][name]["top_k"])
                metrics = row["methods"][name]["metrics"]
                if metrics["mrr_3"] == 1:
                    stage = "首位相关；完整证据组已齐" if metrics["evidence_set_hit_3"] else "首位相关，但前三条证据组未齐"
                else:
                    stage = "候选缺失" if metrics["candidate_recall"] == 0 else "候选包含部分或全部证据，但首位不相关"
                lines.append(f"- {name}: {ids}（{stage}）")
        lines += ["", "## 不计分问题", ""]
        for row in excluded:
            lines += [f"- {row['question']['id']}: {row['question'].get('rationale', row['question'].get('scope_note', '当前证据不足'))}"]
        lines += ["", "## 使用边界", "", "- 同源问题和证据、相关主题重复仍然存在；按来源组/主题规划后续测试集。",
                  "- 历史软件版本未核实的状态保持不变，相关性审核不代表故障复现或跨版本验证。",
                  "- 不足证据的问题仍可能返回高分相似片段；当前检索流程尚无自动拒答判定。",
                  "- 旧实验的语料、标准证据或问题组成不同，不能用两轮平均分直接宣称改进。",
                  "- topk.jsonl 保存每路候选和最终前三；excluded.jsonl 保留无充分证据问题的返回结果。"]
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved indexes:", index_dir)
    print("Saved results:", output_dir)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
