"""开发集对照：复用查询计划、候选与逐对重排分数；不调用回答生成，不读取测试集。"""

import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(Path(__file__).parent)]
from devtrace.retrieval.query_expansion import make_query_plan, select_queries, merge_query_results
from Final_generate import load_api_settings, generate_answer
from Final_evaluate import metrics


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_selection(config_path):
    """已有候选/分数 → 两种选证据顺序；只加载分词器计算相同上下文预算。"""
    from transformers import AutoTokenizer
    from devtrace.retrieval.evidence import EvidenceAssembler
    from devtrace.retrieval.rank_selection import fuse_selection_ranks

    config = json.loads((ROOT / config_path).read_text(encoding="utf-8"))
    cached = ROOT / config["cached_results"]
    out = ROOT / config["output_dir"]
    if (out / "summary.json").exists():
        raise ValueError("已有完成结果，请更换输出目录，保留原实验。")
    questions = {q["id"]: q for q in read_jsonl(ROOT / config["evaluation_file"])}
    original_manifest = json.loads((cached / "manifest.json").read_text(encoding="utf-8"))
    if sha(ROOT / config["evaluation_file"]) != original_manifest["inputs_sha256"][config["evaluation_file"]]:
        raise ValueError("评价数据已与缓存实验不同，不能复用旧候选作同口径比较。")
    rows = read_jsonl(cached / "cases.jsonl")
    corpus_path = ROOT / config["index_dir"] / "corpus.jsonl"
    index_config = json.loads((ROOT / config["index_dir"] / "config.json").read_text(encoding="utf-8"))
    if sha(corpus_path) != index_config["corpus_sha256"]:
        raise ValueError("语料与索引配置指纹不一致。")
    models = json.loads((ROOT / "configs/Final_models.json").read_text(encoding="utf-8"))
    model_path = (ROOT / models["embedding_model_path"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    assembler = EvidenceAssembler(read_jsonl(corpus_path), tokenizer)
    out.mkdir(parents=True, exist_ok=True)
    tracked = [config_path, config["evaluation_file"], f"{config['cached_results']}/cases.jsonl",
               f"{config['cached_results']}/manifest.json", "scripts/evaluation/query_expansion_evaluate.py",
               "scripts/evaluation/Final_evaluate.py", "src/devtrace/retrieval/metrics.py",
               "src/devtrace/retrieval/rank_selection.py", "src/devtrace/retrieval/evidence.py"]
    manifest = {"inputs_sha256": {p: sha(ROOT / p) for p in tracked},
                "corpus_sha256": index_config["corpus_sha256"], "config": config,
                "tokenizer_path": str(model_path), "new_api_calls": 0, "new_reranker_pairs": 0}
    manifest["tokenizer_sha256"] = {p.name: sha(p) for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
                                    if (p := model_path / name).exists()}
    write_json(out / "manifest.json", manifest)
    completed = []
    with (out / "cases.jsonl").open("x", encoding="utf-8") as file:
        for row in rows:
            q = questions[row["question_id"]]
            original_ids = row["retrieval_queries"][0]["ids"]
            methods = {}
            for method, before in row["methods"].items():
                candidates = before["candidates"]
                # 重放基线用于确认分词器与组装规则相同，不重新做模型推理。
                base_docs, _ = assembler.assemble(q["query"], candidates, seed_count=config["seed_count"],
                    max_documents=config["context_limit"], token_budget=config["context_token_budget"],
                    use_references=False, use_neighbors=False)
                if [d["id"] for d in base_docs] != before["final_context_ids"]:
                    raise ValueError(f"{q['id']} / {method} 未复现原上下文，停止比较。")
                selected, selection = fuse_selection_ranks(candidates, original_ids, config["rank_constant"])
                docs, assembly = assembler.assemble(q["query"], selected, seed_count=config["seed_count"],
                    max_documents=config["context_limit"], token_budget=config["context_token_budget"],
                    use_references=False, use_neighbors=False)
                ids = [d["id"] for d in docs]
                methods[method] = {"before_metrics": metrics(q, candidates, before["final_context_ids"]),
                    "before_context_ids": before["final_context_ids"], "selection": selection,
                    "candidates": selected, "final_context_ids": ids, "assembly": assembly,
                    "metrics": metrics(q, selected, ids)}
            result = {"question_id": q["id"], "query": q["query"], "intent": row["intent"], "methods": methods}
            completed.append(result)
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = {"scored_questions": len(completed), "config": config, "methods": {},
               "baseline_contexts_reproduced": True, "new_api_calls": 0, "new_reranker_pairs": 0}
    for method in rows[0]["methods"]:
        items = [r["methods"][method] for r in completed]
        summary["methods"][method] = {
            "before_metrics": {k: sum(x["before_metrics"][k] for x in items) / len(items) for k in items[0]["metrics"]},
            "after_metrics": {k: sum(x["metrics"][k] for x in items) / len(items) for k in items[0]["metrics"]},
            "context_improved_ids": [r["question_id"] for r in completed if r["methods"][method]["metrics"]["complete_evidence_in_context"] > r["methods"][method]["before_metrics"]["complete_evidence_in_context"]],
            "context_regressed_ids": [r["question_id"] for r in completed if r["methods"][method]["metrics"]["complete_evidence_in_context"] < r["methods"][method]["before_metrics"]["complete_evidence_in_context"]],
        }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def rescore_ndcg(config_path, selection_dir, output_dir):
    """补算已保存开发排名的NDCG，保留历史产物，不重做模型或API调用。"""
    config = json.loads((ROOT / config_path).read_text(encoding="utf-8"))
    cached = ROOT / config["output_dir"]
    selected = ROOT / selection_dir
    out = ROOT / output_dir
    if out.exists():
        raise ValueError("补算目录已存在，请换新目录以保留已有结果。")
    questions = {q["id"]: q for q in read_jsonl(ROOT / config["evaluation_file"])}
    source_rows = read_jsonl(cached / "cases.jsonl")
    selected_rows = {r["question_id"]: r for r in read_jsonl(selected / "cases.jsonl")}
    for folder in [cached, selected]:
        recorded = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if sha(ROOT / config["evaluation_file"]) != recorded["inputs_sha256"][config["evaluation_file"]]:
            raise ValueError("当前标签与缓存实验指纹不同，不能按原排名直接补算。")
    contract = {"gain": "1 for gold_chunk_ids; all other IDs treated as 0 under current annotations",
                "discount": "1/log2(rank+1)", "ideal": "all annotated gold IDs, not retrieved positives only",
                "aggregation": "macro mean over queries with nonempty gold_chunk_ids",
                "cutoffs": [3, 6], "scope": "ranked candidates, not token-budgeted final context or answer correctness",
                "alternative_evidence": "standard binary NDCG counts all annotated alternatives; sufficient-evidence-set metrics remain separate"}
    tracked = [config_path, config["evaluation_file"], f"{config['output_dir']}/cases.jsonl",
               f"{selection_dir}/cases.jsonl", "scripts/evaluation/query_expansion_evaluate.py",
               "scripts/evaluation/Final_evaluate.py", "src/devtrace/retrieval/metrics.py"]
    out.mkdir(parents=True)
    write_json(out / "manifest.json", {"inputs_sha256": {p: sha(ROOT / p) for p in tracked},
               "metric_contract": contract, "new_api_calls": 0, "new_model_inference": 0})
    rescored = []
    with (out / "cases.jsonl").open("x", encoding="utf-8") as file:
        for row in source_rows:
            q = questions[row["question_id"]]
            if not q["gold_chunk_ids"]:
                continue
            methods = {}
            for name, before in row["methods"].items():
                after = selected_rows[q["id"]]["methods"][name]
                old_metrics = metrics(q, before["candidates"], before["final_context_ids"])
                new_metrics = metrics(q, after["candidates"], after["final_context_ids"])
                # 核验旧口径没变，避免把加指标误写成算法/标签更新。
                for saved, current in [(before["metrics"], old_metrics), (after["metrics"], new_metrics)]:
                    for key, value in saved.items():
                        if abs(current[key] - value) > 1e-12:
                            raise ValueError(f"{q['id']} / {name} 的原有指标变化：{key}")
                methods[name] = {"before_metrics": old_metrics, "after_metrics": new_metrics}
            record = {"question_id": q["id"], "methods": methods}
            rescored.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"scored_questions": len(rescored), "metric_contract": contract, "methods": {},
               "existing_metrics_unchanged": True, "new_api_calls": 0, "new_model_inference": 0}
    for name in rescored[0]["methods"]:
        summary["methods"][name] = {
            stage: {key: sum(r["methods"][name][stage][key] for r in rescored) / len(rescored)
                    for key in rescored[0]["methods"][name][stage]}
            for stage in ["before_metrics", "after_metrics"]}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/query_expansion_dev_v1.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reranker-device", default="cuda")
    parser.add_argument("--replay-selection", action="store_true", help="复用已有候选和重排分数，只比较最终排序")
    parser.add_argument("--rescore-ndcg", action="store_true", help="从已保存开发排名补算二值NDCG，不调用模型")
    parser.add_argument("--selection-results", default="results/query_expansion_selection_v1")
    parser.add_argument("--output-dir", default="results/query_expansion_ndcg_v1")
    args = parser.parse_args()
    if args.rescore_ndcg:
        rescore_ndcg(args.config, args.selection_results, args.output_dir)
        return
    if args.replay_selection:
        replay_selection(args.config)
        return
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    questions = read_jsonl(ROOT / config["evaluation_file"])
    settings = load_api_settings(ROOT)
    paths = [args.config, config["evaluation_file"], "scripts/evaluation/query_expansion_evaluate.py",
             "scripts/evaluation/Final_evaluate.py", "src/devtrace/retrieval/metrics.py",
             "scripts/Final_generate.py", "src/devtrace/retrieval/runtime.py", "src/devtrace/retrieval/query_expansion.py",
             "src/devtrace/retrieval/evidence.py", "src/devtrace/retrieval/reranker.py",
             "configs/Final_runtime.json", "configs/Final_models.json", "indexes/pytorch_docs_v4/config.json"]
    identity = {"inputs_sha256": {p: sha(ROOT / p) for p in paths},
                "planner_model": settings["PARATERA_CHAT_MODEL"], "device": args.device,
                "reranker_device": args.reranker_device}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError("配置或输入已变化，请指定新的输出目录，保留已有实验。")
    write_json(manifest, identity)
    plans_path, cases_path = out / "plans.jsonl", out / "cases.jsonl"
    plans = {r["question_id"]: r for r in read_jsonl(plans_path)}

    def plan_question(q):
        record = make_query_plan(q["query"], lambda messages: generate_answer(
            messages, settings, max_tokens=config["planner_max_tokens"], trace=False, json_mode=True))
        return {"question_id": q["id"], **record}

    # 同一批改写供所有方法复用；不能每种方法重新生成不同的问题再比较融合算法。
    with ThreadPoolExecutor(max_workers=4) as pool, plans_path.open("a", encoding="utf-8") as file:
        futures = [pool.submit(plan_question, q) for q in questions if q["id"] not in plans]
        for future in as_completed(futures):
            record = future.result()
            plans[record["question_id"]] = record
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"Plans {len(plans)}/{len(questions)}", flush=True)
    existing = read_jsonl(cases_path)
    done = {r["question_id"] for r in existing}
    supported = [q for q in questions if q["gold_chunk_ids"]]
    from devtrace.retrieval.runtime import ResidentRetriever
    from devtrace.retrieval.reranker import rerank_documents
    log = (out / "runtime.log").open("a", encoding="utf-8")
    with redirect_stdout(log):
        runtime = ResidentRetriever(ROOT, device=args.device, reranker_device=args.reranker_device)
    try:
        with cases_path.open("a", encoding="utf-8") as file:
            for q in supported:
                if q["id"] in done:
                    continue
                started = perf_counter()
                plan = plans[q["id"]]
                all_queries = select_queries(q["query"], {**plan, "intent": "principle"}, "multi_rrf_stepback")
                retriever = runtime.prepare(config["candidate_depth"], 2 * config["candidate_depth"])
                with redirect_stdout(log):
                    rankings, route_scores = retriever.batch_search(all_queries, return_score=True)
                route_trace = deepcopy(retriever.last_search_trace)
                lookup = {query: i for i, query in enumerate(all_queries)}
                per_query = [{"query": query, "ids": [d["id"] for d in docs],
                              "scores": [float(s) for s in values]} for query, docs, values in zip(all_queries, rankings, route_scores)]
                # 3×20 与 1×60 的原始路由命中槽位相同；编码次数及实际延迟仍不同。
                with redirect_stdout(log):
                    wide, wide_scores = runtime.prepare(3 * config["candidate_depth"], 6 * config["candidate_depth"]).batch_search([q["query"]], return_score=True)
                candidate_sets = {}
                for method in config["methods"]:
                    queries = select_queries(q["query"], plan, "off" if method == "single_wide" else method)
                    selected = [lookup[x] for x in queries]
                    docs, scores, fusion = merge_query_results(
                        wide if method == "single_wide" else [rankings[i] for i in selected],
                        wide_scores if method == "single_wide" else [route_scores[i] for i in selected],
                        method, config["candidate_limit"])
                    candidate_sets[method] = (queries, docs, scores, fusion)
                # CrossEncoder 对每对(query,chunk)独立打分，跨策略共享同一分数，减少实验重复计算。
                pool_docs = {d["id"]: d for _, docs, _, _ in candidate_sets.values() for d in docs}
                documents = list(pool_docs.values())
                with redirect_stdout(log):
                    _, _, reranking = rerank_documents(q["query"], documents, [0.0] * len(documents),
                        runtime.reranker_path, args.reranker_device, 3, model=runtime.reranker,
                        max_length=runtime.execution["reranker_max_length"],
                        use_fp16=runtime.execution["use_fp16_on_cuda"], batch_size=runtime.execution["reranker_batch_size"])
                pair_scores = {e["id"]: e["rerank_score"] for e in reranking["candidates"]}
                methods = {}
                for method, (queries, docs, scores, fusion) in candidate_sets.items():
                    entries = [{"id": d["id"], "rrf_rank": i + 1, "rrf_score": s,
                                "rerank_score": pair_scores[d["id"]]} for i, (d, s) in enumerate(zip(docs, scores))]
                    entries.sort(key=lambda e: -e["rerank_score"])
                    for i, e in enumerate(entries, 1):
                        e["rerank_rank"] = i
                    context, assembly = runtime.assembler.assemble(q["query"], entries, seed_count=3,
                        max_documents=config["context_limit"], token_budget=config["context_token_budget"],
                        use_references=False, use_neighbors=False)
                    ids = [d["id"] for d in context]
                    methods[method] = {"queries": queries, "fusion": fusion, "candidates": entries,
                        "final_context_ids": ids, "assembly": assembly,
                        "metrics": metrics(q, entries, ids)}
                row = {"question_id": q["id"], "query": q["query"], "intent": plan["intent"],
                       "methods": methods, "retrieval_queries": per_query, "routes": route_trace,
                       "shared_reranker_pairs": len(documents), "experiment_seconds": perf_counter() - started}
                existing.append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                print(f"Retrieval {len(existing)}/{len(supported)} {q['id']} ({row['experiment_seconds']:.1f}s)", flush=True)
    finally:
        runtime.close()
        log.close()
    summary = {"development_questions": len(questions), "retrieval_scored": len(supported),
        "excluded_from_retrieval_metrics": [q["id"] for q in questions if not q["gold_chunk_ids"]],
        "intent_counts": dict(Counter(p["intent"] for p in plans.values())),
        "planner_failures": [p["question_id"] for p in plans.values() if p["status"] != "planned"],
        "planner_total_tokens": sum((p["generation"].get("usage") or {}).get("total_tokens", 0) or 0 for p in plans.values()),
        "methods": {}, "scope": config["scope"],
        "timing_note": "Shared query retrieval and pair-score cache: experiment time is not per-method production latency."}
    for method in config["methods"]:
        rows = [r["methods"][method] for r in existing]
        base = [r["methods"]["off"]["metrics"]["complete_evidence_in_context"] for r in existing]
        summary["methods"][method] = {
            "metrics": {k: sum(r["metrics"][k] for r in rows) / len(rows) for k in rows[0]["metrics"]},
            "mean_retrieval_queries": sum(len(r["queries"]) for r in rows) / len(rows),
            "mean_reranker_pairs": sum(len(r["candidates"]) for r in rows) / len(rows),
            "context_improved": sum(r["metrics"]["complete_evidence_in_context"] > b for r, b in zip(rows, base)),
            "context_regressed": sum(r["metrics"]["complete_evidence_in_context"] < b for r, b in zip(rows, base)),
        }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
