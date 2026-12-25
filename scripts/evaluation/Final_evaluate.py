"""以已冻结的Final入口执行新测试；复用逐题候选比较方法，不修改运行实现或标签。"""

from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from devtrace.retrieval.metrics import binary_ndcg
OUT = ROOT / "results/Final_test_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def metrics(question, entries, context_ids):
    gold = set(question["gold_chunk_ids"])
    if not gold:
        return None
    ids = [e["id"] for e in entries]
    first = next((i for i, cid in enumerate(ids[:3], 1) if cid in gold), None)
    sufficient = question["sufficient_evidence_sets"]
    return {"candidate_recall": len(gold & set(ids)) / len(gold),
        "recall_at_3": len(gold & set(ids[:3])) / len(gold), "mrr_at_3": 1 / first if first else 0,
        "ndcg_at_3": binary_ndcg(gold, ids, 3), "ndcg_at_6": binary_ndcg(gold, ids, 6),
        "complete_evidence_at_3": float(any(set(s) <= set(ids[:3]) for s in sufficient)),
        "complete_evidence_in_context": float(any(set(s) <= set(context_ids) for s in sufficient))}


def query_metrics(question, result, runtime):
    trace = result.get("retrieval_trace", {})
    routes = trace.get("routes", {})
    bm25 = routes.get("bm25", {}).get("queries", [[]])[0]
    dense = routes.get("m3", {}).get("queries", [[]])[0]
    fused = trace.get("fused_candidates", [])
    ranked = [{"id": c["id"], "score": c["rerank_score"]} for c in result.get("reranking", {}).get("candidates", [])]
    final_ids = [d["id"] for d in result.get("documents", [])]
    methods = {"BM25": bm25, "Dense": dense, "RRF": fused, "RRF_Reranker": ranked}
    shallow_ranked, shallow_context, shallow_assembly = [], [], None
    if ranked:
        # 两路20条中截取各前5条，同一个RRF实现；复用逐对重排分数，不重做模型调用。
        shallow_pool = [dict(runtime.assembler.by_id[e["id"]], source=name)
                        for name, route in [("bm25", bm25), ("m3", dense)] for e in route[:5]]
        docs, _ = runtime.retriever.rrf_merge([shallow_pool], topk=10, k=60)
        score_map = {e["id"]: e["score"] for e in ranked}
        order = sorted(docs[0], key=lambda d: -score_map[d["id"]])
        shallow_ranked = [{"id": d["id"], "score": score_map[d["id"]]} for d in order]
        shallow_docs, shallow_assembly = runtime.assembler.assemble(result["retrieval_query"], shallow_ranked,
            seed_count=3, max_documents=6, token_budget=4096, use_references=False, use_neighbors=False)
        shallow_context = [d["id"] for d in shallow_docs]
    methods["Shallow5_Reranker"] = shallow_ranked
    return {"question_id": question["id"], "retrieval_query": result.get("retrieval_query"),
        "retrieval_executed": bool(routes), "methods": {name: {"candidates": entries,
            "metrics": metrics(question, entries, shallow_context if name == "Shallow5_Reranker" else final_ids if name == "RRF_Reranker" else [])}
            for name, entries in methods.items()}, "final_context_ids": final_ids,
        "shallow_context_ids": shallow_context, "assembly": result.get("assembly"), "shallow_assembly": shallow_assembly}


def answer_state(result):
    decision = (result.get("generation") or {}).get("structured_output") or {}
    return decision.get("status", "needs_clarification" if result.get("status") == "needs_clarification" else result.get("status", "failed"))


def latency(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    def percentile(p):
        position = (len(values) - 1) * p
        lower = int(position)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)
    return {"count": len(values), "p50_seconds": percentile(0.5), "p95_seconds": percentile(0.95)}


def summarize(questions, retrieval_rows, records):
    supported = [row for q, row in zip(questions, retrieval_rows) if q["gold_chunk_ids"]]
    methods = {}
    for name in ["BM25", "Dense", "RRF", "RRF_Reranker", "Shallow5_Reranker"]:
        methods[name] = {key: sum(r["methods"][name]["metrics"][key] for r in supported) / len(supported)
            for key in ["candidate_recall", "recall_at_3", "mrr_at_3", "ndcg_at_3", "ndcg_at_6", "complete_evidence_at_3"]}
    context = {name: sum(r["methods"][name]["metrics"]["complete_evidence_in_context"] for r in supported) / len(supported)
               for name in ["Shallow5_Reranker", "RRF_Reranker"]}
    by_behavior = {}
    for q, r in zip(questions, records):
        item = by_behavior.setdefault(q["expected_behavior"], Counter())
        item[answer_state(r)] += 1
    usage = Counter(); schema_valid = 0; numbering_valid = 0; early_clarifications = 0
    for r in records:
        generation = r.get("generation") or {}
        conv = r.get("conversation") or {}
        rewrite = conv.get("query_rewrite") or conv
        for prefix, value in [("generation", generation.get("usage") or {}), ("rewrite", (rewrite.get("generation") or {}).get("usage") or {})]:
            for key in ["input_tokens", "output_tokens"]:
                usage[prefix + "_" + key] += value.get(key, 0)
        schema_valid += generation.get("schema_valid") is True
        numbering_valid += r.get("status") == "generated_numbering_checked_not_semantically_verified"
        early_clarifications += r.get("status") == "needs_clarification"
    stage_names = {key for r in records for key in r.get("stage_timings_seconds", {})}
    return {"status": "evaluation_completed_with_failures_preserved", "scope": "40-thread compiler/export specialist holdout, assistant labels, bounded/constructed questions; not overall troubleshooting accuracy",
        "questions": len(questions), "supported_for_retrieval": len(supported), "excluded_from_recall": len(questions)-len(supported),
        "supported_queries_with_retrieval_executed": sum(r["retrieval_executed"] for r in supported),
        "retrieval_denominator_policy": "All 30 supported questions; an early clarification or runtime failure receives zero retrieval metrics and is reported separately.",
        "methods": methods, "same_budget_complete_context": context,
        "answer_behavior": {k: dict(v) for k, v in by_behavior.items()},
        "generation_attempts_with_response": sum(bool(r.get("generation")) for r in records),
        "schema_valid": schema_valid, "numbering_valid": numbering_valid, "early_rewrite_clarifications": early_clarifications,
        "api_usage_of_saved_responses": dict(usage), "overall_factual_accuracy": "not_established",
        "latency": {"scope": "Sequential query calls, no model startup, no browser/network transport SLA; different behavior branches have different work.",
                    "query_wall": latency([r["evaluation_wall_seconds"] for r in records if "evaluation_wall_seconds" in r]),
                    "stages": {stage: latency([r["stage_timings_seconds"][stage] for r in records if stage in r.get("stage_timings_seconds", {})]) for stage in sorted(stage_names)}},
        "cost_limits": "Usage covers saved model responses, not provider-side charges for failed calls without usage. No automatic retry or semantic judge.",
        "depth_comparison": "Same effective query, local models and score map; each-route-5 vs each-route-20, both ranked6, max6/4096. No new generation for shallow counterfactual."}


def main():
    from Final_query import main as run_query
    from Final_freeze import digest, source_paths
    from devtrace.retrieval.runtime import ResidentRetriever
    dataset_path = ROOT / "data/eval/Final_test_v1.jsonl"
    marker_path = ROOT / "data/eval/Final_test_freeze_v1.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert sha(dataset_path) == marker["dataset_sha256"]
    assert sha(ROOT / marker["review_definition"]) == marker["review_sha256"]
    implementation = json.loads((ROOT / marker["implementation_freeze"]).read_text(encoding="utf-8"))
    assert sha(ROOT / marker["implementation_freeze"]) == marker["implementation_manifest_sha256"]
    assert {p.relative_to(ROOT).as_posix() for p in source_paths() if p.is_file()} == set(implementation["identity"]["project_files"])
    assert all(digest(ROOT / p) == r["sha256"] for p, r in implementation["identity"]["project_files"].items())
    questions = read_jsonl(dataset_path)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = OUT / "Final_runs"; runs.mkdir(exist_ok=True)
    identity_path = OUT / "Final_execution_identity.json"
    identity = {"dataset_sha256": sha(dataset_path), "runner_sha256": sha(Path(__file__)),
                "implementation_manifest_sha256": marker["implementation_manifest_sha256"],
                "execution": "Final_query.main with canonical CPU embedding/CUDA reranker, --rerank --generate --extract-environment, recent history; no label input"}
    if identity_path.exists():
        assert json.loads(identity_path.read_text(encoding="utf-8")) == identity, "续跑身份已变；不得用测试输出改策略。"
    else:
        with identity_path.open("x", encoding="utf-8") as file:
            json.dump(identity, file, ensure_ascii=False, indent=2)
        write_json(OUT / "Final_test_freeze_before_evaluation.json", marker)
        marker.update({"status": "evaluation_started", "evaluation_runs": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                       "evaluation_identity": identity_path.relative_to(ROOT).as_posix(), "evaluation_identity_sha256": sha(identity_path)})
        write_json(marker_path, marker)
    print("Final evaluation started; dataset consumed from this point, no label/parameter tuning.", flush=True)
    with tempfile.TemporaryDirectory(prefix="Final_test_sessions_") as temp:
        runtime = ResidentRetriever(ROOT, device="cpu", reranker_device="cuda")
        retrieval_rows, records = [], []
        try:
            for number, question in enumerate(questions, 1):
                path = runs / (question["id"] + ".json")
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                else:
                    session_path = Path(temp) / (question["id"] + ".json")
                    write_json(session_path, {"schema_version": 1, "turns": question.get("history", []), "user_environment": {}, "history_limit": 3})
                    argv = ["--query", question["query"], "--device", "cpu", "--reranker-device", "cuda", "--rerank", "--generate", "--extract-environment",
                            "--context-policy", "recent", "--session", str(session_path), "--output", str(path)]
                    started = perf_counter()
                    try:
                        with (runs / (question["id"] + ".log")).open("w", encoding="utf-8") as log, redirect_stdout(log):
                            result = run_query(argv, resident=runtime)
                    except Exception as error:
                        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"query": question["query"], "status": "evaluation_request_failed"}
                        result["evaluation_exception"] = str(error)
                    result["evaluation_wall_seconds"] = perf_counter() - started
                    write_json(path, result)
                records.append(result)
                retrieval_rows.append(query_metrics(question, result, runtime))
                with (OUT / "Final_retrieval.jsonl").open("w", encoding="utf-8") as file:
                    for row in retrieval_rows:
                        file.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"Final {number}/{len(questions)} {question['id']}: {answer_state(result)}", flush=True)
        finally:
            runtime.close()
    summary = summarize(questions, retrieval_rows, records)
    write_json(OUT / "Final_summary.json", summary)
    marker.update({"status": "evaluation_completed", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "summary": "results/Final_test_v1/Final_summary.json", "summary_sha256": sha(OUT / "Final_summary.json"),
                   "test_consumed": True, "temporary_session_files": "automatically_cleaned"})
    write_json(marker_path, marker)
    print("FINAL_SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
