"""开发集选择证据策略后冻结，再一次性验收保留测试；不重建索引。"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from time import perf_counter

from pytorch_docs_generate import complete_context, generate_answer, load_api_settings
from pytorch_docs_query import build_messages
from pytorch_docs_evaluate_answers import machine_checks
from run_retrieval_comparison import measure, ranked_records


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def save_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def bounded_calls(items, function, workers):
    jobs = iter(items)
    stopped = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for _ in range(workers):
            item = next(jobs, None)
            if item is not None:
                pending.add(pool.submit(function, item))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                if future.result() is False:
                    stopped = True
            if not stopped:
                for _ in finished:
                    item = next(jobs, None)
                    if item is not None:
                        pending.add(pool.submit(function, item))
    if stopped:
        raise RuntimeError("API调用失败，已停止新增任务并保存完成记录；修复连接原因后续跑，不能修改测试策略。")


def retrieval(runtime, questions, cfg, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "retrieval.jsonl"
    if target.exists():
        return read_jsonl(target)
    router = runtime.prepare(cfg["candidate_depth"], 2 * cfg["candidate_depth"])
    bm25, dense = router.retriever_list
    queries = [question["query"] for question in questions]
    start = perf_counter()
    bdocs, bscores = bm25.batch_search(queries, return_score=True)
    ddocs, dscores = dense.batch_search(queries, return_score=True)
    shared_seconds = perf_counter() - start
    router.add_source(bdocs, bm25)
    router.add_source(ddocs, dense)
    shallow_docs, shallow_scores = router.rrf_merge([b[:5] + d[:5] for b, d in zip(bdocs, ddocs)], topk=10, k=60)
    deep_docs, deep_scores = router.rrf_merge([b + d for b, d in zip(bdocs, ddocs)], topk=2 * cfg["candidate_depth"], k=60)
    from devtrace.retrieval.reranker import rerank_documents
    rows = []
    for i, question in enumerate(questions):
        _, _, rerank = rerank_documents(question["query"], deep_docs[i], deep_scores[i], runtime.reranker_path,
            runtime.reranker_device, 3, model=runtime.reranker, max_length=cfg["reranker_max_length"],
            batch_size=cfg["reranker_batch_size"])
        deep = [{"rank": entry["rerank_rank"], "id": entry["id"], "score": entry["rerank_score"]} for entry in rerank["candidates"]]
        score_map = {entry["id"]: entry["score"] for entry in deep}
        shallow_order = sorted(enumerate(shallow_docs[i]), key=lambda pair: (-score_map[pair[1]["id"]], pair[0]))
        shallow = [{"rank": rank, "id": doc["id"], "score": score_map[doc["id"]]} for rank, (_, doc) in enumerate(shallow_order, 1)]
        methods = {"BM25": ranked_records(bdocs[i][:5], bscores[i][:5]),
            "Dense": ranked_records(ddocs[i][:5], dscores[i][:5]),
            "RRF": ranked_records(shallow_docs[i], shallow_scores[i]),
            "RRF+Reranker": shallow, "DeepReranker": deep}
        gold = set(question["gold_chunk_ids"])
        groups = question.get("sufficient_evidence_sets", [])
        packed, assembly = runtime.assembler.assemble(question["query"], deep, seed_count=3,
            max_documents=cfg["context_limit"], token_budget=cfg["context_token_budget"])
        packed_ids = {doc["id"] for doc in packed}
        rows.append({"question": question, "methods": {name: {"candidates": entries, "top_k": entries[:3],
            "metrics": measure(gold, entries, 3, groups) if gold else None} for name, entries in methods.items()},
            "context_documents": packed, "assembly": assembly,
            "context_metrics": {"recall_context": len(gold & packed_ids) / len(gold),
                "complete_context": float(any(set(group) <= packed_ids for group in groups))} if gold else None,
            "reranking": rerank, "shared_batch_retrieval_seconds": shared_seconds,
            "batch_question_count": len(questions)})
        if (i + 1) % 10 == 0:
            print(f"retrieval {directory.name}: {i+1}/{len(questions)}", flush=True)
    save_jsonl(target, rows)
    return rows


def retrieval_summary(rows):
    scored = [row for row in rows if row["question"]["gold_chunk_ids"]]
    return {"questions": len(rows), "scored": len(scored), "excluded": len(rows)-len(scored),
        "methods": {name: {key: sum(row["methods"][name]["metrics"][key] for row in scored)/len(scored)
            for key in ["recall_3", "mrr_3", "candidate_recall", "evidence_set_hit_3"]}
            for name in ["BM25", "Dense", "RRF", "RRF+Reranker", "DeepReranker"]},
        "context": {key: sum(row["context_metrics"][key] for row in scored)/len(scored)
            for key in ["recall_context", "complete_context"]},
        "mean_context_documents": sum(len(row["context_documents"]) for row in rows)/len(rows),
        "mean_document_tokens": sum(row["assembly"]["used_document_tokens"] for row in rows)/len(rows)}


def answers(root, rows, cfg, directory, enriched):
    answer_dir = directory / "answers"
    answer_dir.mkdir(exist_ok=True)
    def one(row):
        question = row["question"]
        path = answer_dir / (question["id"] + ".json")
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if "generation" in saved or not cfg.get("retry_failed"):
                return "generation" in saved
        selected_ids = [entry["id"] for entry in row["methods"]["RRF+Reranker"]["top_k"]]
        documents = row["context_documents"] if enriched else [corpus_by_id[i] for i in selected_ids]
        context = {"query_id": question["id"], "query": question["query"], "documents": documents,
            "messages": build_messages(question["query"], documents), "assembly": row["assembly"] if enriched else None}
        started = perf_counter()
        try:
            record = complete_context(context, root, max_tokens=cfg["generation_max_tokens"], structured=True, trace=False)
        except (ValueError, RuntimeError) as error:
            record = {**context, "status": "generation_failed", "generation_error": str(error)}
        ranking = [{"id": document["id"]} for document in documents]
        record.update({"elapsed_seconds": perf_counter()-started,
            "evaluation": {"question": question, "machine_checks": machine_checks(record, question, ranking)}})
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            record["previous_attempts"] = previous.pop("previous_attempts", []) + [previous]
        write_json(path, record)
        print(f"answer {directory.name}: {question['id']} {record['status']}", flush=True)
        return "generation" in record or (cfg.get("retry_failed") and any(text in record.get("generation_error", "") for text in ["HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "连接失败"]))
    corpus_by_id = {document["id"]: document for document in read_jsonl(root / cfg["index_dir"] / "corpus.jsonl")}
    bounded_calls(rows, one, cfg["generation_workers"])
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(answer_dir.glob("*.json"))]
    return records


def judge(root, records, cfg, directory):
    target = directory / "judgments"
    target.mkdir(exist_ok=True)
    api = load_api_settings(root)
    def one(record):
        path = target / (record["query_id"] + ".json")
        if path.exists():
            return True
        if record.get("generation", {}).get("schema_valid") is not True:
            write_json(path, {"question_id": record["query_id"], "valid": False, "reason": "answer_schema_failed"})
            return True
        question = record["evaluation"]["question"]
        messages = [{"role": "system", "content": (
            "你是证据审核员，不是回答者。只输出一个实际JSON对象，不能复述字段定义。"
            "字段：verdict取supported/unsupported/uncertain/not_applicable；complete取true/false/null；"
            "behavior取appropriate/inappropriate/uncertain；reason为中文理由；unsupported_claims为字符串数组。"
            "对answered逐条核对关键结论是否被它引用的本轮正文直接支持，不以常识补证，不因引用编号存在就判支持。"
            "缺少核心部分应complete=false；用户信息不足时追问需具体且不重复已知字段；知识缺口不能当成用户信息缺口。"
            "非answered的verdict为not_applicable，仍审查behavior。标签用于限定问题范围，不代表选中证据充分；"
            "在所选证据不足时合理拒答可以行为恰当，但并不表示端到端任务完成。只报告证据判断，不猜测原故障已复现。")},
            {"role": "user", "content": json.dumps({"query": record["query"], "expected_behavior": question["answerability"],
                "expected_points": question.get("expected_answer_points", []), "documents": record["documents"],
                "decision": record["generation"]["structured_output"]}, ensure_ascii=False)}]
        try:
            raw = generate_answer(messages, api, max_tokens=1536, structured=False, trace=False)
            decision = json.loads(raw["answer"])
            valid = (isinstance(decision, dict) and set(decision) == {"verdict", "complete", "behavior", "reason", "unsupported_claims"}
                and decision["verdict"] in {"supported", "unsupported", "uncertain", "not_applicable"}
                and decision["behavior"] in {"appropriate", "inappropriate", "uncertain"}
                and (decision["complete"] is None or type(decision["complete"]) is bool)
                and isinstance(decision["reason"], str) and isinstance(decision["unsupported_claims"], list)
                and all(isinstance(item, str) for item in decision["unsupported_claims"]))
            result = {"question_id": record["query_id"], "valid": valid, "decision": decision,
                "raw_generation": raw, "scope": "same_model_judge_not_independent_ground_truth"}
        except json.JSONDecodeError:
            result = {"question_id": record["query_id"], "valid": False, "raw_generation": raw, "reason": "judge_json_failed"}
        except (RuntimeError, ValueError) as error:
            write_json(path, {"question_id": record["query_id"], "valid": False, "api_error": str(error)})
            return any(text in str(error) for text in ["HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "连接失败"])
        write_json(path, result)
        print(f"judge: {record['query_id']} valid={result['valid']}", flush=True)
        return True
    bounded_calls(records, one, cfg["generation_workers"])
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(target.glob("*.json"))]


def answer_summary(records, judgments=None):
    import numpy as np
    checks = [record["evaluation"]["machine_checks"] for record in records]
    result = {"records": len(records), "api_failed": sum("generation" not in record for record in records), "schema_valid": sum(item["schema_valid"] for item in checks),
        "numbering_valid": sum(item["numbering_valid"] for item in checks), "by_expected_behavior": {},
        "generation_seconds_p50": float(np.percentile([r["elapsed_seconds"] for r in records], 50)),
        "generation_seconds_p95": float(np.percentile([r["elapsed_seconds"] for r in records], 95)),
        "latency_scope": "API generation per call under bounded batch concurrency, excludes retrieval and model loading, not service SLA",
        "input_tokens": sum((r.get("generation", {}).get("usage") or {}).get("input_tokens", 0) for r in records),
        "output_tokens": sum((r.get("generation", {}).get("usage") or {}).get("output_tokens", 0) for r in records)}
    from collections import Counter
    for expected in sorted({item["expected_status"] for item in checks}):
        selected = [item for item in checks if item["expected_status"] == expected]
        result["by_expected_behavior"][expected] = {"count": len(selected), "observed": dict(Counter(item["observed_status"] for item in selected))}
    if judgments is not None:
        valid = [item for item in judgments if item["valid"]]
        answerable = [item for item in valid if item["decision"]["verdict"] != "not_applicable"]
        result["model_judge"] = {"valid": len(valid), "invalid": len(judgments)-len(valid),
            "answered_verdicts": dict(Counter(item["decision"]["verdict"] for item in answerable)),
            "behavior_verdicts": dict(Counter(item["decision"]["behavior"] for item in valid)),
            "scope": "same generator model, assistant labels, not independent human accuracy"}
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pytorch_docs_release_config_v1.json")
    parser.add_argument("--retry-failed", action="store_true", help="显式重试保存的API失败并保留旧尝试；不重发成功项")
    parser.add_argument("--resume-operational-fix", action="store_true", help="仅在测试前接受验收调度脚本的运行修复，不允许修改检索或生成组件")
    args = parser.parse_args()
    cfg_path = root / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["retry_failed"] = args.retry_failed
    output = root / cfg["output_dir"]
    output.mkdir(exist_ok=True)
    freeze_path = root / cfg["test_freeze"]
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if digest(root / freeze["test_file"]) != freeze["test_sha256"] or digest(root / freeze["corpus_file"]) != freeze["corpus_sha256"]:
        raise ValueError("封存题或语料指纹不一致，禁止正式验收。")
    code_paths = list((root / "src/devtrace").rglob("*.py")) + [Path(__file__), root / "scripts/pytorch_docs_answer_schema.py",
        root / "scripts/pytorch_docs_generate.py", root / "scripts/pytorch_docs_query.py", root / "scripts/pytorch_docs_check_citations.py",
        root / "scripts/pytorch_docs_evaluate_answers.py", root / "scripts/run_retrieval_comparison.py",
        root.parent / "FlashRAG/flashrag/retriever/encoder.py", root.parent / "FlashRAG/flashrag/retriever/retriever.py"]
    code_hashes = {str(path): digest(path) for path in code_paths}
    config_hash = digest(cfg_path)
    identity_path = output / "execution_identity.json"
    identity = {"config_sha256": config_hash, "code_sha256": code_hashes}
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            previous_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            changed_code = {name for name, value in code_hashes.items() if previous_identity["code_sha256"].get(name) != value}
            safe_dispatch_fix = args.resume_operational_fix and changed_code <= {str(Path(__file__))} and previous_identity["config_sha256"] == config_hash
            if freeze.get("status") == "reserved_not_evaluated" and not (output / "frozen_plan.json").exists() and (not (output / "development/retrieval.jsonl").exists() or safe_dispatch_fix):
                write_json(output / "setup_attempts" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json", json.loads(identity_path.read_text(encoding="utf-8")))
                write_json(identity_path, identity)
            else:
                raise ValueError("代码或配置与原验收不同，不能混合续跑或在测试后改策略。")
    else:
        if freeze.get("status") != "reserved_not_evaluated":
            raise ValueError("测试已被其他验收使用，不能当作新测试运行。")
        write_json(identity_path, identity)
    import torch
    torch.set_num_threads(8)
    if cfg["reranker_device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
    from devtrace.retrieval.runtime import ResidentRetriever
    runtime = ResidentRetriever(root, device=cfg["embedding_device"], index_dir=cfg["index_dir"], reranker_device=cfg["reranker_device"])
    try:
        development = read_jsonl(root / cfg["development_file"])
        if any(question.get("split") != "development" for question in development):
            raise ValueError("开发阶段混入非开发题。")
        dev = retrieval(runtime, development, cfg, output / "development")
        dev_metrics = retrieval_summary(dev)
        baseline = dev_metrics["methods"]["RRF+Reranker"]
        enriched = (dev_metrics["context"]["complete_context"] >= baseline["evidence_set_hit_3"]
            and dev_metrics["methods"]["DeepReranker"]["mrr_3"] >= baseline["mrr_3"] + cfg["minimum_mrr_margin"])
        dev_answers = answers(root, dev, cfg, output / "development", enriched)
        write_json(output / "development/summary.json", {"retrieval": dev_metrics,
            "answers": answer_summary(dev_answers), "enriched_selected": enriched, "selection_rule": cfg["selection_rule"]})
        plan_path = output / "frozen_plan.json"
        if not plan_path.exists():
            api = load_api_settings(root)
            execution = json.loads((root / "configs/devtrace_runtime.json").read_text(encoding="utf-8"))
            execution.update({"candidate_depth": cfg["candidate_depth"] if enriched else 5,
                "evidence_assembly": enriched, "context_limit": cfg["context_limit"], "context_token_budget": cfg["context_token_budget"],
                "reranker_max_length": cfg["reranker_max_length"], "reranker_batch_size": cfg["reranker_batch_size"]})
            write_json(root / "configs/devtrace_runtime.json", execution)
            environment = {}
            for name in ["torch", "transformers", "sentence-transformers", "faiss-cpu", "bm25s", "PyStemmer", "datasets", "numpy", "scipy", "PyYAML", "pydantic", "openai", "langchain-core", "langchain-openai", "fastapi", "uvicorn"]:
                try:
                    environment[name] = version(name)
                except PackageNotFoundError:
                    environment[name] = "not_installed_under_this_distribution_name"
            local = json.loads((root / "configs/local_models.json").read_text(encoding="utf-8"))
            weights = {str(path): digest(path) for value in local.values() for path in (root / value).glob("*.safetensors")}
            plan = {"frozen_at": datetime.now(timezone.utc).isoformat(), "config": cfg,
                "runtime_config": execution, "selected": "deep_reranker_with_bounded_context" if enriched else "baseline_reranker_top3",
                "generation_model": api["PARATERA_CHAT_MODEL"], "code_sha256": code_hashes, "model_weights_sha256": weights,
                "packages": environment, "test_sha256": freeze["test_sha256"], "corpus_sha256": freeze["corpus_sha256"],
                "development_summary_sha256": digest(output / "development/summary.json"),
                "test_protocol": "35 answerable retrieval cases plus all 50 generation behaviors; four shallow baselines, deeper reranker and separate context@6; same-model judge is auxiliary; no tuning after test",
                "known_limits": "assistant labels, public sources may be in pretraining, labels not exhaustive, no verified cross-version compatibility"}
            write_json(plan_path, plan)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["code_sha256"] != code_hashes or plan["selected"].startswith("deep") != enriched:
            raise ValueError("冻结方案与当前执行不一致。")
        if freeze.get("release_run_id") != cfg["run_id"]:
            if freeze.get("status") != "reserved_not_evaluated" or freeze.get("test_retrieval_runs") != 0:
                raise ValueError("该测试已消耗，不能重复作为独立验收。")
            write_json(output / "test_freeze_before_evaluation.json", freeze)
            freeze.update({"status": "evaluation_started", "test_retrieval_runs": 1,
                "release_run_id": cfg["run_id"], "consumed_at": datetime.now(timezone.utc).isoformat(),
                "frozen_plan_sha256": digest(plan_path), "no_tuning_after_observation": True})
            write_json(freeze_path, freeze)
            current_groups = set(freeze["source_groups"])
            for ancestor in sorted((root / "data/eval").glob("pytorch_docs_test_freeze_v*.json")):
                if ancestor == freeze_path:
                    continue
                previous = json.loads(ancestor.read_text(encoding="utf-8"))
                overlap = current_groups & set(previous.get("source_groups", []))
                if overlap:
                    write_json(output / "ancestor_freeze_snapshots" / ancestor.name, previous)
                    previous.update({"status": "consumed_via_descendant", "consumed_by_release": cfg["run_id"],
                        "observed_source_groups": sorted(overlap), "own_index_retrieval_not_run": True})
                    write_json(ancestor, previous)
            print("TEST CONSUMED: policy frozen; no further tuning allowed", flush=True)
        test_questions = read_jsonl(root / freeze["test_file"])
        if len(test_questions) != 50 or any(question.get("split") != "test" for question in test_questions):
            raise ValueError("保留测试分区或数量无效。")
        tests = retrieval(runtime, test_questions, cfg, output / "test")
        test_answers = answers(root, tests, cfg, output / "test", enriched)
        judgments = judge(root, test_answers, cfg, output / "test")
        test_summary = {"retrieval": retrieval_summary(tests), "answers": answer_summary(test_answers, judgments),
            "selected_pipeline": plan["selected"], "scope": "source_and_topic_held_out_assistant_labels_same_model_auxiliary_judge"}
        write_json(output / "test/summary.json", test_summary)
        freeze.update({"status": "evaluation_completed", "completed_at": datetime.now(timezone.utc).isoformat(),
            "result_summary_sha256": digest(output / "test/summary.json")})
        write_json(freeze_path, freeze)
        print("RELEASE_TEST_COMPLETE", json.dumps(test_summary, ensure_ascii=False), flush=True)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
