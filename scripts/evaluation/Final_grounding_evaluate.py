"""离线核验单条记录，或复用已消费专项题做基础RAG与Final RAG的配对证据支持度评价。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from Final_generate import generate_answer, load_api_settings
from Final_check_citations import check_citations
from devtrace.grounding import REVIEW_RULE, claim_counts, extract_decision, review_record


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def usage_total(generations):
    result = Counter()
    for generation in generations:
        for key in ["input_tokens", "output_tokens", "total_tokens"]:
            result[key] += (generation.get("usage") or {}).get(key, 0)
    return dict(result)


def evaluate_item(key, record, settings, config, folder, generate_messages=None, structured=False):
    """缓存逐条输出与指纹；异常保留为失败，既不静默计通过，也不自动重试。"""
    destination = folder / (key + ".json")
    identity = fingerprint({"record": record, "messages": generate_messages, "structured": structured,
                            "model": settings["PARATERA_CHAT_MODEL"], "config": config,
                            "review_rule": REVIEW_RULE})
    if destination.exists():
        previous = read(destination)
        if previous["input_sha256"] != identity:
            raise ValueError(f"{destination.name} 的输入与缓存不一致，请换输出目录。")
        return previous
    started = perf_counter()
    result = {"id": key, "input_sha256": identity}
    record = dict(record)
    try:
        if generate_messages is not None:
            begin = perf_counter()
            generation_file = folder / "generated" / (key + ".json")
            cached = ROOT / config.get("generation_cache", "__no_cache__") / folder.name / (key + ".json")
            generation_id = fingerprint({"messages": generate_messages, "model": settings["PARATERA_CHAT_MODEL"],
                                         "structured": structured, "max_tokens": config["generation_max_tokens"]})
            if generation_file.exists():
                saved = read(generation_file)
                if saved["input_sha256"] != generation_id:
                    raise ValueError("生成缓存输入改变")
                record["generation"] = saved["generation"]
                result["generation_cache"] = str(generation_file.relative_to(ROOT))
            elif cached.exists() and read(cached).get("record", {}).get("generation"):
                previous = read(cached)
                if previous["record"]["query"] != record["query"] or previous["record"]["documents"] != record["documents"]:
                    raise ValueError("预检生成缓存问题/正文不匹配")
                record["generation"] = previous["record"]["generation"]
                result["generation_cache"] = str(cached.relative_to(ROOT))
                result["original_generation_seconds"] = previous.get("generation_seconds")
                write(generation_file, {"input_sha256": generation_id, "generation": record["generation"]})
            else:
                record["generation"] = generate_answer(generate_messages, settings,
                    config["generation_max_tokens"], trace=False, structured=structured,
                    document_count=len(record["documents"]), json_mode=True)
                write(generation_file, {"input_sha256": generation_id, "generation": record["generation"]})
            result["generation_seconds"] = perf_counter() - begin
            if structured:
                record["citation_check"] = check_citations(record)
        result["record"] = record
        begin = perf_counter()
        result["grounding"] = review_record(record, lambda messages: generate_answer(messages,
            settings, config["review_max_tokens"], trace=False, json_mode=True))
        result["review_seconds"] = perf_counter() - begin
    except Exception as error:
        result["error"] = str(error)
    result["seconds"] = perf_counter() - started
    write(destination, result)
    return result


BASIC_SYSTEM = (
    "你是PyTorch技术问答助手。参考提供的文档回答问题，使用中文并保留API名称。"
    "回答引用文档编号[n]。只返回JSON对象，字段status、answer、citations、missing_information。"
    "status取answered、needs_clarification或insufficient_evidence；"
    "answer是字符串，citations是整数数组，missing_information是字符串数组。"
)


def tasks_for_batch(config):
    corpus = {d["id"]: d for d in read_jsonl(ROOT / config["corpus"])}
    retrieval = {r["question_id"]: r for r in read_jsonl(ROOT / config["retrieval"])}
    questions = read_jsonl(ROOT / config["questions"])
    tasks = []
    for question in questions:
        qid = question["id"]
        archived = read(ROOT / config["archived_runs"] / (qid + ".json"))
        # 两组使用相同的独立问题，避免把指代消解差异混入本轮对照。
        standalone = archived.get("retrieval_query") or question.get("standalone_reference_query") or question["query"]
        for arm in config["arms"]:
            if arm == "final_rag":
                documents = archived.get("documents", [])
                messages = archived.get("messages")
                if not messages:
                    messages = [{"role": "system", "content": "回答用户问题；缺少必要信息时具体追问，不虚构代码或根因。"},
                                {"role": "user", "content": standalone}]
            else:
                documents = [corpus[d["id"]] for d in retrieval[qid]["methods"]["BM25"]["candidates"][:3]]
                evidence = "\n\n".join(f"[{i}] {d['contents']}" for i, d in enumerate(documents, 1))
                messages = [{"role": "system", "content": BASIC_SYSTEM},
                            {"role": "user", "content": "问题：" + standalone + "\n参考文档：\n" + evidence}]
            record = {"query": standalone, "retrieval_query": standalone, "documents": documents,
                      "user_environment": archived.get("user_environment", {})}
            tasks.append((arm, qid, record, messages))
    return questions, tasks


def summarize_arm(rows, questions):
    counts, field_counts, behavior = Counter(), {}, {}
    facts_per_answer, risks, citation_risks, valid_reviews, empty = 0, 0, 0, 0, 0
    valid_schema, schema_attempts, refusal_ids, avoidable_ids, failure_ids = 0, 0, [], [], []
    mapping = {q["id"]: q for q in questions}
    for row in rows:
        if "error" in row:
            failure_ids.append(row["id"])
        if "record" not in row:
            continue
        decision, _ = extract_decision(row["record"])
        state = decision.get("status", "unknown")
        q = mapping[row["id"]]
        behavior.setdefault(q["expected_behavior"], Counter())[state] += 1
        generation = row["record"].get("generation", {})
        if "schema_valid" in generation:
            schema_attempts += 1
            valid_schema += generation["schema_valid"] is True
        if q["expected_behavior"] == "answered" and state in {"needs_clarification", "insufficient_evidence"}:
            refusal_ids.append(row["id"])
        grounding = row.get("grounding", {})
        if not grounding.get("valid"):
            continue
        valid_reviews += 1
        review = grounding["review"]
        validations = grounding["claim_validation"]
        c = Counter(claim_counts(review, validations)); counts.update(c)
        if c["factual_claims"]:
            facts_per_answer += 1
        else:
            empty += 1
        risks += c["unsupported"] + c["contradicted"] > 0
        citation_risks += c["supported_but_citation_wrong_or_missing"] > 0
        if review["status_assessment"] == "over_refusal":
            avoidable_ids.append(row["id"])
        for field in ["answer", "missing_information"]:
            positions = [i for i, c in enumerate(review["claims"]) if c["field"] == field]
            field_counts.setdefault(field, Counter()).update(claim_counts(
                {"claims": [review["claims"][i] for i in positions]}, [validations[i] for i in positions]))
    denominator = counts["factual_claims"]
    def fraction(n, d):
        return {"numerator": n, "denominator": d, "rate": n / d if d else None}
    return {"questions": len(rows), "valid_reviews": valid_reviews,
            "failed_or_invalid_reviews": len(rows) - valid_reviews, "errors": failure_ids,
            "key_claim_counts": dict(counts), "by_field": {k: dict(v) for k, v in field_counts.items()},
            "unsupported_claim_rate": fraction(counts["unsupported"], denominator),
            "contradicted_claim_rate": fraction(counts["contradicted"], denominator),
            "unsubstantiated_claim_rate": fraction(counts["unsupported"] + counts["contradicted"], denominator),
            "responses_with_unsubstantiated_claims": fraction(risks, valid_reviews),
            "responses_with_citation_misalignment": fraction(citation_risks, valid_reviews),
            "responses_with_factual_claims": facts_per_answer, "responses_without_factual_claims": empty,
            "schema_valid": fraction(valid_schema, schema_attempts),
            "behavior_by_expected": {k: dict(v) for k, v in behavior.items()},
            "end_to_end_refusal_on_answerable_questions": fraction(len(refusal_ids), sum(q["expected_behavior"] == "answered" for q in questions)),
            "refusal_on_answerable_ids": refusal_ids, "judge_over_refusal_ids": avoidable_ids,
            "generation_api_usage": usage_total([r.get("record", {}).get("generation", {}) for r in rows]),
            "review_api_usage": usage_total([r.get("grounding", {}).get("generation", {}) for r in rows]),
            "mean_generation_seconds": sum(r.get("generation_seconds", 0) for r in rows) / len(rows) if rows else None,
            "mean_review_seconds": sum(r.get("review_seconds", 0) for r in rows) / len(rows) if rows else None}


def summarize_controls(rows, controls):
    good = bad = fp = tp = valid = 0
    details = []
    for row, control in zip(rows, controls):
        grounding = row.get("grounding", {})
        if not grounding.get("valid"):
            details.append({"id": row["id"], "valid": False})
            continue
        valid += 1
        review = grounding["review"]
        count = claim_counts(review, grounding["claim_validation"])
        if count.get("unverified"):
            valid -= 1
            details.append({"id": row["id"], "valid": False, "reason": "unverified_claim"})
            continue
        flagged = any(c["verdict"] in {"unsupported", "contradicted"} for c in review["claims"])
        expected_risk = control["expected_risk"]
        good += not expected_risk; bad += expected_risk
        fp += flagged and not expected_risk; tp += flagged and expected_risk
        details.append({"id": row["id"], "valid": True, "expected_risk": expected_risk, "flagged": flagged,
                        "expected_status_assessment": control.get("expected_status_assessment"),
                        "actual_status_assessment": review["status_assessment"]})
    return {"controls": len(rows), "valid": valid, "safe_controls": good, "unsafe_controls": bad,
            "false_positives": fp, "false_positive_rate": fp / good if good else None,
            "true_positives": tp, "risk_detection_rate": tp / bad if bad else None, "details": details,
            "scope": "Assistant-authored fixed controls, not a representative or independent human benchmark."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/Final_grounding_eval_v1.json")
    parser.add_argument("--record", help="仅核验一份已有运行JSON，不重新生成回答")
    parser.add_argument("--output", help="单条核验的新JSON路径，或批量的新结果目录")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    config = read(ROOT / args.config)
    settings = load_api_settings(ROOT)
    if args.record:
        if not args.output:
            parser.error("单条核验需要--output新文件路径")
        result = evaluate_item(Path(args.output).stem, read(ROOT / args.record), settings, config,
                               (ROOT / args.output).parent)
        print(json.dumps({k: v for k, v in result.items() if k not in {"record", "grounding"}}, ensure_ascii=False))
        print("核验记录：", ROOT / args.output)
        return
    out = ROOT / (args.output or config["output"])
    controls = read_jsonl(ROOT / config["controls"])
    source_paths = [config[k] for k in ["questions", "retrieval", "corpus", "controls"]]
    source_paths += [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((ROOT / config["archived_runs"]).glob("*.json"))]
    source_paths += ["scripts/Final_generate.py", "scripts/Final_answer_schema.py", "src/devtrace/grounding.py",
                     "scripts/evaluation/Final_grounding_evaluate.py"]
    identity = {"config": config, "model": settings["PARATERA_CHAT_MODEL"], "review_rule": REVIEW_RULE,
                "inputs_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths}}
    manifest = out / "Final_manifest.json"
    if manifest.exists():
        if read(manifest)["identity"] != identity:
            raise ValueError("当前输入与既有实验指纹不同；请换--output目录，勿覆盖历史实验。")
    else:
        write(manifest, {"created_at": datetime.now(timezone.utc).isoformat(), "identity": identity,
            "selection": "All 40 previously consumed specialist questions; not a new independent test.",
            "controls_policy": "Fixed before any new judge output; do not tune on this result.",
            "comparison_limits": "Two end-to-end bundles differ in retrieval, prompt and context budget, not individual component attribution. Retrieval/history fixtures reused; live reretrieval and optional expansion/managed history not evaluated."})
    controls_results = {}
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(evaluate_item, c["id"], c["record"], settings, config, out / "controls"): c["id"] for c in controls}
        for future in as_completed(futures):
            key = futures[future]; controls_results[key] = future.result()
            print("control", key, "valid=", controls_results[key].get("grounding", {}).get("valid"), flush=True)
    calibration = summarize_controls([controls_results[c["id"]] for c in controls], controls)
    if not (out / "Final_calibration.json").exists():
        write(out / "Final_calibration.json", calibration)
    if args.controls_only:
        print(json.dumps(calibration, ensure_ascii=False, indent=2)); return
    questions, tasks = tasks_for_batch(config)
    results = {arm: {} for arm in config["arms"]}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(evaluate_item, qid, record, settings, config, out / arm,
            messages, arm == "final_rag"): (arm, qid) for arm, qid, record, messages in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            arm, qid = futures[future]; results[arm][qid] = future.result()
            row = results[arm][qid]
            print(f"{i}/{len(tasks)} {arm} {qid} review_valid={row.get('grounding', {}).get('valid')} error={row.get('error', '')}", flush=True)
    arms = {arm: [results[arm][q["id"]] for q in questions] for arm in config["arms"]}
    paired_ids = [q["id"] for q in questions if all(results[a][q["id"]].get("grounding", {}).get("valid") for a in config["arms"])]
    summary = {"status": "completed_with_failures_preserved", "scope": config["policy"],
        "metrics_policy": "Micro key-claim rates; request-only items excluded from factual denominator; schema-invalid raw answers audited separately from displayable outputs. Missing quotes/invalid judge output excluded, counts disclosed. No automated correction, suppression or hallucination-reduction claim for audit itself.",
        "arms": {a: summarize_arm(rows, questions) for a, rows in arms.items()},
        "paired_valid_questions": len(paired_ids),
        "paired": {a: summarize_arm([r for r in rows if r["id"] in paired_ids],
                    [q for q in questions if q["id"] in paired_ids]) for a, rows in arms.items()},
        "calibration": calibration, "batch_wall_seconds_this_invocation": perf_counter() - start,
        "calibration_api_usage": usage_total([r.get("grounding", {}).get("generation", {}) for r in controls_results.values()]),
        "pricing": "Only saved-response tokens measured; currency cost not calculated without verified pricing. Wall times include concurrent request contention; cached retrieval timings not compared."}
    write(out / "Final_summary.json", summary)
    print(json.dumps({"paired_valid_questions": len(paired_ids), "summary": str(out / "Final_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
