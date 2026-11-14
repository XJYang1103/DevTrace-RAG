"""复用开发集检索结果批量生成回答；支持续跑，机器检查与语义审核分开保存。"""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from pytorch_docs_generate import complete_context, load_api_settings
from pytorch_docs_query import build_messages


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def machine_checks(record, question, ranking):
    """只报告字段、引用编号、标签下的行为与证据覆盖，不自动给语义正确率。"""
    generated = record.get("generation", {})
    decision = generated.get("structured_output", {})
    citations = record.get("citation_check", {})
    expected = "answer" if question["gold_chunk_ids"] else question["answerability"]
    expected_status = "answered" if question["gold_chunk_ids"] else (
        "needs_clarification" if question["answerability"] == "needs_clarification" else "insufficient_evidence")
    selected = {item["id"] for item in ranking}
    groups = question.get("sufficient_evidence_sets", [])
    return {
        "expected_behavior": expected,
        "expected_status": expected_status,
        "observed_status": decision.get("status", "generation_or_schema_failed"),
        "schema_valid": generated.get("schema_valid") is True,
        "numbering_valid": record.get("status") == "generated_numbering_checked_not_semantically_verified",
        "retrieved_complete_gold_set": any(set(group) <= selected for group in groups) if groups else None,
        "cited_numbers": citations.get("cited_numbers", []),
        "semantic_review_status": "not_reviewed",
        "needs_behavior_review": decision.get("status") != expected_status,
    }


def summarize(root, settings, output, questions):
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "answers").glob("*.json"))]
    checks = [record["evaluation"]["machine_checks"] for record in records]
    review_path = output / "semantic_reviews.jsonl"
    reviews = read_jsonl(review_path) if review_path.exists() else []
    if len({review["question_id"] for review in reviews}) != len(reviews) or not {review["question_id"] for review in reviews} <= {r["query_id"] for r in records}:
        raise ValueError("审核记录重复或未关联已生成题。")
    summary = {
        "status": "development_machine_checks_not_semantic_accuracy",
        "planned": len(questions), "completed_records": len(records),
        "api_failed": sum("generation" not in record for record in records),
        "schema_valid": sum(item["schema_valid"] for item in checks),
        "numbering_valid": sum(item["numbering_valid"] for item in checks),
        "behavior_review_flags": sum(item["needs_behavior_review"] for item in checks),
        "semantic_reviewed": sum(review.get("review_type") == "assistant_semantic_review_not_independent_human" for review in reviews),
        "reviewed_records": len(reviews),
        "by_expected_behavior": {},
    }
    for behavior in sorted({item["expected_behavior"] for item in checks}):
        selected = [item for item in checks if item["expected_behavior"] == behavior]
        summary["by_expected_behavior"][behavior] = {
            "count": len(selected), "observed_status": dict(Counter(item["observed_status"] for item in selected)),
        }
    if settings.get("previous_results"):
        old_records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((root / settings["previous_results"] / "answers").glob("*.json"))]
        old = {record["query_id"]: record for record in old_records}
        paired = [record for record in records if record["query_id"] in old]
        if any(record["evaluation"]["question"] != old[record["query_id"]]["evaluation"]["question"]
               or record["documents"] != old[record["query_id"]]["documents"] for record in paired):
            raise ValueError("新旧问题或证据不同，不能作配对观察。")
        summary["previous_contract_observation"] = {"paired": len(paired),
            "old_schema_valid": sum(old[r["query_id"]]["generation"].get("schema_valid") is True for r in paired),
            "new_schema_valid": sum(r.get("generation", {}).get("schema_valid") is True for r in paired),
            "note": "Same questions/documents; prompt, JSON mode and status contract changed together. Not a single-variable causal experiment or semantic accuracy."}
    write_json(output / "summary.json", summary)
    (output / "review_queue.jsonl").write_text("".join(json.dumps({
        "question_id": r["query_id"], "answer_file": str((output / "answers" / (r["query_id"] + ".json")).relative_to(root)),
        **r["evaluation"]["machine_checks"],
    }, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    lines = [f"# {settings.get('run_id', '开发集')} 回答评价", "",
        "复用保存的重排Top-3调用生成API；未重新检索、未重建索引、未运行保留测试。", "",
        f"计划{len(questions)}题，已保存{len(records)}条；API失败{summary['api_failed']}条；字段通过{summary['schema_valid']}条；编号通过{summary['numbering_valid']}条。",
        "机器检查不等于答案正确性、引用支持度或追问质量审核。", "",
        "| 标签要求 | 题数 | 模型状态分布 |", "| --- | ---: | --- |"]
    for behavior, values in summary["by_expected_behavior"].items():
        lines.append(f"| {behavior} | {values['count']} | {json.dumps(values['observed_status'], ensure_ascii=False)} |")
    if "previous_contract_observation" in summary:
        observation = summary["previous_contract_observation"]
        lines += ["", f"与旧输出约定配对{observation['paired']}题：旧字段通过{observation['old_schema_valid']}条，新字段通过{observation['new_schema_valid']}条。",
            "问题和所选正文相同；提示词、JSON模式及状态约定一起变更，不能归因于单一改动，也不能视为事实正确率提升。数据仍是v4，v5指本轮回答输出策略及结果版本。"]
    lines += ["", "## 输入、调用、输出", "",
        f"- 输入：`{settings['retrieval_results']}/topk.jsonl`、`excluded.jsonl` 与 `{settings['corpus']}`。",
        "- 调用：pytorch_docs_evaluate_answers.py → build_messages() → complete_context() → 字段和引用编号检查 → 保存逐题记录。",
        "- 生成只看到query与选中正文；gold、answerability、expected_answer_points不进入messages。",
        f"- 输出：`{settings['output_dir']}/answers/`、`summary.json`、`review_queue.jsonl`、`manifest.json`。", "",
        "## 需要掌握与阅读入口", "",
        f"- 区分格式、行为与语义：看 `{settings['output_dir']}/summary.json` 的 schema_valid、numbering_valid、by_expected_behavior；这些不是事实正确率。",
        f"- 核对具体回答：看 `{settings['output_dir']}/answers/` 内的 generation.structured_output、documents、evaluation.question 与 citation_check。",
        f"- 定位待审核题：看 `{settings['output_dir']}/review_queue.jsonl` 的 needs_behavior_review 和 retrieved_complete_gold_set。标注未穷尽时也需检查替代证据。",
        "- 需要看实现时只看本脚本machine_checks()，以及pytorch_docs_generate.py的complete_context()；无需逐行阅读辅助代码。",
        "- 当前Schema区分answered、needs_clarification和insufficient_evidence；状态匹配仍不能证明追问具体或答案有依据。", "",
        "## 结论边界", "",
        "助手审核开发标签不是独立人工标注。检索标签不足不代表任何回答都错误；需要逐条检查结论与本轮正文。",
        "未追加模型裁判调用；不将生成模型的自我判断当作独立评价。语义审核另存semantic_reviews.jsonl，未审核部分保持unknown。"]
    lines += ["", "## 怎么学、掌握到什么程度", "",
        "### 先判断程序是否接受了输出", "",
        f"看`{settings['output_dir']}/summary.json`的schema_valid和numbering_valid，再到对应answers文件看validation_error与raw_output。字段通过说明符合当前输出约定，不能解释为事实正确。需要能区分API失败、JSON/字段失败、编号不一致。", "",
        "### 再判断模型是否选择了合适的行为", "",
        "按evaluation.question.answerability → generation.structured_output.status → missing_information的顺序阅读。需要用户补代码、报错或环境时应具体追问；问题清楚但文献不支持时应说明知识缺口。状态和标签一致只是待审核信号，还要看追问是否必要、具体。", "",
        "### 最后判断结论与引用是否站得住", "",
        "按query → documents → answer → citation_check阅读。将核心结论与其引用编号对应的正文核对；看正文是否直接支持、是否覆盖全部核心问题、是否擅自增加版本或API结论。不要用自己知道的常识替缺失证据补证明。", "",
        "### 定位失败阶段，而不是只看均分", "",
        "看machine_checks.retrieved_complete_gold_set，再看semantic_reviews.jsonl的groundedness、task_completion、citation_support和finding。所选正文缺关键内容，先检查检索/证据组装；正文已齐但答错或遗漏，检查生成。标注可能未穷尽替代证据，不能只凭gold没命中就断言无据。", "",
        f"本轮已有{summary['reviewed_records']}条另存审核记录，其中{summary['semantic_reviewed']}条内容审核；助手审核不是独立人工评价。未审核部分不计事实正确率。", "",
        "学习完成标准：能指出一个结果的问题发生在哪一层，并给出对应字段或正文依据。无需逐行读批量调度、文件读写等辅助代码。"]
    report = root / settings["report"]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pytorch_docs_answer_eval_config_v5.json")
    parser.add_argument("--retry-failed", action="store_true", help="显式重试已记录的API失败，不重试格式错误或有效回答")
    args = parser.parse_args()
    settings = json.loads((root / args.config).read_text(encoding="utf-8"))
    base = root / settings["retrieval_results"]
    questions = read_jsonl(root / settings["evaluation_file"])
    if not questions or any(q.get("split") != "development" for q in questions):
        raise ValueError("此入口只允许开发集，不能运行保留测试。")
    rows = read_jsonl(base / "topk.jsonl") + read_jsonl(base / "excluded.jsonl")
    by_id = {row["question"]["id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {q["id"] for q in questions}:
        raise ValueError("检索结果和评价题不一致。")
    corpus_path = root / settings["corpus"]
    corpus = {doc["id"]: doc for doc in read_jsonl(corpus_path)}
    retrieval_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    corpus_key = str(corpus_path.relative_to(root)).replace("\\", "/")
    input_hashes = {name.replace("\\", "/"): digest for name, digest in retrieval_manifest["inputs_sha256"].items()}
    if hashlib.sha256(corpus_path.read_bytes()).hexdigest() != input_hashes[corpus_key]:
        raise ValueError("语料与重排结果指纹不同。")
    for question in questions:
        if by_id[question["id"]]["question"] != question:
            raise ValueError("题目或标签与检索时不一致，不能直接复用结果。")
        if any(item["id"] not in corpus for item in by_id[question["id"]]["methods"][settings["method"]]["top_k"]):
            raise ValueError("候选无法关联语料。")
    api = load_api_settings(root)
    files = [root / args.config, root / settings["evaluation_file"], corpus_path, base / "topk.jsonl",
        base / "excluded.jsonl", base / "manifest.json", Path(__file__), root / "scripts/pytorch_docs_generate.py",
        root / "scripts/pytorch_docs_query.py", root / "scripts/pytorch_docs_answer_schema.py", root / "scripts/pytorch_docs_check_citations.py"]
    if settings.get("previous_results"):
        previous = root / settings["previous_results"]
        files += [previous / "manifest.json"] + sorted((previous / "answers").glob("*.json"))
    signature = {"settings": settings, "model": api["PARATERA_CHAT_MODEL"], "base_url": api["PARATERA_BASE_URL"],
        "inputs_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    output = root / settings["output_dir"]
    manifest_path = output / "manifest.json"
    if output.exists():
        if not manifest_path.exists() or json.loads(manifest_path.read_text(encoding="utf-8"))["signature"] != signature:
            raise ValueError("已存在结果与本次配置、模型或输入不同，拒绝混合续跑。")
    else:
        (output / "answers").mkdir(parents=True)
        write_json(manifest_path, {"created_at": datetime.now(timezone.utc).isoformat(), "signature": signature,
            "scope": "development_only", "trace": False, "generation_max_retries": 0,
            "evaluation_labels_sent_to_model": False, "semantic_accuracy": "not_computed"})
    workers = settings.get("max_workers", 1)
    if not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("批量并发数必须在1至4之间。")

    def generate_one(number, question):
        query_id = question["id"]
        if Path(query_id).name != query_id or "/" in query_id or "\\" in query_id:
            raise ValueError("问题ID不可用于文件路径。")
        target = output / "answers" / (query_id + ".json")
        if target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if "generation" in saved or not args.retry_failed:
                return False
        ranking = by_id[query_id]["methods"][settings["method"]]["top_k"]
        documents = [corpus[item["id"]] for item in ranking]
        context = {"query_id": query_id, "query": question["query"], "documents": documents,
            "messages": build_messages(question["query"], documents),
            "retrieval": {"method": settings["method"], "saved_ranking": ranking}}
        started = perf_counter()
        try:
            record = complete_context(context, root, max_tokens=settings["max_tokens"], trace=False, structured=True)
        except (RuntimeError, ValueError) as error:
            record = {**context, "status": "generation_failed", "generation_error": str(error)}
        record["elapsed_seconds"] = perf_counter() - started
        record["evaluation"] = {"question": question, "machine_checks": machine_checks(record, question, ranking)}
        if target.exists():
            previous_attempt = json.loads(target.read_text(encoding="utf-8"))
            record["previous_attempts"] = previous_attempt.pop("previous_attempts", []) + [previous_attempt]
        write_json(target, record)
        print(f"{number}/{len(questions)} {query_id}: {record['status']}", flush=True)
        return record["status"] == "generation_failed"

    jobs = iter(enumerate(questions, 1))
    stopped = False
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        for _ in range(workers):
            job = next(jobs, None)
            if job is not None:
                pending.add(executor.submit(generate_one, *job))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            outcomes = [future.result() for future in finished]
            if any(outcomes):
                stopped = True
                print("API failed; finish in-flight calls and stop submitting. Checkpoints retained; no automatic retry.", flush=True)
            if not stopped:
                for _ in finished:
                    job = next(jobs, None)
                    if job is not None:
                        pending.add(executor.submit(generate_one, *job))
    summary = summarize(root, settings, output, questions)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["api_failed"] or summary["completed_records"] != len(questions):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
