"""离线回归澄清路由、已知信息和用户历史边界；构造样例不代表独立测试效果。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from devtrace.clarification import assess_clarification, VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="data/eval/pytorch_docs_clarification_cases_v1.jsonl")
    parser.add_argument("--output", default="results/pytorch_docs_clarification_v1/regression.json")
    args = parser.parse_args()
    path, output = ROOT / args.cases, ROOT / args.output
    if output.exists():
        parser.error("输出已存在，请使用新路径；不覆盖历史结果。")
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for case in cases:
        decision = assess_clarification(case["query"], case.get("environment"), case.get("history"))
        errors = []
        if decision["needs_clarification"] != case["expected_clarify"]:
            errors.append("routing_mismatch")
        if case.get("expected_missing") is not None and decision["missing_slots"] != case["expected_missing"]:
            errors.append("missing_slots_mismatch")
        if set(case.get("must_not_ask", [])) & set(decision["all_missing_slots"] if "all_missing_slots" in decision else []):
            errors.append("repeated_known_information")
        if any(decision["known_facts"].get(key) != value for key, value in case.get("expected_facts", {}).items()):
            errors.append("known_fact_mismatch")
        if any(key in decision["known_facts"] for key in case.get("absent_facts", [])):
            errors.append("invented_fact")
        if decision["needs_clarification"] and not 1 <= len(decision["questions"]) <= 3:
            errors.append("question_count")
        rows.append({"id": case["id"], "passed": not errors, "errors": errors, "decision": decision})
    result = {"policy_version": VERSION, "scope": "constructed_development_regression_not_independent_quality_evaluation",
        "input": args.cases, "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "counts": {"cases": len(rows), "passed": sum(row["passed"] for row in rows),
            "expected_clarifications": sum(case["expected_clarify"] for case in cases)},
        "api_calls": 0, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["counts"], ensure_ascii=False))
    print("Report:", output)
    if not all(row["passed"] for row in rows):
        print("Failures:", [(row["id"], row["errors"]) for row in rows if not row["passed"]])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
