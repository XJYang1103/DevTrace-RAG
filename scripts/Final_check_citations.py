"""离线检查回答引用的编号；不判断引用正文是否支持结论。

检查引用编号是否合法并映射到本轮证据；不要求所有证据都被引用，也不验证正文支持性。

python -B -X utf8 scripts/Final_check_citations.py --answer results/pytorch_docs_query_v1/memory_difference_answer.json
"""

import argparse
import json
from pathlib import Path
import re


def check_citations(record):
    """dict → dict；[1][2] 或 [1, 2] 均可识别，只检查数字引用。"""
    answer = record["generation"]["answer"]
    documents = record["documents"]
    if not isinstance(answer, str) or not isinstance(documents, list):
        raise ValueError("需要字符串 answer 和列表 documents。")
    groups = re.findall(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]", answer)
    cited = sorted({int(number) for group in groups for number in re.findall(r"\d+", group)})
    invalid = [number for number in cited if not 1 <= number <= len(documents)]
    generation = record["generation"]
    decision = generation.get("structured_output", {})
    is_insufficient = generation.get("schema_valid") is True and decision.get("status") in {"insufficient_evidence", "needs_clarification"}
    return {
        "answer_status": decision.get("status", "unstructured"),
        "numeric_citation_required": not is_insufficient,
        "schema_failed": generation.get("schema_valid") is False,
        "document_count": len(documents), "cited_numbers": cited,
        "invalid_numbers": invalid, "has_numeric_citations": bool(cited),
        "cited_documents": [
            {"number": number, "id": documents[number - 1]["id"],
            "url": documents[number - 1].get("url")}
            for number in cited if 1 <= number <= len(documents)
        ],
        "uncited_numbers": [number for number in range(1, len(documents) + 1) if number not in cited],
        "scope": "numeric_reference_check_only_not_semantic_support",
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", required=True, help="生成脚本保存的回答 JSON")
    args = parser.parse_args()
    record = json.loads((root / args.answer).read_text(encoding="utf-8"))
    result = check_citations(record)
    print(f"证据条数：{result['document_count']}")
    print(f"已引用编号：{result['cited_numbers']}")
    print(f"越界编号：{result['invalid_numbers']}")
    print(f"未引用证据：{result['uncited_numbers']}（未引用本身不代表错误）")
    if not result["numeric_citation_required"]:
        print("本条是经过字段校验的证据不足状态，不要求生成答案引用。状态是否合理仍需语义审核。")
    for document in result["cited_documents"]:
        print(f"[{document['number']}] {document['id']}\n    {document['url']}")
    print("此检查只验证编号映射，不能证明结论得到证据支持或每条结论都附了引用。")
    if (result["schema_failed"] or result["invalid_numbers"]
            or (result["numeric_citation_required"] and not result["has_numeric_citations"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
