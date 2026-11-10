"""检查数据批次的 JSONL、唯一 ID、来源关联和候选标准证据；不代表人工标注验收。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read_records(root, paths):
    records = []
    for relative_path in paths:
        path = root / relative_path
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{relative_path}:{line_number} JSON 语法错误") from error
                if not isinstance(record, dict):
                    raise ValueError(f"{relative_path}:{line_number} 必须是 JSON 对象")
                records.append(record)
    return records


def unique_ids(records, field):
    values = [record.get(field) for record in records]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} 必须是非空字符串")
    if len(set(values)) != len(values):
        raise ValueError(f"存在重复 {field}")
    return set(values)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cuda_memory_data_v1.json")
    args = parser.parse_args()
    config = json.loads((root / args.config).read_text(encoding="utf-8"))
    corpus = read_records(root, config["corpus_files"])
    sources = read_records(root, config["source_files"])
    questions = read_records(root, config["evaluation_files"])
    corpus_ids = unique_ids(corpus, "id")
    source_ids = unique_ids(sources, "source_id")
    unique_ids(questions, "id")
    for chunk in corpus:
        if not isinstance(chunk.get("contents"), str) or not chunk["contents"].strip():
            raise ValueError(f"{chunk['id']} 正文为空")
        if chunk["source_id"] not in source_ids or not set(chunk.get("additional_source_ids", [])) <= source_ids:
            raise ValueError(f"{chunk['id']} 的来源不存在")
    for question in questions:
        gold = question.get("gold_chunk_ids")
        if not isinstance(gold, list) or any(not isinstance(value, str) for value in gold):
            raise ValueError(f"{question['id']} 的 gold_chunk_ids 必须是字符串列表")
        if len(gold) != len(set(gold)) or not set(gold) <= corpus_ids:
            raise ValueError(f"{question['id']} 的证据重复或不在 Corpus 中")
        evidence_sets = question.get("sufficient_evidence_sets")
        if evidence_sets is not None:
            if not isinstance(evidence_sets, list) or any(not isinstance(group, list) or not group for group in evidence_sets):
                raise ValueError(f"{question['id']} 的充分证据组格式错误")
            if set(item for group in evidence_sets for item in group) != set(gold):
                raise ValueError(f"{question['id']} 的证据组与 gold 不一致")
        for field in ["query", "query_source_url", "annotation_status"]:
            if not isinstance(question.get(field), str) or not question[field].strip():
                raise ValueError(f"{question['id']} 缺少 {field}")
    actual = {"corpus": len(corpus), "sources": len(sources), "questions": len(questions)}
    if actual != config["expected_counts"]:
        raise ValueError(f"数量与批次清单不一致：{actual}")
    proposed = sum(bool(question["gold_chunk_ids"]) for question in questions)
    reviewed = sum(question["annotation_status"] == "user_reviewed_relevance" for question in questions)
    assistant_reviewed = sum(question["annotation_status"].startswith("assistant_reviewed_") for question in questions)
    print(f"Corpus={len(corpus)}, sources={len(sources)}, questions={len(questions)}")
    print(f"Nonempty candidate evidence={proposed}; coverage gaps={len(questions) - proposed}")
    print(f"User-reviewed relevance={reviewed}; assistant-reviewed={assistant_reviewed}; pending={len(questions) - reviewed - assistant_reviewed}")
    print("Annotation status:", dict(Counter(q["annotation_status"] for q in questions)))
    print("Input SHA256:")
    for relative_path in config["corpus_files"] + config["source_files"] + config["evaluation_files"]:
        print(hashlib.sha256((root / relative_path).read_bytes()).hexdigest(), relative_path)
    print("Structure and references passed; reviewer status is reported above. This check does not verify software-version compatibility.")


if __name__ == "__main__":
    main()
