"""复用已保存的开发候选做阶段归因；不调用模型，不读取封存测试。"""

from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def contains_evidence(ids, evidence_sets):
    return any(set(group) <= set(ids) for group in evidence_sets)


def main():
    relative = "results/pytorch_docs_release_v1/development/retrieval.jsonl"
    records = read_jsonl(ROOT / relative)
    corpus = {row["id"]: row for row in read_jsonl(ROOT / "data/corpus/pytorch_docs_corpus_v4.jsonl")}
    cases, recoveries = [], []
    for line_number, row in enumerate(records, 1):
        question = row["question"]
        if not question["gold_chunk_ids"]:
            continue
        groups = question.get("sufficient_evidence_sets") or [question["gold_chunk_ids"]]
        method = row["methods"]["DeepReranker"]
        candidates = [item["id"] for item in method["candidates"]]
        seeds = [item["id"] for item in method["top_k"]]
        final = [item["id"] for item in row["context_documents"]]
        if contains_evidence(final, groups):
            if not contains_evidence(seeds, groups):
                recoveries.append(question["id"])
            continue
        available = contains_evidence(candidates, groups)
        stage = "Ranking Failure" if available else "Recall Failure"
        case = {"case_id": f"DEV-{len(cases)+1:03d}", "question_id": question["id"],
            "query": question["query"], "source_group_id": question.get("source_group_id"),
            "source_url": question.get("query_source_url"), "primary_failure": stage,
            "basis": "Candidate pool has a complete labeled evidence set but final context does not." if available else "Candidate pool lacks every complete labeled evidence set; required chunks exist in corpus.",
            "review_scope": "deterministic_stage_attribution_against_existing_assistant_labels_not_independent_semantic_review",
            "evidence_sets": groups, "candidate_complete": available, "top3_complete": contains_evidence(seeds, groups),
            "final_context_complete": False,
            "missing_from_context": [{"id": chunk_id,"source_id":corpus[chunk_id]["source_id"],
                "heading_path":corpus[chunk_id].get("heading_path"),"url":corpus[chunk_id].get("url"),
                "deep_rank": next((item["rank"] for item in method["candidates"] if item["id"]==chunk_id),None)}
                for chunk_id in question["gold_chunk_ids"] if chunk_id not in final],
            "methods": row["methods"], "final_context_ids": final, "assembly": row["assembly"],
            "record_path": relative, "record_line": line_number,
            "answer_path": f"results/pytorch_docs_release_v1/development/answers/{question['id']}.json",
            "hypothesis": "Compare query wording and chunk boundaries before increasing depth again." if not available else "Compare seed-only vs reference/neighbor/candidate additions at equal token budget.",
            "optimization_status": "not_run_no_new_metrics"}
        cases.append(case)
    directory = ROOT / "results/pytorch_docs_failure_analysis_v1"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cases.jsonl").write_text("".join(json.dumps(case,ensure_ascii=False)+"\n" for case in cases),encoding="utf-8")
    counts = dict(Counter(case["primary_failure"] for case in cases))
    summary = {"input":relative,"scope":"development_only_existing_results","failure_cases":len(cases),
        "by_primary_stage":counts,"assembly_recovered_queries":recoveries,
        "limitations":["Labels may be incomplete; classification is bounded by current evidence sets.",
            "Deep pool was saved after fusion; cannot distinguish upstream route failure from fusion truncation using absent raw deep-route logs.",
            "Do not infer chunk corruption or semantic answer correctness from ID coverage."]}
    (directory / "summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    badcase = ROOT / "Bad case.md"
    existing = badcase.read_text(encoding="utf-8")
    marker = "\n## 开发集逐题失败归因（failure_analysis_v1）"
    suffix = ""
    if marker in existing:
        existing, previous_section = existing.split(marker, 1)
        next_section = previous_section.find("\n## ")
        if next_section >= 0:
            suffix = previous_section[next_section:]
    section = marker+"\n\n复用release_v1开发集，不重跑模型/测试。按已有充分证据集合机械定位失败阶段，属于标签条件下的归因，不是新的独立人工审核。候选池缺完整证据记Recall；候选齐全但最终缺失记Ranking，后者可能含预算/组装影响，尚未分离。\n\n"
    section += "完整候选、分数、缺失证据和组装原因见`results/pytorch_docs_failure_analysis_v1/cases.jsonl`；Chunk、Generation等需另外核对正文，不能为凑六类直接标注。\n\n| Case | 问题ID | 主失败阶段 | 缺失证据的候选名次 | 优化状态 |\n| --- | --- | --- | --- | --- |\n"
    for case in cases:
        ranks = ", ".join(str(item["deep_rank"]) if item["deep_rank"] is not None else "未入池" for item in case["missing_from_context"])
        section += f"| {case['case_id']} | {case['question_id']} | {case['primary_failure']} | {ranks} | 待切片/组装对照 |\n"
    badcase.write_text(existing+section+suffix,encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
