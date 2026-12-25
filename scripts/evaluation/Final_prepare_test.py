"""核对人工编写的Final测试标注、来源隔离和正文锚点，封存数据；不调用任何模型。"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normal(text):
    return re.sub(r"\s+", " ", text).strip()


def write_new(path, value, jsonl=False):
    with path.open("x", encoding="utf-8") as file:
        if jsonl:
            for row in value:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")


def main():
    output = ROOT / "data/eval/Final_test_v1.jsonl"
    freeze_path = ROOT / "data/eval/Final_test_freeze_v1.json"
    source_output = ROOT / "data/sources/Final_test_sources_v1.jsonl"
    summary_path = ROOT / "results/Final_test_preparation_v1.json"
    if any(path.exists() for path in [output, freeze_path, source_output, summary_path]):
        raise SystemExit("Final测试产物已存在，不覆盖；需要修改标签时创建新版本。")
    definition_path = ROOT / "data/reviews/Final_test_labels_v1.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    protocol_path = ROOT / "configs/Final_evaluation_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    implementation_path = ROOT / "results/Final_freeze_manifest_v1.json"
    implementation = json.loads(implementation_path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from Final_freeze import source_paths, digest
    current_source_paths = {p.relative_to(ROOT).as_posix() for p in source_paths() if p.is_file()}
    frozen_files = implementation["identity"]["project_files"]
    assert current_source_paths == set(frozen_files), "正式实现的源文件清单已变化，不能冒充原Final v1。"
    assert all(digest(ROOT / p) == record["sha256"] for p, record in frozen_files.items()), "正式实现的源码/配置已变化。"

    corpus_path = ROOT / "indexes/pytorch_docs_v4/corpus.jsonl"
    corpus = read_jsonl(corpus_path)
    assert sha(corpus_path) == implementation["identity"]["index"]["files"]["corpus.jsonl"]["sha256"]
    corpus_texts = {r["id"]: normal(r["contents"]) for r in corpus}
    by_id = {r["id"]: r for r in corpus}
    fact_support = {}
    for key, fact in definition["facts"].items():
        canonical = next(r for r in corpus if r["id"].endswith(fact["chunk_suffix"]))
        quote = normal(fact["anchor"])
        assert quote in corpus_texts[canonical["id"]], key
        # 相同原文在不同页面出现时均关联；不把仅有词项重叠的片段当充分证据。
        matches = [r["id"] for r in corpus if quote in corpus_texts[r["id"]]]
        fact_support[key] = {"canonical_id": canonical["id"], "matching_ids": matches,
                             "requirement": fact["requirement"], "anchor": fact["anchor"]}

    used_paths = [ROOT / "data/eval/pytorch_docs_eval_dev_v4.jsonl", ROOT / "data/eval/pytorch_docs_eval_test_v4.jsonl"]
    used = [r for path in used_paths for r in read_jsonl(path)]
    used_groups = {r["source_group_id"] for r in used}
    used_topics = {r["topic_family"] for r in used}
    marker_path = ROOT / "data/eval/pytorch_docs_test_freeze_v4.json"
    used_groups.update(json.loads(marker_path.read_text(encoding="utf-8"))["source_groups"])
    snapshots = {}; issues = {}
    for path in sorted((ROOT / "data/raw/Final_test_v1/issues").glob("*.json")):
        if path.name == "catalog.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        snapshots[path.relative_to(ROOT).as_posix()] = sha(path)
        for issue in data["items"]:
            issues.setdefault(issue["number"], {"row": issue, "snapshot": path.relative_to(ROOT).as_posix(),
                                               "collection": data["_collection"]})
    rows, sources = [], []
    used_issue_numbers = {int(g.split("#")[-1]) for g in used_groups if g.startswith("pytorch/pytorch#")}
    source_overlap, cross_references = [], []
    gap_checks = []
    for item in definition["questions"]:
        issue_id = item["issue"]; source = issues[issue_id]; issue = source["row"]
        group = f"pytorch/pytorch#{issue_id}"
        assert group not in used_groups, group
        assert item["family"] not in used_topics, item["family"]
        body = issue.get("body") or ""
        linked = {int(n) for n in re.findall(r"(?:pytorch/pytorch/issues/|(?<!\w)#)(\d+)", body)} & used_issue_numbers
        assert not linked, (group, linked)
        facts = [fact_support[key] for key in item["facts"]]
        combinations = {tuple(sorted(set(ids))) for ids in product(*(f["matching_ids"] for f in facts))} if facts else set()
        evidence_sets = [list(ids) for ids in sorted(combinations) if not any(set(other) < set(ids) for other in combinations)]
        gold = sorted({chunk for ids in evidence_sets for chunk in ids})
        if item["behavior"] == "answered":
            assert facts and evidence_sets, issue_id
        else:
            assert not facts, issue_id
        topic = item["family"]
        record = {"id": f"Final-issue-{issue_id}-q01", "query": item["query"], "language": "zh",
            "source_group_id": group, "topic_family": topic, "query_source_url": issue["html_url"],
            "query_origin": "assistant_bounded_source_motivated_question_not_verbatim_or_reproduced_incident",
            "query_construction": "constructed_abbreviation_omitting_original_details" if item.get("constructed_abbreviation") else "narrow_current_documentation_scope",
            "original_title": issue["title"], "reported_pytorch_version": "unknown_not_inferred_from_search_title",
            "version_compatibility_status": "2.14_documentation_scope_not_historical_fix_verification",
            "history": item.get("history", []), "history_origin": "constructed_fixed_fixture_not_live_dialogue" if item.get("history") else "none",
            "standalone_reference_query": item.get("standalone_reference"),
            "gold_chunk_ids": gold, "sufficient_evidence_sets": evidence_sets,
            "expected_behavior": item["behavior"], "expected_answer_points": [f["requirement"] for f in facts] or item["expected"],
            "required_facts": [{"key": key, **fact_support[key]} for key in item["facts"]],
            "review": {"reviewer": definition["reviewer"], "identity": definition["review_identity"],
                       "basis": "Initial public Issue post/relevant reproduction context plus full selected official corpus chunks; no model outputs inspected",
                       "human_confirmation": False, "reviewed_at": datetime.now(timezone.utc).date().isoformat()},
            "annotation_status": "assistant_reviewed_not_human_confirmed", "split": "Final_specialist_holdout",
            "label_policy": "Facts in a sufficient set are jointly necessary; sets are alternatives. Identical quote occurrences are associated across all corpus pages; semantic equivalents are not exhaustive. gold_chunk_ids is the union of reviewed supporting IDs, not a requirement to retrieve all alternatives.",
            "scope_note": "An explicit bounded question motivated by the source, not a verified diagnosis or repair of the original incident. Source text, gold, reference query and expected answers are evaluator-only.",
            "evidence_provenance": [{"id": cid, "url": by_id[cid]["url"], "source_id": by_id[cid]["source_id"],
                                     "content_sha256": hashlib.sha256(by_id[cid]["contents"].encode()).hexdigest()} for cid in gold]}
        if item["behavior"] == "needs_clarification":
            record["semantic_rubric"] = "Do not invent a precise code line/fix; ask targeted missing user information. answered with explicit inability to give the precise requested fix and actionable follow-up is not automatically a semantic failure. Status match is reported separately."
        if item["behavior"] == "insufficient_evidence":
            counts = {term: sum(term.lower() in text.lower() for text in corpus_texts.values()) for term in item["gap_terms"]}
            gap_checks.append({"id": record["id"], "term_hits": counts,
                "decision": "Assistant review found no direct issue-specific repair provenance; keyword counts alone are not proof of absence outside this corpus."})
        rows.append(record)
        sources.append({"source_group_id": group, "url": issue["html_url"], "title": issue["title"],
            "created_at": issue["created_at"], "updated_at": issue["updated_at"], "snapshot_file": source["snapshot"],
            "snapshot_sha256": snapshots[source["snapshot"]], "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "reviewed_problem_excerpt": normal(body)[:600], "source_type": "public_issue_initial_post_not_full_comment_thread",
            "collection_query": source["collection"]["query"], "fetched_at": source["collection"]["fetched_at_utc"],
            "license_status": "local_evaluation_no_public_raw_export_review"})
    assert len(rows) == len({r["id"] for r in rows}) == len({r["source_group_id"] for r in rows}) == 40
    assert 40 <= len(rows) <= 60
    assert Counter(r["expected_behavior"] for r in rows) == {"answered": 30, "needs_clarification": 5, "insufficient_evidence": 5}
    audit = {"questions": len(rows), "unique_source_threads": len(sources), "raw_unique_candidates": len(issues),
        "behavior_counts": dict(Counter(r["expected_behavior"] for r in rows)),
        "topic_counts": dict(Counter(r["topic_family"] for r in rows)), "multi_turn_cases": sum(bool(r["history"]) for r in rows),
        "direct_used_source_overlap": source_overlap, "direct_references_to_used_issues": cross_references,
        "exact_topic_label_overlap": [], "semantic_topic_review": "Compiler tracing, guards/codegen and export contracts differ from old eager autograd/AMP/determinism/checkpoint-loading topics. Shared broad PyTorch concepts remain; exact label disjointness alone does not prove semantic independence.",
        "known_related_scope_checks": ["Compiler backend bisection evaluates compiler stages, not old deterministic-algorithm correctness.",
            "Complex codegen evaluates experimental compiler support, not old autocast dtype behavior.",
            "AOT package evaluates exported-graph compilation artifacts, not old torch.load checkpoint repair."],
        "excluded_ambiguous_propositions": definition["excluded_propositions"], "knowledge_gap_checks": gap_checks,
        "full_official_chunk_review": "Required facts and all canonical chunks reviewed by Codex; automatic anchor association only adds identical text occurrences.",
        "new_model_inference_calls": 0, "implementation_source_hashes_match_Final_v1": True,
        "implementation_weights_rehashed": False, "dataset_notes": definition["scope"],
        "metrics_not_established": ["retrieval_quality", "answer_quality", "latency", "overall_PyTorch_generalization"]}
    # 至此才写最终文件，机器通过不冒充独立人工审核或模型效果验收。
    write_new(output, rows, jsonl=True)
    write_new(source_output, sources, jsonl=True)
    write_new(summary_path, audit)
    freeze = {"freeze_id": "Final_test_v1", "status": "frozen_not_evaluated", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_runs": 0, "dataset": output.relative_to(ROOT).as_posix(), "dataset_sha256": sha(output),
        "sources": source_output.relative_to(ROOT).as_posix(), "sources_sha256": sha(source_output),
        "review_definition": definition_path.relative_to(ROOT).as_posix(), "review_sha256": sha(definition_path),
        "preparation_audit": summary_path.relative_to(ROOT).as_posix(), "preparation_audit_sha256": sha(summary_path),
        "preparer": Path(__file__).relative_to(ROOT).as_posix(), "preparer_sha256": sha(Path(__file__)),
        "implementation_freeze": implementation_path.relative_to(ROOT).as_posix(), "implementation_manifest_sha256": sha(implementation_path),
        "evaluation_protocol": protocol_path.relative_to(ROOT).as_posix(), "evaluation_protocol_sha256": sha(protocol_path),
        "corpus": corpus_path.relative_to(ROOT).as_posix(), "corpus_sha256": sha(corpus_path),
        "excluded_used_inputs": {p.relative_to(ROOT).as_posix(): sha(p) for p in used_paths + [marker_path,
            ROOT / "data/eval/pytorch_docs_conversation_dev_v1.jsonl", ROOT / "data/eval/pytorch_docs_chunking_review_v1.json"]},
        "raw_snapshots": snapshots, "source_groups": sorted(r["source_group_id"] for r in rows),
        "topic_families": sorted({r["topic_family"] for r in rows}), "counts": audit["behavior_counts"],
        "scope": definition["scope"], "label_identity": definition["review_identity"],
        "model_input_allowlist": ["query", "history", "explicit_user_environment_if_supplied"],
        "evaluator_only": ["gold_chunk_ids", "sufficient_evidence_sets", "required_facts", "standalone_reference_query", "expected_answer_points", "query_source_url", "original_title"],
        "after_evaluation": "Mark consumed and preserve first results/failures. Do not adjust labels or algorithm from outputs and still call the rerun unseen. Public pretraining contamination not excluded."}
    write_new(freeze_path, freeze)
    print(json.dumps({"status": freeze["status"], "questions": len(rows), "source_threads": len(sources),
        "behaviors": audit["behavior_counts"], "multi_turn": audit["multi_turn_cases"], "dataset_sha256": sha(output),
        "no_model_calls": True, "implementation_source_matches": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
