"""批量采集入库：保留旧片段、正文去重、真实 tokenizer 长度检查、隔离未审核问题。"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pytorch_docs_collection_prepare_v4.json")
    args = parser.parse_args()
    settings = json.loads((root / args.config).read_text(encoding="utf-8"))
    outputs = {key: root / value for key, value in settings.items() if key.startswith("output_")}
    if any(path.exists() for path in outputs.values()):
        parser.error("产物已存在，不覆盖已有采集批次。")
    inputs = [root / settings["base_corpus"], *[root / p for p in settings["corpus_inputs"] + settings["source_inputs"]
              + settings["existing_evaluation_files"] + settings["ingestion_reports"]], root / args.config,
              root / settings["local_models_config"], Path(__file__)]
    reports = [json.loads((root / p).read_text(encoding="utf-8")) for p in settings["ingestion_reports"]]
    if any(report["failed_pages"] for report in reports):
        raise ValueError("有未处理的采集失败，请先核对报告，不能把部分采集冒充完整批次。")
    local = json.loads((root / settings["local_models_config"]).read_text(encoding="utf-8"))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(root / local["embedding_model_path"]),
        local_files_only=True, trust_remote_code=False)
    base = read_jsonl(root / settings["base_corpus"])
    combined = base + [record for name in settings["corpus_inputs"] for record in read_jsonl(root / name)]
    kept, quarantine, duplicates, body_ids, id_hashes, lengths = [], [], [], {}, {}, []
    for position, record in enumerate(combined):
        contents = record["contents"]
        text_hash = hashlib.sha256(contents.encode()).hexdigest()
        if text_hash != record["content_sha256"]:
            raise ValueError(f"正文指纹错误：{record['id']}")
        if record["id"] in id_hashes:
            if id_hashes[record["id"]] != text_hash:
                raise ValueError("同一 ID 对应不同正文。")
            continue
        id_hashes[record["id"]] = text_hash
        is_base = position < len(base)
        if not is_base and any(fragment in record["url"] for fragment in settings["excluded_url_fragments"]):
            quarantine.append({"id": record["id"], "source_id": record["source_id"], "reason": "outside_initial_pytorch_cuda_scope", "record": record})
            continue
        body = contents.partition("\n")[2] or contents
        body_hash = hashlib.sha256(re.sub(r"\s+", " ", body).strip().encode()).hexdigest()
        if not is_base and body_hash in body_ids:
            duplicates.append({"removed_id": record["id"], "kept_id": body_ids[body_hash], "url": record["url"]})
            continue
        count = len(tokenizer(contents, truncation=False, add_special_tokens=True)["input_ids"])
        if count > settings["max_tokens"]:
            if is_base:
                raise ValueError("旧语料超限，不能静默丢弃已有证据。")
            quarantine.append({"id": record["id"], "source_id": record["source_id"], "reason": "token_limit_exceeded", "tokens": count, "record": record})
            continue
        body_ids.setdefault(body_hash, record["id"])
        kept.append(record)
        lengths.append(count)
    by_id = {record["id"]: record for record in kept}
    if len(by_id) != len(kept) or any(by_id.get(record["id"]) != record for record in base):
        raise ValueError("ID 重复或旧片段被修改。")
    sources = [record for name in settings["source_inputs"] for record in read_jsonl(root / name)]
    source_ids = {record["source_id"] for record in sources}
    if len(source_ids) != len(sources) or any(record["source_id"] not in source_ids for record in kept):
        raise ValueError("来源重复或片段来源缺失。")

    previous = {row["source_group_id"] for name in settings["existing_evaluation_files"] for row in read_jsonl(root / name)}
    discovered = {}
    for path in sorted((root / settings["issue_cache_dir"]).glob("*.json")):
        response = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(response, dict):
            continue
        inputs.append(path)
        for issue in response.get("items", []):
            group = f"pytorch/pytorch#{issue['number']}"
            if group not in discovered:
                discovered[group] = {"issue": issue, "path": path, "topics": []}
            discovered[group]["topics"].append(path.stem)
    candidates, issue_sources, omitted = [], [], []
    for group, entry in discovered.items():
        issue, path = entry["issue"], entry["path"]
        if group in previous:
            omitted.append({"source_group_id": group, "reason": "already_in_development_or_reserved_test"})
            continue
        title = re.sub(r"\s+", " ", issue["title"]).strip().casefold()
        if not (issue.get("body") or "").strip() or "pull_request" in issue:
            omitted.append({"source_group_id": group, "reason": "empty_body_or_not_issue"})
            continue
        if issue["title"].startswith(("DISABLED ", "[RFC]")):
            omitted.append({"source_group_id": group, "reason": "disabled_test_or_rfc_pending_separate_triage"})
            continue
        snapshot = path.relative_to(root).as_posix()
        candidates.append({"id": f"pytorch-issue-{issue['number']}-candidate", "source_group_id": group,
            "query_source_url": issue["html_url"], "original_title": issue["title"],
            "body_preview": re.sub(r"\s+", " ", issue["body"])[:500], "topics": sorted(set(entry["topics"])),
            "title_group": hashlib.sha256(title.encode()).hexdigest()[:16],
            "snapshot_file": snapshot, "annotation_status": "raw_candidate_needs_review",
            "gold_chunk_ids": None, "sufficient_evidence_sets": None, "answerability": "not_reviewed",
            "split": "unassigned_do_not_mix_with_evaluation"})
        issue_sources.append({"source_group_id": group, "url": issue["html_url"], "title": issue["title"],
            "created_at": issue["created_at"], "updated_at": issue["updated_at"], "snapshot_file": snapshot,
            "snapshot_sha256": digest(path), "body_sha256": hashlib.sha256(issue["body"].encode()).hexdigest(),
            "source_type": "public_issue_raw_candidate", "license_status": "local_research_public_export_not_reviewed"})
    issue_source_groups = {row["source_group_id"] for row in issue_sources}
    if issue_source_groups & previous or len(issue_source_groups) != len(candidates):
        raise ValueError("候选与已用问题重叠或来源重复。")
    rows_by_output = {"output_corpus": kept, "output_sources": sources, "output_quarantine": quarantine,
        "output_candidates": candidates, "output_issue_sources": issue_sources}
    for key, rows in rows_by_output.items():
        outputs[key].parent.mkdir(parents=True, exist_ok=True)
        outputs[key].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "machine_checked_collection_not_labelled_evaluation_or_deployed_index",
        "official_pages_requested": sum(report["requested_pages"] for report in reports),
        "official_pages_successful": sum(report["successful_pages"] for report in reports),
        "sources_total": len(sources), "sources_with_kept_chunks": len({row["source_id"] for row in kept}),
        "base_chunks_preserved": len(base), "raw_new_chunks": len(combined) - len(base),
        "eligible_corpus_chunks": len(kept), "added_chunks": len(kept) - len(base),
        "exact_body_duplicates_removed": len(duplicates), "duplicates": duplicates,
        "quarantine": dict(Counter(row["reason"] for row in quarantine)),
        "tokens": {"max": max(lengths), "limit": settings["max_tokens"], "silent_truncation": False},
        "issue_threads_discovered": len(discovered), "raw_candidates_for_review": len(candidates),
        "candidate_omissions": omitted, "candidate_topic_counts": dict(Counter(topic for row in candidates for topic in row["topics"])),
        "reviewed_evaluation_questions_added": 0, "reviewed_evaluation_questions_unchanged": sum(len(read_jsonl(root / p)) for p in settings["existing_evaluation_files"]),
        "existing_evaluation_sha256": {p: digest(root / p) for p in settings["existing_evaluation_files"]},
        "inputs_sha256": {p.relative_to(root).as_posix(): digest(p) for p in inputs},
        "output_sha256": {p.relative_to(root).as_posix(): digest(p) for key, p in outputs.items() if key != "output_report"},
        "next_gate": "Review candidates and recheck evidence labels against the new corpus before indexing/evaluation. Null labels mean unreviewed, not insufficient evidence. Do not tune on reserved test questions.",
        "index_rebuilt": False, "generation_api_calls": 0, "semantic_deduplication": "not_claimed"}
    outputs["output_report"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"duplicates", "candidate_omissions", "inputs_sha256", "output_sha256", "existing_evaluation_sha256"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
