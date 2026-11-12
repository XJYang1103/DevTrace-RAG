"""合并可追溯语料，校验助手标注，按来源及主题隔离开发集与保留测试集。"""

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


def require_unique(rows, key):
    values = [row[key] for row in rows]
    if len(values) != len(set(values)):
        raise ValueError(f"重复字段：{key}")


def validate_labels(rows, corpus):
    require_unique(rows, "id")
    for row in rows:
        gold = set(row["gold_chunk_ids"])
        groups = row["sufficient_evidence_sets"]
        if any(not group for group in groups):
            raise ValueError(f"空证据组：{row['id']}")
        union = {chunk_id for group in groups for chunk_id in group}
        if union != gold or not gold <= corpus.keys():
            raise ValueError(f"证据 ID 或证据组不一致：{row['id']}")
        state = row.get("answerability", "")
        if (state == "needs_clarification" and gold) or (state.startswith("answerable_") and not gold):
            raise ValueError(f"可回答状态与证据不一致：{row['id']}")
        if not row["query"].strip() or not row["source_group_id"]:
            raise ValueError(f"问题或来源缺失：{row['id']}")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pytorch_docs_dataset_build_config_v2.json")
    args = parser.parse_args()
    config_path = root / args.config
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    outputs = {key: root / value for key, value in settings.items() if key.startswith("output_")}
    reused = {"output_corpus", "output_sources"} if settings.get("reuse_knowledge_files") else set()
    if any(path.exists() for key, path in outputs.items() if key not in reused):
        parser.error("目标产物已存在；不要覆盖冻结测试集，请使用新的批次配置。")
    now = datetime.now(timezone.utc).isoformat()
    corpus, hashes, aliases = [], {}, {}
    for name in settings["corpus_inputs"]:
        for record in read_jsonl(root / name):
            fingerprint = hashlib.sha256(record["contents"].encode()).hexdigest()
            if fingerprint in hashes:
                aliases[record["id"]] = hashes[fingerprint]
            else:
                hashes[fingerprint] = record["id"]
                corpus.append(record)
    require_unique(corpus, "id")
    by_id = {record["id"]: record for record in corpus}
    evidence_units = {}
    if settings.get("evidence_units"):
        definitions = json.loads((root / settings["evidence_units"]).read_text(encoding="utf-8"))
        for key, definition in definitions.items():
            if "id" in definition:
                record = by_id[definition["id"]]
            else:
                matches = [record for record in corpus if record["id"].startswith(definition["id_prefix"])
                           and definition["contains"].casefold() in record["contents"].casefold()]
                if not matches:
                    raise ValueError(f"审核证据定位失败：{key}")
                record = matches[0]
            evidence_units[key] = record["id"]
    def resolve_groups(record):
        if "evidence_keys" in record:
            return [[evidence_units[key] for key in group] for group in record["evidence_keys"]]
        return record["sufficient_evidence_sets"]
    sources = [row for name in settings["source_inputs"] for row in read_jsonl(root / name)]
    require_unique(sources, "source_id")
    source_ids = {row["source_id"] for row in sources}
    if any(row["source_id"] not in source_ids for row in corpus):
        raise ValueError("Corpus 来源缺失。")

    cached, cache_paths = {}, {}
    for path in sorted((root / settings["issue_cache_dir"]).glob("*.json")):
        response = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(response, dict):
            for issue in response.get("items", []):
                cached[issue["number"]] = issue
                cache_paths[issue["number"]] = path

    annotations = read_jsonl(root / settings["annotations"])
    development = read_jsonl(root / settings["previous_development"])
    old_ids = {row["id"] for row in development}
    for row in development:
        row["split"] = "development"
        row["label_origin"] = "previously_assistant_reviewed_development"
        row["evidence_revision"] = settings.get("evidence_revision", "pytorch_docs_v2")
        # 已知开发标注漏掉了可替代的充分证据组合；保留旧文件和旧分数。
        if row["id"] == "cuda-memory-dev-forum19615":
            alternative = ["pt214-doc-autograd-b3585eaf5ef11d95", "pt214-doc-autograd-a6ddd1ead8318887"]
            if not set(alternative) <= by_id.keys():
                raise ValueError("待修订开发标签的证据 ID 不存在，请核对原审核记录。")
            if alternative not in row["sufficient_evidence_sets"]:
                row["sufficient_evidence_sets"].append(alternative)
            row["gold_chunk_ids"] = sorted({i for group in row["sufficient_evidence_sets"] for i in group})
            row["label_revision_note"] = "补入已在开发审核中确认的 eval + no_grad 替代证据组；不回写旧实验。"

    test, question_sources = [], {}
    previous_test_ids = set()
    if settings.get("previous_test"):
        previous_manifest = json.loads((root / settings["previous_test_manifest"]).read_text(encoding="utf-8"))
        if previous_manifest["status"] != "reserved_not_evaluated" or previous_manifest["test_retrieval_runs"] != 0:
            raise ValueError("旧测试集已经使用，不能将其重新标为未见测试集。")
        if digest(root / settings["previous_test"]) != previous_manifest["test_sha256"]:
            raise ValueError("旧测试文件与冻结指纹不同。")
        test = read_jsonl(root / settings["previous_test"])
        previous_test_ids = {row["id"] for row in test}
    if settings.get("previous_question_sources"):
        question_sources = {row["source_group_id"]: row for row in read_jsonl(root / settings["previous_question_sources"])}
    previous_rows = {row["id"]: row for row in development + test}
    if settings.get("previous_label_reviews"):
        reviews = read_jsonl(root / settings["previous_label_reviews"])
        require_unique(reviews, "id")
        originally_empty = {key for key, row in previous_rows.items() if not row["gold_chunk_ids"]}
        if not originally_empty <= {review["id"] for review in reviews}:
            raise ValueError("更换知识库时需逐条复核原证据不足题。")
        for review in reviews:
            row = previous_rows[review["id"]]
            groups = resolve_groups(review)
            row["previous_label"] = {"gold_chunk_ids": row["gold_chunk_ids"],
                "sufficient_evidence_sets": row["sufficient_evidence_sets"], "answerability": row.get("answerability")}
            row["sufficient_evidence_sets"] = groups
            row["gold_chunk_ids"] = sorted({i for group in groups for i in group})
            row["answerability"] = review["answerability"]
            row["annotation_status"] = "assistant_reviewed_not_human_confirmed"
            row["label_revision_note"] = review["review_note"]
            row["review"] = {"reviewer": "Codex", "reviewed_at": now, "human_confirmation": False,
                "basis": review["review_note"], "exhaustive_relevance": False}
    for row in development + test:
        row["evidence_revision"] = settings.get("evidence_revision", row.get("evidence_revision", "pytorch_docs_v2"))
        row["evidence_provenance"] = [{"id": i, "source_id": by_id[i]["source_id"], "url": by_id[i]["url"],
            "content_sha256": by_id[i]["content_sha256"]} for i in row["gold_chunk_ids"]]
    previous_groups = {row["source_group_id"] for row in development + test}
    candidate_groups = None
    if settings.get("candidate_file"):
        candidate_groups = {row["source_group_id"] for row in read_jsonl(root / settings["candidate_file"])}
    held_out = set(settings["held_out_topic_families"])
    for annotation in annotations:
        number = annotation["issue"]
        issue = cached[number]
        if issue["created_at"][:10] > now[:10]:
            raise ValueError("Issue 创建日期晚于采集日期。")
        body = issue.get("body") or ""
        snapshot_path = cache_paths[number]
        group_id = f"pytorch/pytorch#{number}"
        if group_id in previous_groups or (candidate_groups is not None and group_id not in candidate_groups):
            raise ValueError(f"新增审核来源已被使用或不在候选池：{group_id}")
        question_sources[group_id] = {
            "source_group_id": group_id, "url": issue["html_url"], "title": issue["title"],
            "created_at": issue["created_at"], "updated_at": issue["updated_at"],
            "snapshot_file": snapshot_path.relative_to(root).as_posix(),
            "snapshot_sha256": digest(snapshot_path),
            "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "review_scope": "issue_title_and_body_only_no_comment_or_bug_reproduction_claim",
            "license_status": "public_issue_local_research_public_export_not_reviewed",
        }
        groups = [[aliases.get(i, i) for i in group] for group in resolve_groups(annotation)]
        gold = sorted({i for group in groups for i in group})
        suffix = annotation.get("suffix", "q01")
        split = "test" if annotation["topic_family"] in held_out else "development"
        version = re.search(r"PyTorch version:\s*([^\r\n]+)", body)
        evidence = [{"id": i, "source_id": by_id[i]["source_id"], "url": by_id[i]["url"],
                     "content_sha256": by_id[i]["content_sha256"]} for i in gold]
        row = {
            "id": f"pytorch-docs-issue-{number}-{suffix}", "query": annotation["query"],
            "language": annotation["language"], "topic_family": annotation["topic_family"],
            "source_group_id": group_id, "query_source_url": issue["html_url"],
            "query_origin": "assistant_bounded_paraphrase_of_public_issue_not_verbatim_user_query",
            "reported_pytorch_version": version.group(1).strip() if version else "unknown",
            "version_compatibility_status": "historical_issue_not_reproduced_answer_scope_is_documentation_2.14",
            "gold_chunk_ids": gold, "sufficient_evidence_sets": groups,
            "answerability": annotation.get("answerability", "answerable_for_stated_documentation_scope" if gold else "insufficient_evidence_in_current_corpus"),
            "expected_answer_points": annotation["expected_answer_points"], "scope_note": annotation["scope_note"],
            "annotation_status": "assistant_reviewed_not_human_confirmed", "split": split,
            "evidence_revision": settings.get("evidence_revision", "pytorch_docs_v2"), "evidence_provenance": evidence,
            "review": {"reviewer": "Codex", "reviewed_at": now, "human_confirmation": False,
                       "basis": "Issue title/problem statement and relevant reproduction excerpts checked against specified official evidence; no retrieval rankings used.",
                       "exhaustive_relevance": False},
        }
        (test if split == "test" else development).append(row)

    validate_labels(development + test, by_id)
    dev_groups = {row["source_group_id"] for row in development}
    test_groups = {row["source_group_id"] for row in test}
    dev_topics = {row["topic_family"] for row in development}
    test_topics = {row["topic_family"] for row in test}
    normalize = lambda text: re.sub(r"\s+", "", text.casefold())
    overlap = {normalize(row["query"]) for row in development} & {normalize(row["query"]) for row in test}
    if dev_groups & test_groups or dev_topics & test_topics or overlap:
        raise ValueError("开发与测试存在来源、主题标签或规范化问题重叠。")
    if not old_ids <= {row["id"] for row in development}:
        raise ValueError("旧开发问题不能迁入测试集。")
    if not previous_test_ids <= {row["id"] for row in test}:
        raise ValueError("旧测试问题必须保留原分组。")

    files = {"output_corpus": corpus, "output_sources": sources,
             "output_question_sources": list(question_sources.values()),
             "output_development": development, "output_test": test}
    for key, rows in files.items():
        if key in reused:
            if read_jsonl(outputs[key]) != rows:
                raise ValueError("复用知识库与输入不一致，不能覆盖已有语料。")
            continue
        outputs[key].parent.mkdir(parents=True, exist_ok=True)
        outputs[key].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    def relative(key):
        return outputs[key].relative_to(root).as_posix()
    def write_json(key, record):
        outputs[key].parent.mkdir(parents=True, exist_ok=True)
        outputs[key].write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = lambda rows: {"questions": len(rows), "answerable": sum(bool(row["gold_chunk_ids"]) for row in rows),
                           "insufficient": sum(not row["gold_chunk_ids"] for row in rows),
                           "answerability": dict(Counter(row.get("answerability", "unknown") for row in rows)),
                           "source_groups": len({row["source_group_id"] for row in rows}),
                           "languages": dict(Counter(row.get("language", "en") for row in rows))}
    report = {"corpus": len(corpus), "documentation_sources": len(sources),
              "new_questions": len(annotations), "new_issue_sources": len({row["issue"] for row in annotations}),
              "question_sources_total": len(question_sources), "previous_test_questions_preserved": len(previous_test_ids),
              "development": counts(development), "test": counts(test),
              "exact_corpus_duplicates_removed": len(aliases),
              "leakage_checks": {"source_overlap": [], "topic_label_overlap": [], "exact_normalized_query_overlap": [],
                                 "all_previous_development_questions_remain_development": True,
                                 "semantic_near_duplicates": "assistant_topic_review_not_a_formal_semantic_dedup_guarantee"},
              "held_out_topic_families": sorted(test_topics), "test_retrieval_runs": 0,
              "resolved_evidence_units": evidence_units,
              "limit": "Small assistant-authored and assistant-reviewed seed set; not independently human-reviewed, not a deployment-quality or generalization claim."}
    write_json("output_report", report)
    write_json("output_data_config", {
        "status": "assistant_reviewed_development_with_reserved_source_and_topic_test",
        "corpus_files": [relative("output_corpus")], "source_files": [relative("output_sources")],
        "evaluation_files": [relative("output_development")],
        "reserved_test_file": relative("output_test"),
        "expected_counts": {"corpus": len(corpus), "sources": len(sources), "questions": len(development)},
        "split_policy": "Previous development stays development; previous reserved test stays test with verified freeze hash. New test uses disjoint issue threads and topic-family labels. Never use test to tune retrieval, prompts, chunking or model choices.",
        "evidence_policy": "gold is union of bounded relevant units; sufficient_evidence_sets are OR between groups and AND within a group; empty gold is excluded from retrieval recall, retained for abstention evaluation."
    })
    input_paths = [Path(__file__), config_path, root / settings["annotations"], root / settings["previous_development"],
                   *[root / name for name in settings["corpus_inputs"] + settings["source_inputs"]],
                   *sorted(set(cache_paths[row["issue"]] for row in annotations))]
    input_paths += [root / settings[key] for key in ["previous_test", "previous_test_manifest", "previous_question_sources"] if settings.get(key)]
    input_paths += [root / settings[key] for key in ["evidence_units", "previous_label_reviews", "candidate_file"] if settings.get(key)]
    write_json("output_freeze_manifest", {
        "created_at": now, "status": "reserved_not_evaluated", "test_retrieval_runs": 0,
        "test_file": relative("output_test"), "test_sha256": digest(outputs["output_test"]),
        "development_file": relative("output_development"), "development_sha256": digest(outputs["output_development"]),
        "previous_test_manifest": settings.get("previous_test_manifest"), "previous_test_question_ids": sorted(previous_test_ids),
        "corpus_file": relative("output_corpus"), "corpus_sha256": digest(outputs["output_corpus"]),
        "source_groups": sorted(test_groups), "topic_families": sorted(test_topics),
        "evaluation_contract": {"candidate_depth_per_retriever": 5, "final_topk": 3,
            "methods": ["BM25", "Dense", "RRF", "RRF+Reranker"],
            "retrieval_metrics": ["Recall@3", "MRR@3", "complete_evidence_hit@3"],
            "insufficient_evidence_policy": "report separately; do not divide retrieval recall by zero",
            "consumption_policy": "Record every test run. After examining results, this snapshot becomes consumed; further tuning requires a new untouched test batch."},
        "inputs_sha256": {path.relative_to(root).as_posix(): digest(path) for path in input_paths},
        "limitations": ["Labels and bounded query paraphrases are assistant-generated and reviewed, not independently human-reviewed.",
                        "Public sources may appear in model pretraining; source splitting does not prove absence of pretraining contamination.",
                        "Evidence documents are shared retrieval knowledge, not held-out questions; this is not a document-disjoint evaluation."]
    })
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
