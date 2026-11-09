"""保存小规模开发基线：配置、输入指纹、逐题 Top-K、指标与排除题。"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import bm25s
import Stemmer


project_root = Path(__file__).resolve().parents[1]
config_path = project_root / "configs/bm25_dev_v0.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
output_dir = project_root / "results" / config["run_id"]
if output_dir.exists():
    raise FileExistsError("该基线结果目录已存在；新实验请使用新的 run_id，避免覆盖。")


def read_jsonl(relative_path):
    with (project_root / relative_path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


corpus = read_jsonl(config["corpus"])
corpus_ids = {record["id"] for record in corpus}
if len(corpus_ids) != len(corpus):
    raise ValueError("Corpus 中存在重复 ID")

questions = []
excluded = []
for group, path in config["evaluation_sets"].items():
    for question in read_jsonl(path):
        gold = set(question["gold_chunk_ids"])
        if not gold:
            excluded.append({"group": group, "question": question, "reason": "empty_gold"})
            continue
        if not gold <= corpus_ids:
            raise ValueError(f"{question['id']} 的证据不在 Corpus 中")
        questions.append({"group": group, "question": question})

stemmer = Stemmer.Stemmer(config["tokenization"]["stemmer"])
retriever = bm25s.BM25(**config["bm25"])
retriever.index(bm25s.tokenize(
    [record["contents"] for record in corpus],
    stopwords=config["tokenization"]["corpus_stopwords"],
    stemmer=stemmer, show_progress=False,
), show_progress=False)
query_tokens = bm25s.tokenize(
    [record["question"]["query"] for record in questions],
    stopwords=config["tokenization"]["query_stopwords"],
    stemmer=stemmer, show_progress=False,
)
results, scores = retriever.retrieve(
    query_tokens, corpus=corpus, k=config["k"], show_progress=False,
)

rows = []
for entry, documents, values in zip(questions, results, scores):
    gold = set(entry["question"]["gold_chunk_ids"])
    ids = [document["id"] for document in documents]
    rows.append({
        **entry,
        "top_k": [
            {"rank": rank, "id": document["id"], "score": float(score)}
            for rank, (document, score) in enumerate(zip(documents, values), start=1)
        ],
        "recall_1": len(gold & set(ids[:1])) / len(gold),
        "recall_3": len(gold & set(ids[:3])) / len(gold),
    })

summary = {}
for group in config["evaluation_sets"]:
    group_rows = [row for row in rows if row["group"] == group]
    summary[group] = {
        "scored_count": len(group_rows),
        "excluded_count": sum(row["group"] == group for row in excluded),
        "recall_1": sum(row["recall_1"] for row in group_rows) / len(group_rows) if group_rows else None,
        "recall_3": sum(row["recall_3"] for row in group_rows) / len(group_rows) if group_rows else None,
    }

# 文件指纹用于确认后续 Dense 比较使用了同一份数据；不代表标注已经通过人工审核。
input_paths = ["configs/bm25_dev_v0.json", config["corpus"], config["sources"]]
input_paths += list(config["evaluation_sets"].values())
manifest = {
    "config": config,
    "corpus_count": len(corpus),
    "python_version": platform.python_version(),
    "bm25s_version": version("bm25s"),
    "pystemmer_version": version("PyStemmer"),
    "inputs_sha256": {
        path: hashlib.sha256((project_root / path).read_bytes()).hexdigest()
        for path in input_paths
    },
    "status": "development_only_labels_keep_original_review_status",
}

output_dir.mkdir(parents=True)
write_jsonl(output_dir / "topk.jsonl", rows)
write_jsonl(output_dir / "excluded.jsonl", excluded)
for name, data in [("manifest.json", manifest), ("summary.json", summary)]:
    (output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps(summary, ensure_ascii=False, indent=2))
print("Saved:", output_dir)
