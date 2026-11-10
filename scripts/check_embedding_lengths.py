"""使用本地模型的真实 tokenizer 检查文本长度，不加载模型权重或执行截断。"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus/pytorch_docs_v1.jsonl")
    parser.add_argument("--model-path", default="D:/embedding_models/bge-m3")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--report", default="reports/pytorch_docs_token_lengths_v1.json")
    args = parser.parse_args()
    output = root / args.report
    if output.exists():
        parser.error("长度报告已存在，请阅读已有报告或指定新的 --report")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    corpus_path = root / args.corpus
    records = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        # 包含标题和 special tokens；与只数正文 words 的分块限制不同。
        length = len(tokenizer(record["contents"], add_special_tokens=True, truncation=False)["input_ids"])
        rows.append({"id": record["id"], "tokens": length, "over_limit": length > args.max_tokens})
    lengths = sorted(row["tokens"] for row in rows)
    report = {
        "corpus": args.corpus, "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "model_path": args.model_path, "includes_special_tokens": True, "includes_heading": True,
        "truncation": False, "count": len(rows), "configured_limit": args.max_tokens,
        "min_tokens": min(lengths), "max_tokens": max(lengths),
        "mean_tokens": round(sum(lengths) / len(lengths), 1),
        "over_limit_count": sum(row["over_limit"] for row in rows), "lengths": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "lengths"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
