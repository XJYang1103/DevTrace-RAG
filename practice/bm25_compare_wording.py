"""比较原始 Corpus 与补充术语后的内存副本；不保存索引或修改原始语料。"""

import json
from pathlib import Path

import bm25s
import Stemmer


project_root = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate(corpus, questions):
    """输入两份 list[dict]，返回每道题的 Top-3 ID 和 Recall。"""
    corpus_ids = {record["id"] for record in corpus}
    for question in questions:
        gold_ids = set(question["gold_chunk_ids"])
        if not gold_ids or not gold_ids <= corpus_ids:
            raise ValueError(f"{question['id']} 需要非空且存在于 Corpus 中的标准证据")
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(
        [record["contents"] for record in corpus],
        stopwords="en", stemmer=stemmer, show_progress=False,
    )
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    query_tokens = bm25s.tokenize(
        [question["query"] for question in questions],
        stemmer=stemmer, show_progress=False,
    )
    results, scores = retriever.retrieve(
        query_tokens, corpus=corpus, k=3, show_progress=False,
    )
    rows = []
    for question, top_records in zip(questions, results):
        top_ids = [record["id"] for record in top_records]
        gold_ids = set(question["gold_chunk_ids"])
        rows.append({
            "id": question["id"],
            "top_ids": top_ids,
            "recall_1": len(gold_ids & set(top_ids[:1])) / len(gold_ids),
            "recall_3": len(gold_ids & set(top_ids)) / len(gold_ids),
        })
    return rows


def print_comparison(title, questions, before, after):
    """每个数据集单独汇总；只有排名发生变化的题才展开详情。"""
    print(f"\n{'=' * 56}\n{title}（{len(questions)} 题）\n{'=' * 56}")
    print(f"{'指标':<12}原始语料    补充术语后")
    for name, key in [("Recall@1", "recall_1"), ("Recall@3", "recall_3")]:
        old_mean = sum(row[key] for row in before) / len(before)
        new_mean = sum(row[key] for row in after) / len(after)
        print(f"{name:<14}{old_mean:.3f}       {new_mean:.3f}")
    changed = 0
    for old, new in zip(before, after):
        if old["top_ids"] != new["top_ids"]:
            changed += 1
    print(f"Top-3 顺序发生变化：{changed}/{len(questions)} 题")
    # 省略相同的逐题排名，避免重复打印。
    for question, old, new in zip(questions, before, after):
        if old["top_ids"] == new["top_ids"]:
            continue
        gold = ", ".join(
            chunk_id.removeprefix("pt214-cuda-memory-")
            for chunk_id in question["gold_chunk_ids"]
        )
        print(f"\n变化题：{question['id']}")
        print(f"问题：{question['query']}")
        print(f"标准片段：{gold}（片段 ID 省略共同前缀）")
        for label, row in [("原始", old), ("补充", new)]:
            ranking = " → ".join(
                chunk_id.removeprefix("pt214-cuda-memory-")
                for chunk_id in row["top_ids"]
            )
            print(f"  {label} Top-3：{ranking}")
    missed = [row["id"] for row in after if row["recall_1"] == 0]
    if missed:
        print("\n补充后首位仍未命中标准证据：" + ", ".join(missed))



original = read_jsonl(project_root / "data/corpus/cuda_memory_pytorch_2_14.jsonl")
toy = read_jsonl(project_root / "data/eval/cuda_memory_eval_toy.jsonl")
issues = read_jsonl(project_root / "data/eval/cuda_memory_issue_candidates.jsonl")
probes = read_jsonl(project_root / "data/eval/cuda_memory_new_probes.jsonl")



"""
空列表表示当前没有足够证据；不能把分母为 0 的题加入 Recall 计算。

cuda_memory_new_probes.jsonl文件里面，第三条证据"gold_chunk_ids":[],所以没有标准证据，只把前两个问题保留
"""
scored_probes = [question for question in probes if question["gold_chunk_ids"]]
questions = toy + issues + scored_probes

# 复制语料库corpus；修改副本的 contents 字符串不会改到corpus
variant = [record.copy() for record in original]
for record in variant:
    if record["id"] == "pt214-cuda-memory-001":

        # 替换两次，把里面的memory_allocated拆开，在它前面补充自然语言术语。
        record["contents"] = record["contents"].replace(
            "Compare torch.cuda.memory_allocated()",
            "Compare allocated memory reported by torch.cuda.memory_allocated()",
        ).replace(
            "with torch.cuda.memory_reserved()",
            "with reserved memory reported by torch.cuda.memory_reserved()",
        )

# 问题、标注、算法和参数相同；两次只改变 001 的术语表述。
before = evaluate(original, questions)
after = evaluate(variant, questions)

# 按三个数据集分别打印，新增题的标签仍待用户复核。
split = len(toy)
probe_start = split + len(issues)

print_comparison("玩具评价集", toy, before[:split], after[:split])
print_comparison("Issue 候选评价集", issues, before[split:probe_start], after[split:probe_start])
print_comparison("新增来源问题（拟标注，待复核）", scored_probes, before[probe_start:], after[probe_start:])

for question in probes:
    if not question["gold_chunk_ids"]:
        print(f"\n未计入 Recall：{question['id']}，当前 Corpus 缺少充分证据。")
