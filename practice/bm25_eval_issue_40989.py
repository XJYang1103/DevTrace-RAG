"""在 1道Issue派生题上练习逐题检索与 Recall@K；草稿标注不作为正式基线。"""

import json
from pathlib import Path

import bm25s
import Stemmer


# 从 practice/ 回到项目根目录，再定位两份 JSONL 文件。
project_root = Path(__file__).resolve().parents[1]
corpus_path = project_root / "data" / "corpus" / "cuda_memory_pytorch_2_14.jsonl"
eval_path = project_root / "data" / "eval" / "cuda_memory_issue_candidates.jsonl"


def read_jsonl_list(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_jsonl_dic(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()][0]  # 返回的是第一个也是lits里面唯一的一个dic

corpus = read_jsonl_list(corpus_path)
question_dic = read_jsonl_dic(eval_path)  
query=question_dic["query"]
gold_id=question_dic["gold_chunk_ids"]

corpus_ids = {record["id"] for record in corpus}

stemmer = Stemmer.Stemmer("english")
corpus_tokens = bm25s.tokenize(
    [record["contents"] for record in corpus], stopwords="en", stemmer=stemmer
)
retriever = bm25s.BM25()
retriever.index(corpus_tokens)  #建立索引index

query_tokens = bm25s.tokenize(query, stemmer=stemmer
)

results, scores = retriever.retrieve(query_tokens, corpus=corpus, k=3)

# results, scores都是列表，需要用的时候需要先提取处一行，所以带[0]，取出第一行（第一个问题的结果）

ranked = ", ".join(   # join拼接str
    f"{result['id']}={float(score):.3f}" 
    for result,score in zip(results[0],scores[0])
)

print(f"问题：{query} \ngold={gold_id} \nTop-3的表现[{ranked}]")












