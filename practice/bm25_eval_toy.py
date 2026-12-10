"""在 5 条构造问题上练习逐题检索与 Recall@K；草稿标注不作为正式基线。"""

import json
from pathlib import Path
import bm25s
import Stemmer

# 从 practice/ 回到项目根目录，再定位两份 JSONL 文件。
project_root = Path(__file__).resolve().parents[1]
corpus_path = project_root / "data" / "corpus" / "cuda_memory_pytorch_2_14.jsonl"
eval_path = project_root / "data" / "eval" / "cuda_memory_eval_toy.jsonl"


def read_jsonl(path):
    # 每行解析成一个 dict；跳过空行，最后返回由 dict 组成的 list。
    # if line.strip() ：这一行去掉首尾空白字符后，是否为空。
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


corpus = read_jsonl(corpus_path)
questions = read_jsonl(eval_path)
# 把全部语料 ID 放入set，便于检查标准答案是否指向真实片段。
corpus_ids = {record["id"] for record in corpus}


# 对corpus建索引
for question in questions:
    # <= 对集合表示“左边是右边的子集”：语料库必须包含每个标准片段 ID 
    if not set(question["gold_chunk_ids"]) <= corpus_ids:
        raise ValueError(f"{question['id']} 的标准片段不在 Corpus 中")

# 语料正文分词、去英文停用词并做词干处理，再建立 BM25 索引。
stemmer = Stemmer.Stemmer("english")
corpus_tokens = bm25s.tokenize(
    [record["contents"] for record in corpus], stopwords="en", stemmer=stemmer
)
retriever = bm25s.BM25()
retriever.index(corpus_tokens)  #建立索引index



# 问题
# 5 个问题用同一个词干处理器分词；每个问题取排名前 3 的语料。
"""
bm25s.tokenize() 可以接收：
- 一个字符串 str：例如一条查询。
- 一个字符串列表 list[str]：例如多条语料或多个查询。
"""
query_tokens = bm25s.tokenize(
    [question["query"] for question in questions], stemmer=stemmer
)
print("多个问题：",query_tokens,"\n")  # 分为一个ids列表，保存多个问题的id编号形式。一个vocab词汇表
print("问题数量：",len(query_tokens.ids),"\n") 


# 保存，加载BM25索引
"""
把 BM25 索引保存到磁盘，再加载使用:

之前的 index() 只把索引建在当前 Python 进程的内存中；程序结束后，下次要重新建。save() 保存它，load() 在下次运行时读取它
"""
index_dir = project_root / "indexes" / "cuda_memory_bm25_toy"
# 保存索引，和对应的完整语料
retriever.save(index_dir, corpus=corpus) 
# 从磁盘加载
loaded = bm25s.BM25.load(index_dir, load_corpus=True)  
# results, scores = retriever.retrieve(query_tokens, corpus=corpus, k=3)
results, scores = loaded.retrieve(query_tokens, k=3) 
#因为save一起把corpus也保存 ，所以loaded也把语料库也下载了，就不用再指定corpus=corpus
# 但是corpus保存之后就不能动了，否则save的索引也失效

# results, scores都是列表，需要用的时候需要先提取处一行
# results 保存的是每道题检索到的 Top-3 语料记录，按分数从高到低排列
# scores  保存的是每个题检索到的前三条语料的分数
# 每个问题都返回3个回答
print("\nresults的长度:\n",len(results))  
print("\nresults:",results)   #（5,3）
print("\nscores:\n",scores)   #（5,3）


# 对每道题分别计算 Recall@1、Recall@3，再累计以便求平均值。
recall_1_total = 0.0
recall_3_total = 0.0

# 每个问题对应的 top-3的result，以及 top-3的分数
#  取出第一行问题
for question, top_records, top_scores in zip(questions, results, scores):

    gold_ids = set(question["gold_chunk_ids"])
    top_ids = [record["id"] for record in top_records] #一行的三个回答id
    # 召回率 = Top-K 中命中的标准片段数 / 该题的标准片段总数。
    recall_1 = len(gold_ids & set(top_ids[:1])) / len(gold_ids) # set的交集
    recall_3 = len(gold_ids & set(top_ids[:3])) / len(gold_ids)
    recall_1_total += recall_1
    recall_3_total += recall_3
    # 把每条结果与对应分数配对，整理成便于阅读的输出文字。
    ranked = ", ".join(   # join拼接str
        f"{record['id']}={float(score):.3f}"
        for record, score in zip(top_records, top_scores)
    )
    print(f"\n{question['id']}号问题")
    print(f"问题：{question['id']}  gold={sorted(gold_ids)}  Top-3的表现[{ranked}]")
    print(f"  Recall@1={recall_1:.0f}  Recall@3={recall_3:.0f}")

# 总平均 = 各题召回率之和 / 问题数；这里只是草稿评价集的练习结果。
count = len(questions)
print(f"Draft eval: {count} queries, mean Recall@1={recall_1_total / count:.3f}, Recall@3={recall_3_total / count:.3f}")












