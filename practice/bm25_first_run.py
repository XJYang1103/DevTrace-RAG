"""用 FlashRAG 采用的 bm25s 后端，体验一次最小 BM25 检索。"""

import json
from pathlib import Path

import bm25s
import Stemmer


project_root = Path(__file__).resolve().parents[1]
corpus_path = project_root / "data" / "corpus" / "cuda_memory_pytorch_2_14.jsonl"

# JSONL 每一行是一条chunk语料。records 保留 id，
with corpus_path.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file] # 把json形式的line变成dic

texts = [record["contents"] for record in records] # texts 只取参加检索的正文。
print("语料库大小：",len(texts))
print(type(texts))  # texts=["content1","content2","content3"]

"""
Stemmer创建一个  英文词干处理器  :
让 memory / memories 都会被分词器处理为 memori。让这类的词形更容易匹配。
只是词形归一化，让词语长得比较像，不负责理解近义词或句意。

分词器:把content正文拆分成一个一个的token
stopwords="en" :英文停用词表	过滤 the、is 等常见词
"Memories run "  → ["memori", "run"]

corpus_tokens 是一个 Tokenized 对象,包含两部分：
- ids:外层有 5 个列表,对应你的 5 条语料；每个内层列表是该条语料用数字编号表示的形式
- vocab:词与编号的对照表。编号只是标识,不是 BM25 分数。

经过bm25分词器之后的content,比原来会变短,主要是他去掉了一些stopwords
"""
stemmer = Stemmer.Stemmer("english")
corpus_tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer)

print(corpus_tokens)
print("语料：",len(corpus_tokens.ids))    # 5 条语料
print("词汇表：",len(corpus_tokens.vocab))  # 111 个词

# 创建索引index：BM25 
retriever = bm25s.BM25()
retriever.index(corpus_tokens)  # 根据语料中的词及其出现情况 建立检索数据结构。

# 查询也要经过对应的词形处理；结果和分数按排名排列。
query = "Why does empty_cache not free memory held by live tensors?"
query_tokens = bm25s.tokenize(query, stemmer=stemmer)

# corpus=records这里不用text，是想返回不止context，想返回完整的语料
results, scores = retriever.retrieve(query_tokens, corpus=records, k=3)

# rank就是id（从1开始）
for rank, (record, score) in enumerate(zip(results[0], scores[0]), start=1):
    print(f"{rank}. id={record['id']}  score={score:.3f}")
    print(f"   {record['contents'][:120]}...")

"""
从语料库中取出json，转化成list[dic]

对语料库bm25s.tokenize

用分词后的结果，建立bm25索引检索结构

对查询分词

用检索结构对问题检索

"""