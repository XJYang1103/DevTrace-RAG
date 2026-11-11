"""用本地 BGE-M3 做 Dense 检索，与已保存的 BM25 开发结果逐题比较。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# 命令行输入指定模型，参数，设备
project_root = Path(__file__).resolve().parents[1]
baseline_dir = project_root / "results/bm25_dev_v0"
model_id = "BAAI/bge-m3"
parser = argparse.ArgumentParser(description="从本地目录加载 BGE-M3，不自动下载模型。")

parser.add_argument("--model-path", required=True, help="已下载的 BGE-M3 模型目录")
parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
parser.add_argument("--inspect-question", help="指定问题，显示其 BM25 Top-3 和 Dense 排名")
parser.add_argument("--check-faiss", action="store_true", help="是否用 FAISS Flat 检索并与矩阵结果比较") # 命令行里出现 --check-faiss，就认为该变量值为 True

args = parser.parse_args() # 让args以后可以这样取值：args.model_path ，args.device ...


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


# 检查：现在使用的 Corpus 文件，是否与之前运行 BM25 时完全相同
manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8")) #text把文件读成json字符串，在用loads变成字典
corpus_relative_path = manifest["config"]["corpus"]
corpus_path = project_root / corpus_relative_path  #取出corpus

current_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
if current_hash != manifest["inputs_sha256"][corpus_relative_path]:
    raise ValueError("当前 Corpus 已与 BM25 基线不同，需先固定相同数据再比较。")


#语料库
corpus = read_jsonl(corpus_path)
# bm25的8道题：基线记录保留了当时的问题和标注；直接复用
cases = read_jsonl(baseline_dir / "topk.jsonl")

try:
    from sentence_transformers import SentenceTransformer
except ImportError as error:
    raise SystemExit("当前环境缺少 Sentence Transformers；请完成 Dense 环境配置后运行。") from error


# 1.加载Embedding 模型：BGE-M3
model = SentenceTransformer(
    args.model_path,   #已下载的 BGE-M3 模型目录
    device=args.device,
    trust_remote_code=False, 
    local_files_only=True,
)
# 模型支持更长输入；当前短片段先使用512 个 tokens。超过长度的内容会被截断。
model.max_seq_length = 512

# 2.建立向量vectors
document_vectors = model.encode(
    [record["contents"] for record in corpus], #5条
    batch_size=8,      # 每批最多处理 8 条文本
    normalize_embeddings=True, #归一化
    convert_to_numpy=True,  # 是否返回numoy数组
    show_progress_bar=True, #进度条
)
query_vectors = model.encode(
    [case["question"]["query"] for case in cases], #8条
    batch_size=8, 
    normalize_embeddings=True,
    convert_to_numpy=True, show_progress_bar=True,
)



#3.计算余弦相似度排序（换成下面的faiss精确检索了）
"""
假设有 2 个问题、5 条语料：
similarities = np.array([
    [0.2, 0.9, 0.4, 0.8, 0.1],  # 第1个问题
    [0.7, 0.1, 0.6, 0.2, 0.9],  # 第2个问题
])

1. -similarities：把得分取反，让绝对值大的得分排在前面
2. axis=1：沿列方向，对每一行分别排序；每行代表一道题。
3. [:, :3]：二维数组切片，保留所有行，每行取得分前三个列位置 下标！！
    第一个":"代表行维度切片，arr[start:stop:step]，默认[0，end，1]
    第二个":"列切片，":3"表示取索引 `0, 1, 2`（不含 `3`），step默认1
"""
similarities = query_vectors @ document_vectors.T
top_indices = np.argsort(-similarities, axis=1)[:, :3] 

print("Model:", model_id)
print("Document / query / score shapes:", document_vectors.shape, query_vectors.shape, similarities.shape,"\n")
print("每个问题的top3文档的下标top_indices:\n",top_indices,"\n") # 8*3 8个问题，只保留前三个原始Dence得分最高的三个的，索引！！！




# 3. FAISS 精确检索  排序
if args.check_faiss:
    import faiss

    #1.把数组整理成适合 FAISS 使用的格式：ascontiguousarray：让数组中的数据在内存里连续存放
    documents = np.ascontiguousarray(document_vectors, dtype=np.float32)
    queries = np.ascontiguousarray(query_vectors, dtype=np.float32)

    #2.创建索引，把corpus加入文档向量
    index = faiss.IndexFlatIP(documents.shape[1]) 
    # Flat：检索时逐个比较全部文档向量documents(vectors)
    # IP：用内积计算相似度；你的向量在建立向量vectors时已归一化，因此等于余弦相似度，documents.shape[1]是向量维度
    index.add(documents)  # 按 Corpus 顺序加入 5 条向量，位置编号为 0~4。

    #3. 每个问题检索前三名的文档
    faiss_scores, faiss_indices = index.search(queries, 3)  # 形状都是(8,3)：相似度，对应文档下标
    # faiss_indices[0]  # [0, 3, 1]
    # faiss_scores[0]   # [0.85, 0.72, 0.60]

    #重新定义下标，以后直接scores, top_indices = index.search(queries, 3)就行，不用再算一遍top3了
    # 赋值前：top_indices 是 NumPy 算出的排名。
    # 赋值后：top_indices 指向 FAISS 返回的排名，两者是一样的数
    top_indices = faiss_indices  # 后续使用 FAISS 的排名


rows = [] # 保存 召回率
# 每次遍历一个问题，取每个问题的Dense Top-3下标组，和具体得分
print("每个问题bm25和Dence的最高分：")
for case, indices, score_row in zip(cases, top_indices, similarities):
    # ["pt214-cuda-memory-001", "pt214-cuda-memory-004", "pt214-cuda-memory-002"]
    top_ids = [corpus[int(index)]["id"] for index in indices] # q005 的示例 indices=[0,3,1]
    # {"pt214-cuda-memory-005"}
    gold_ids = set(case["question"]["gold_chunk_ids"])
    rows.append({
        "group": case["group"],  #  # q005 属于 "toy" 组
        "recall_1": len(gold_ids & set(top_ids[:1])) / len(gold_ids), # 召回率
        "recall_3": len(gold_ids & set(top_ids)) / len(gold_ids),
    })

    # 每道题先对比 BM25 和 Dense 的第一名
    old_id = case["top_k"][0]["id"].removeprefix("pt214-cuda-memory-")
    new_id = top_ids[0].removeprefix("pt214-cuda-memory-")
    print(f"{case['question']['id']}: BM25 {old_id} -> Dense {new_id}")


    # 根据--inspect-question，判断是否展开某个指定问题
    if args.inspect_question == case["question"]["id"]:
        print("  Query:", case["question"]["query"])
        old_ranking = ", ".join(
            row["id"].removeprefix("pt214-cuda-memory-") for row in case["top_k"]
        )
        print("  BM25 Top-3:", old_ranking)
        print("  Dense full ranking (gold=*):")


        # score_row 是这道题对全部 5 条语料的分数，形状为 (5,)。
        for rank, index in enumerate(np.argsort(-score_row), start=1):
            chunk_id = corpus[int(index)]["id"]
            short_id = chunk_id.removeprefix("pt214-cuda-memory-")
            marker = " *" if chunk_id in gold_ids else ""
            print(f"    {rank}. {short_id}  {float(score_row[index]):.4f}{marker}")

print("\n 每个组的总召回率：\n")
# 按数据集分组，分别计算每组的平均 Recall@1 和 Recall@3
for group in manifest["config"]["evaluation_sets"]:
    selected = [row for row in rows if row["group"] == group]
    mean_1 = sum(row["recall_1"] for row in selected) / len(selected)
    mean_3 = sum(row["recall_3"] for row in selected) / len(selected)
    print(f"{group}: Dense Recall@1={mean_1:.3f}, Recall@3={mean_3:.3f}")
