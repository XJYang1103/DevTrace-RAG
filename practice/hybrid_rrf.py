"""复用 BM25 开发结果和磁盘 Dense 索引，练习两路 Top-3 的 RRF 融合。"""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


#  python -X utf8 practice/hybrid_rrf.py --device cuda --inspect-question cuda-memory-q005 


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]

#  RRF重点
def reciprocal_rank_fusion(rankings, rank_constant=60):  # 60是平滑因子
    """输入 list[list[str]]；用BM25和Dence返回的按融合分数降序排列的下标

    rankings = [
    ["005", "001", "002"],  # BM25
    ["001", "004", "002"],  # Dense
    ]
    输出：
    fused_ids = ["001", "002", "005", "004"]
    类型：list[str]，按融合分数降序排列

    fused_scores = {"005": 0.016393..., "001": 0.032522..., ...}
    类型：dict[str, float]，保存每个片段的融合分数
    
    """
    fused_scores = {}
    for ranking in rankings:
        # 取出一种方法的排名和id
        for rank, chunk_id in enumerate(ranking, start=1):
            # 累加得分，get不到就默认取0.0
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1 / (rank_constant + rank)
    # 融合分数完全相同时按 ID 排序，明确固定并列处理方式。
    # lambda chunk_id：接收一个chunk_id（"key="规定对每个元素调用 key 指定的函数）
    # : (-fused_scores[chunk_id], chunk_id)：返回一个元组,元组的比较是先比较前一个，前一个相同就比较后一个
    fused_ids = sorted(fused_scores, key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id))
    return fused_ids, fused_scores

#注意： fused_ids 包含两路候选的并集，不一定只有三条。他是把两种方法的全部结果全部融合。
# 用recall 来取前 k个得分，算召回率
def recall(gold_ids, ranked_ids, k):
    return len(gold_ids & set(ranked_ids[:k])) / len(gold_ids)
""" 举例输入:
gold_ids = {"001", "005"}          # set：两条标准证据
ranked_ids = ["001", "002", "003", "005"]  # list：按排名排列
"""



root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="cpu")
parser.add_argument("--inspect-question", help="展开一道题的三路排名及融合贡献")
args = parser.parse_args()



# 检查
index_dir = root / "indexes/cuda_memory_bge_m3_flat"
baseline_dir = root / "results/bm25_dev_v0"
config = json.loads((index_dir / "config.json").read_text(encoding="utf-8"))
manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
corpus_hash = hashlib.sha256((index_dir / "corpus.jsonl").read_bytes()).hexdigest()
expected_hash = manifest["inputs_sha256"][manifest["config"]["corpus"]]
if corpus_hash != config["corpus_sha256"] or corpus_hash != expected_hash:
    raise ValueError("Dense 索引的语料副本与 BM25 基线不一致。")

corpus = read_jsonl(index_dir / "corpus.jsonl")
cases = read_jsonl(baseline_dir / "topk.jsonl")

corpus_ids = {record["id"] for record in corpus}
for case in cases:
    gold_ids = set(case["question"]["gold_chunk_ids"])
    bm25_ids = [record["id"] for record in case["top_k"]]
    if not gold_ids or not gold_ids <= corpus_ids or not set(bm25_ids) <= corpus_ids:
        raise ValueError("标准证据或 BM25 返回的 ID 与当前语料不匹配。")

index = faiss.deserialize_index(np.frombuffer(
    (index_dir / "index.faiss").read_bytes(), dtype=np.uint8,
))
if index.ntotal != len(corpus) or index.d != config["dimension"]:
    raise ValueError("索引数量或维度与保存的信息不匹配。")
model = SentenceTransformer(config["model_path"], device=args.device,
                            trust_remote_code=False, local_files_only=True)




model.max_seq_length = config["max_seq_length"]
queries = model.encode(
    [case["question"]["query"] for case in cases],
    batch_size=8, normalize_embeddings=config["normalize_embeddings"],
    convert_to_numpy=True, show_progress_bar=False,
)
# 不重新编码文档：查询已保存的 FAISS 索引。
dense_scores, dense_indices = index.search(np.ascontiguousarray(queries, dtype=np.float32), 3)
rows = []
for case, positions in zip(cases, dense_indices):
    question = case["question"]
    # 从 BM25、Dense 结果中提取片段 ID
    bm25_ids = [record["id"] for record in case["top_k"]]
    dense_ids = [corpus[int(position)]["id"] for position in positions]
    # RRF输入
    fused_ids, fused_scores = reciprocal_rank_fusion([bm25_ids, dense_ids])

    rankings = {"BM25": bm25_ids, "Dense": dense_ids, "RRF": fused_ids[:3]}
    rows.append({"group": case["group"], "gold": set(question["gold_chunk_ids"]),
                    "rankings": rankings})
    first_ids = " | ".join(
        f"{name}={ids[0].removeprefix('pt214-cuda-memory-')}" for name, ids in rankings.items()
    )
    print(f"{question['id']}: {first_ids}")
    if args.inspect_question == question["id"]:
        print(f"  Query: {question['query']}")
        for name, ids in rankings.items():
            print(f"  {name}: " + " -> ".join(x.removeprefix("pt214-cuda-memory-") for x in ids))
        for chunk_id in fused_ids:
            contributions = [1 / (60 + ranking.index(chunk_id) + 1) if chunk_id in ranking else 0.0
                            for ranking in [bm25_ids, dense_ids]]
            short_id = chunk_id.removeprefix("pt214-cuda-memory-")
            print(f"  {short_id}: {contributions[0]:.6f} + {contributions[1]:.6f}"
                    f" = {fused_scores[chunk_id]:.6f}")



for group in manifest["config"]["evaluation_sets"]:
    selected = [row for row in rows if row["group"] == group]
    if not selected:
        continue
    print(f"\n{group} ({len(selected)} queries): Recall@1 / Recall@3")

    for name in ["BM25", "Dense", "RRF"]:
        means = [sum(recall(row["gold"], row["rankings"][name], k) for row in selected)
                / len(selected) for k in [1, 3]]
        print(f"  {name:<5} {means[0]:.3f} / {means[1]:.3f}")
print("\n开发集观察；两路候选深度均为 3，RRF 常数为 60，最终取 3 条。未修改标注或生成新索引。")
