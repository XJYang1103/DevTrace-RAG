"""检索排名指标；只使用既有证据标注，不将模型分数当作相关性标签。"""

from math import log2


def binary_ndcg(gold_ids, ranked_ids, k):
    """集合 + 有序ID列表 + 截止位置 → NDCG；无正例时返回None，不加入均值。"""
    gold = set(gold_ids)
    if not gold:
        return None
    # 理想排名来自全部已标注证据，不能只按本次召回的正例数归一化。
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    seen, dcg = set(), 0.0
    for rank, chunk_id in enumerate(ranked_ids[:k], 1):
        if chunk_id in gold and chunk_id not in seen:
            dcg += 1 / log2(rank + 1)
        seen.add(chunk_id)
    return dcg / ideal
