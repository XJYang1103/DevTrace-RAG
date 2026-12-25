"""在相同候选池内融合原查询检索名次与重排名次，不混加模型原始分数。"""


def fuse_selection_ranks(candidates, original_query_ids, rank_constant=60):
    """list[dict] + list[str] → 新排序与参数记录；输入候选、原重排分数均保留。"""
    original_ranks = {chunk_id: rank for rank, chunk_id in enumerate(original_query_ids, 1)}
    ranked = []
    for candidate in candidates:
        entry = dict(candidate)
        original_rank = original_ranks.get(entry["id"])
        rerank_rank = entry["rerank_rank"]
        rerank_contribution = 0.5 / (rank_constant + rerank_rank)
        original_contribution = 0.5 / (rank_constant + original_rank) if original_rank else 0.0
        entry.update({"original_query_rank": original_rank,
                      "rerank_contribution": rerank_contribution,
                      "original_query_contribution": original_contribution,
                      "selection_score": rerank_contribution + original_contribution})
        ranked.append(entry)
    ranked.sort(key=lambda entry: (-entry["selection_score"], entry["rerank_rank"], entry["id"]))
    for rank, entry in enumerate(ranked, 1):
        entry["selection_rank"] = rank
    return ranked, {"strategy": "original_query_reranker_rrf", "rank_constant": rank_constant,
                    "original_query_weight": 0.5, "reranker_weight": 0.5,
                    "missing_original_rank_contribution": 0.0,
                    "tie_policy": "rerank_rank_then_id", "candidate_count": len(ranked)}
