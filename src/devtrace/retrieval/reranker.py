"""对 混合检索候选 进行本地 CrossEncoder 重排，不改变现有索引。"""

from pathlib import Path
from time import perf_counter


def rerank_documents(query, documents, rrf_scores, model_path, device, topk, max_length=1024, model=None,
                     use_fp16=False, batch_size=4):
    """str + list[dict] + 分数 → 最终文档、对应 RRF 分数、重排记录。"""
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    if not documents or len(documents) != len(rrf_scores) or not 1 <= topk <= len(documents):
        raise ValueError("重排候选、RRF 分数或最终条数不匹配。")
    path = Path(model_path).resolve()
    if not path.is_dir():
        raise ValueError("请先下载 Reranker，并提供本地目录；入口不会自动下载模型。")
    started = perf_counter()
    loaded_here = model is None
    # 0.另一个模型，用来重新计算相关性
    if loaded_here:
        model = CrossEncoder(str(path), device=device,
                        max_length=max_length,
                        activation_fn=torch.nn.Identity(), trust_remote_code=False,
                        local_files_only=True,
                        model_kwargs={"torch_dtype": torch.float16 if use_fp16 and device == "cuda" else torch.float32})

    # 1.把输入的docs(已经检索到的文档)，每个都加上同一个问题query
    pairs = [(query, document["contents"]) for document in documents]

    lengths = [len(model.tokenizer(question, passage, truncation=False, add_special_tokens=True)["input_ids"])
                for question, passage in pairs]
    if max(lengths) > max_length:
        raise ValueError(f"问题与片段合并后最长 {max(lengths)} tokens，超过重排上限 {max_length}，拒绝静默截断。")

    # 2.每对文本得到一个分数
    # 用另一个模型重新计算分数，排序
    scores = np.asarray(model.predict(pairs, batch_size=batch_size, show_progress_bar=False,
    convert_to_numpy=True), 
    dtype=float)

    if scores.shape != (len(documents),) or not np.isfinite(scores).all():
        raise ValueError("Reranker 应为每条候选返回一个有效分数。")
    
    # 3.按分数降序得到下标
    order = np.argsort(-scores, kind="stable").tolist()

    selected = order[:topk]
    metadata = {
        "model_path": str(path), "device": device, "max_length": max_length,
        "max_pair_tokens": max(lengths), "candidate_count": len(documents),
        "score_type": "raw_relevance_logit_not_probability",
        "tie_policy": "preserve_rrf_order", "model_reused": not loaded_here,
        "seconds_for_call": perf_counter() - started,
        "seconds_including_model_load": perf_counter() - started if loaded_here else None,
        "candidates": [
            {"id": documents[index]["id"], "rrf_rank": index + 1,
            "rrf_score": float(rrf_scores[index]), "rerank_rank": rank,
            "rerank_score": float(scores[index])}
            for rank, index in enumerate(order, 1)
        ],
        "final_scores": [float(scores[index]) for index in selected],
    }
    return [documents[index] for index in selected], [float(rrf_scores[index]) for index in selected], metadata
