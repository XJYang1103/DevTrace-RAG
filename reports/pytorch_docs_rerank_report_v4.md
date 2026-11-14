# PyTorch 文档重排开发集回归

日期：2026-11-12。助手审核标签；不是独立测试集。

语料 2451 条；计分 78 题；22 题需追问或缺少知识证据，保留结果、不计检索指标。
复用原基线每题的 RRF 完整候选并集；两路各 Top-5，重排前后最终均取 3 条。没有重建索引或调用回答 API。

| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回 | 完整证据命中@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.330 | 0.488 | 0.442 | 0.533 | 0.474 |
| Dense | 0.439 | 0.651 | 0.600 | 0.713 | 0.628 |
| RRF | 0.446 | 0.641 | 0.605 | 0.807 | 0.615 |
| RRF+Reranker | 0.490 | 0.697 | 0.654 | 0.807 | 0.667 |

RRF与RRF＋Reranker的候选召回率必须保持不变；重排只改变顺序，不补充缺失候选。完整证据命中按 sufficient_evidence_sets 判断，组内 AND、组间 OR。

## RRF 重排前，与 RRF＋Reranker 重排后的指标变化。

| 指标 | 改善题数 | 下降题数 | 不变题数 |
| --- | ---: | ---: | ---: |
| recall_3 | 12 | 5 | 61 |
| mrr_3 | 15 | 8 | 55 |
| evidence_set_hit_3 | 9 | 5 | 64 |

## 重排后仍需处理的问题

- 候选缺少完整证据组：18 题。逐题记录见 `results/pytorch_docs_rerank_dev_v4/failures.jsonl`。
- 候选证据已齐，但最终前三未保留完整证据组：8 题。逐题记录见 `results/pytorch_docs_rerank_dev_v4/failures.jsonl`。
- 完整证据已在前三，但首位非标准证据：10 题。逐题记录见 `results/pytorch_docs_rerank_dev_v4/failures.jsonl`。

## 输入、输出与调用路线

- 输入：`results/pytorch_docs_retrieval_dev_v4/topk.jsonl`、`excluded.jsonl`、`indexes/pytorch_docs_v4/corpus.jsonl` 及本地 Reranker。
- 输出：`results/pytorch_docs_rerank_dev_v4/summary.json`（汇总）、`topk.jsonl`（逐题排名）、`failures.jsonl`（失败阶段）、`excluded.jsonl`、`manifest.json`。
- 调用：run_retrieval_comparison.py → evaluate_saved_reranker() → rerank_documents() → measure() → 保存结果。模型只加载一次。

## 结论边界

- 仅说明当前小规模开发集上的变化；不能据此宣称泛化提升或生成答案更正确。
- 标签中的可替代证据并未穷尽；失败分类依据现有标签，不是模型错误原因的最终证明。
- 不足证据题即使获得高分，也不表示可回答；本轮不做相似度阈值拒答。
- 候选缺失应改进召回；候选有完整证据但 Top-3 不完整，应检查排序或上下文预算。

## 需要掌握与阅读入口

- 学会判断重排收益与退步：看 `results/pytorch_docs_rerank_dev_v4/summary.json` 的 methods、paired_changes。
- 区分召回缺失和排序丢失：看 `results/pytorch_docs_rerank_dev_v4/failures.jsonl` 的 stage、sufficient_evidence_sets、前后 Top-3。
- 理解充分证据组：看 `data/eval/pytorch_docs_eval_dev_v4.jsonl` 的 gold_chunk_ids、sufficient_evidence_sets、expected_answer_points；组内共同需要，组间可替代。
- 需要改参数时看本次配置；需要理解实现时只看 `scripts/run_retrieval_comparison.py` 的 measure()、evaluate_saved_reranker() 与 `src/devtrace/retrieval/reranker.py` 的 rerank_documents()。无需逐行阅读辅助代码。

