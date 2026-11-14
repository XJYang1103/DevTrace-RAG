# v4 三路检索开发对照

使用2,451条语料、100道开发题；78道计分，22道需追问或缺证据而不计检索指标。50道保留测试题未运行。

| 方法 | Recall@3 | MRR@3 | 完整证据命中@3 |
| --- | ---: | ---: | ---: |
| BM25 | 0.488 | 0.442 | 0.474 |
| Dense | 0.651 | 0.600 | 0.628 |
| RRF | 0.641 | 0.605 | 0.615 |

## 输入与输出

- 输入：`configs/pytorch_docs_retrieval_config_v4.json` → `configs/pytorch_docs_data_v4.json` → v4语料、来源和开发题。
- 调用：`scripts/run_retrieval_comparison.py` → FlashRAG两路检索 → RRF → measure()。
- 索引：`indexes/pytorch_docs_v4/`；结果：`results/pytorch_docs_retrieval_dev_v4/`。

## 需要掌握与阅读入口

- 区分相关证据和完整证据：看本轮 `summary.json` 的 recall_3、evidence_set_hit_3。
- 区分候选召回和最终排序：看本轮 `topk.jsonl` 的 candidates、top_k、metrics。
- 参数看本轮配置的 candidate_depth、final_topk、max_seq_length；指标实现只看 `scripts/run_retrieval_comparison.py` 的 measure()。
- 四路结果、重排收益和失败阶段统一看 `reports/pytorch_docs_rerank_report_v4.md`。无需逐行读运行脚本。

## 结论边界

- 助手审核标签，替代证据可能未穷尽；开发分数不是独立测试或回答正确性结论。
- 本轮FP16、小批量运行，文档最长961 tokens，Embedding上限1024，无超限输入。
- 数据与标签已变化，不能直接拿旧版本平均分宣称算法提升。网页服务仍使用v1索引。
