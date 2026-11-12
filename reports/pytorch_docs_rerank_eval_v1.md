# PyTorch 文档重排开发集回归

日期：2026-11-12。助手审核标签；不是独立测试集。

语料 235 条；计分 15 题；证据不足 3 题保留结果、不计分。
复用原基线每题的 RRF 完整候选并集；两路各 Top-5，重排前后最终均取 3 条。没有重建索引或调用回答 API。

| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回 | 完整证据命中@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RRF | 0.522 | 0.789 | 0.733 | 0.822 | 0.733 |
| RRF+Reranker | 0.589 | 0.778 | 0.756 | 0.822 | 0.733 |

候选召回率必须保持不变；重排只改变顺序，不补充缺失候选。完整证据命中按 sufficient_evidence_sets 判断，组内 AND、组间 OR。

## 逐题变化

| 指标 | 改善题数 | 下降题数 | 不变题数 |
| --- | ---: | ---: | ---: |
| recall_3 | 1 | 2 | 12 |
| mrr_3 | 2 | 1 | 12 |
| evidence_set_hit_3 | 1 | 1 | 13 |

## 重排后仍需处理的问题

- **cuda-memory-probe-173382**：完整证据已在前三，但首位非标准证据。
  问题：Why can torch.cuda.empty_cache() not release GPU storage still referenced by input_ids or output_ids after generation?
  重排前：pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-doc-faq-e4deb2c2c7b55c87
  重排后：pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-doc-cuda-semantics-6387db1174d0a9b7
- **cuda-memory-dev-forum65196**：候选缺少完整证据组。
  问题：Why does calling torch.cuda.empty_cache() on every training iteration slow training rather than speed it up?
  重排前：pt214-doc-autograd-919099535754a7f6 → pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-amp-examples-23be6023be32a009
  重排后：pt214-doc-cuda-semantics-14a233eff58841f0 → pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-faq-e4deb2c2c7b55c87
- **cuda-memory-dev-forum144123**：候选缺少完整证据组。
  问题：Why does extracting features with a pretrained network in eval mode still use autograd memory, and how can I disable recording when no backward pass is needed?
  重排前：pt214-doc-autograd-a6ddd1ead8318887 → pt214-doc-autograd-b3585eaf5ef11d95 → pt214-doc-autograd-f1333e0fa2db8a7c
  重排后：pt214-doc-autograd-a6ddd1ead8318887 → pt214-doc-autograd-f1333e0fa2db8a7c → pt214-doc-autograd-f9c347a869a473ee
- **cuda-memory-dev-forum87680**：完整证据已在前三，但首位非标准证据。
  问题：Why can creating a tiny CUDA tensor show hundreds of megabytes in nvidia-smi, while another tiny operation or no_grad makes no visible difference there?
  重排前：pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-c4cec9336d1b82d9 → pt214-api-memory-allocated-80238e5f78ce7c1e
  重排后：pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-api-no-grad-b9fcf908616c32e8 → pt214-api-memory-allocated-80238e5f78ce7c1e
- **cuda-memory-dev-forum39002**：候选缺少完整证据组。
  问题：My prediction loop stores outputs and runs out of CUDA memory even though I called model.eval(). How do I avoid recording backward information for inference?
  重排前：pt214-doc-faq-c0dc6cbaf5a8df04 → pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-autograd-b3585eaf5ef11d95
  重排后：pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-faq-c0dc6cbaf5a8df04 → pt214-doc-autograd-b3585eaf5ef11d95
- **cuda-memory-dev-forum19615**：候选证据已齐，但最终前三未保留完整证据组。
  问题：Do model.eval() and torch.no_grad() do the same thing during validation, or should I use both when no gradients are needed?
  重排前：pt214-doc-autograd-b3585eaf5ef11d95 → pt214-api-no-grad-b9fcf908616c32e8 → pt214-doc-autograd-2f4ad904473833d2
  重排后：pt214-doc-autograd-b3585eaf5ef11d95 → pt214-api-inference-mode-f5a17d12e0e170ba → pt214-doc-autograd-a6ddd1ead8318887

## 输入、输出与调用路线

- 输入：`results/retrieval_docs_v1/topk.jsonl`、`excluded.jsonl`、`indexes/pytorch_docs_v1/corpus.jsonl` 及本地 Reranker。
- 输出：`results/pytorch_docs_rerank_eval_v1/summary.json`（汇总）、`topk.jsonl`（逐题排名）、`failures.jsonl`（失败阶段）、`excluded.jsonl`、`manifest.json`。
- 调用：run_retrieval_comparison.py → evaluate_saved_reranker() → rerank_documents() → measure() → 保存结果。模型只加载一次。

## 结论边界

事后助手复核发现一处确定的可替代证据漏标：`cuda-memory-dev-forum19615` 的重排 Top-3 同时包含 `pt214-doc-autograd-b3585eaf5ef11d95`（eval 不关闭梯度、与 no-grad 正交）和 `pt214-doc-autograd-a6ddd1ead8318887`（no-grad 不记录反向图）。两段共同支持该问题，但此组合不在冻结的 sufficient_evidence_sets 中。因此本题“完整证据命中下降”包含标签造成的假阴性，不能直接解释成实际回答证据变差。

复核记录：`results/pytorch_docs_rerank_eval_v1/label_audit.jsonl`。本轮未改标签、未回填分数，也未重跑模型。下一版标签需对所有方法的候选统一审核，避免只补对某个方法有利的标签。

- 仅说明当前小规模开发集上的变化；不能据此宣称泛化提升或生成答案更正确。
- 标签中的可替代证据并未穷尽；失败分类依据现有标签，不是模型错误原因的最终证明。
- 不足证据题即使获得高分，也不表示可回答；本轮不做相似度阈值拒答。
- 候选缺失应改进召回；候选有完整证据但 Top-3 不完整，应检查排序或上下文预算。
