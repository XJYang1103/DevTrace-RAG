# BM25 术语表述对照实验

- 日期：2026-11-09。
- 目的：检查自然语言中的 allocated / reserved 与 Corpus 中 API 名称的词项差异是否影响检索。
- 原始数据：`data/corpus/cuda_memory_pytorch_2_14.jsonl`，5 条片段。
- 开发分析问题：5 道 toy 问题和 1 道 Issue #40989 改写候选题，分别汇总。
- 运行：在现有 devtrace-rag_312 环境执行 `python practice/bm25_compare_wording.py`。
- 两组配置：bm25s 0.2.1、默认 BM25 参数、英文词干处理、Corpus 使用 `stopwords="en"`，查询沿用现有脚本的设置，Top-3。

来源
- practice\bm25_eval_toy.py
- practice\bm25_eval_issue_40989.py
- practice\bm25_compare_wording.py
- reports\bm25_wording_comparison.md
- data\eval\cuda_memory_new_probes.jsonl
- data\eval\cuda_memory_issue_candidates.jsonl
- data\eval\cuda_memory_eval_toy.jsonl
## 改动

仅修改内存副本中 `pt214-cuda-memory-001` 的两个短语：

- Compare torch.cuda.`memory_allocated()` → Compare `allocated memory` reported by torch.cuda.memory_allocated()。
- with torch.cuda.`memory_reserved()` → with `reserved memory` reported by torch.cuda.memory_reserved()。

两处属于同一项干预：给 API 名称增加普通词术语。问题、证据标注及其他片段保持一致。原始 Corpus 与磁盘索引没有写入或覆盖。

## 实测结果

| 问题组 | 原始 Recall@1 | 变体 Recall@1 | 原始 Recall@3 | 变体 Recall@3 |
| --- | ---: | ---: | ---: | ---: |
| 5 道 toy 题 | 0.800 | 0.800 | 1.000 | 1.000 |
| 1 道 40989候选题 | 0.000 | 1.000 | 1.000 | 1.000 |

Issue 候选题的 Top-3 从 `003、001、002` 变为 `001、003、002`（ID 均省略共同前缀 `pt214-cuda-memory-`）。5 道 toy 题的 Top-3 顺序均未改变；toy 第 1 题仍未把标准片段排在首位。

## 结论边界

这次语料表述改动改善了已观察的40989题，且在当前 5 道 toy 题上未发现排名退步。改动同时影响词项、词频、文档长度和部分语料统计，不能据此给单个词分配精确因果贡献。

这些问题已被用于选择改动，属于开发分析数据；没有独立未见测试题，不能宣称整体检索能力提升。候选题的标签来自用户相关性判断，未代表原 Issue 的所有 OOM 问题均可回答。后续应收集新的同类及不同类问题验证。

## 新增来源问题检查

在保持原干预方式不变的情况下，新增 `data/eval/cuda_memory_new_probes.jsonl` 的 3 条来源改写问题。标签由 Codex 根据当前证据拟定，仍待用户复核；来源没有报告版本时记为 `unknown`。它们是本次后续收集的开发探查题，经过按主题选择和改写，不是盲测集。

| 来源 | 范围与拟标注 | 是否计算 Recall |
| --- | --- | --- |
| [Issue #173382](https://github.com/pytorch/pytorch/issues/173382) | 活跃张量与 empty_cache；候选证据 `002` | 是，按草稿标签试算 |
| [论坛主题 2770，第 26–29 帖](https://discuss.pytorch.org/t/gpu-memory-consumption-increases-while-training/2770?page=2) | 累积 loss 后删除局部变量；候选证据 `003` | 是，按草稿标签试算 |
| [Issue #45334](https://github.com/pytorch/pytorch/issues/45334) | PyTorch 1.6 中 no_grad 验证过程的 CPU RAM 增长，代码已经使用 loss.item()；当前 Corpus 缺少充分证据 | 否，保留为覆盖缺口 |

- 对其中 2 道非空证据题，原始组和变体组的平均 Recall@1、Recall@3 均为 1.000，Top-3 顺序均未改变。
- 原 5 道 toy 题及 Issue #40989 题的结果与上表一致。

结论仅限于：当前两个新来源改写问题上没有观察到收益或排名退步，所以不能证明术语改动能普遍提高检索效果。

缺证据题3的 Recall 分母为空，不应强行记为 0 或 1；因为当前corpus里面没有标准答案，所以就无法算召回率
