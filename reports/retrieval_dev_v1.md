# 新版检索开发对照 v1

日期：2026-11-10。助手审核标注；没有独立测试集，不能作为泛化效果结论。

语料 20 条；问题 18 道；计分 16 道；证据不足排除 2 道。
两路各取 5 条；最终 Top-3；RRF 常数 60；同一模型和语料顺序。

| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回率 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.750 | 0.938 | 0.844 | 0.938 |
| Dense | 1.000 | 1.000 | 1.000 | 1.000 |
| RRF | 0.938 | 1.000 | 0.958 | 1.000 |

候选召回率：BM25/Dense 基于各自 Top-5；RRF 基于两路候选并集，并非相同候选数量。

MRR@3：第一条标准证据在前三名的名次倒数，未进前三为 0，再按题平均。

## 首位未命中的题目

只记录现象，不将相关性当作错误原因的证明。

### cuda-memory-issue-40989-q01

In a PyTorch CUDA workload, what do allocated and reserved GPU memory represent, and why can reserved memory be greater?

标准证据：pt214-cuda-memory-001
- BM25: cuda-memory-forum-87680-context → pt214-cuda-memory-001 → pt214-cuda-memory-002（候选包含证据，但排名靠后）
- Dense: pt214-cuda-memory-001 → pt214-cuda-memory-002 → pt214-cuda-memory-004（首位命中）
- RRF: pt214-cuda-memory-001 → pt214-cuda-memory-002 → pt214-cuda-memory-004（首位命中）

### cuda-memory-probe-173382

Why can torch.cuda.empty_cache() not release GPU storage still referenced by input_ids or output_ids after generation?

标准证据：pt214-cuda-memory-002
- BM25: pt214-cuda-memory-004 → pt214-cuda-memory-002 → cuda-memory-forum-65196-cache-cost（候选包含证据，但排名靠后）
- Dense: pt214-cuda-memory-002 → pt214-cuda-memory-001 → pt214-cuda-memory-004（首位命中）
- RRF: pt214-cuda-memory-002 → pt214-cuda-memory-004 → pt214-cuda-memory-001（首位命中）

### cuda-memory-dev-forum155701

An OOM message suggests max_split_size_mb because reserved memory is much larger than allocated memory. What evidence should I inspect before trying this setting?

标准证据：pt214-cuda-memory-006
- BM25: cuda-memory-forum-87680-context → pt214-cuda-memory-008 → pt214-cuda-memory-009（候选缺失）
- Dense: pt214-cuda-memory-006 → pt214-cuda-memory-008 → pt214-cuda-memory-013（首位命中）
- RRF: pt214-cuda-memory-008 → cuda-memory-forum-87680-context → pt214-cuda-memory-006（候选包含证据，但排名靠后）

### cuda-memory-dev-forum184861

After changing my model implementation and allocator settings, nvidia-smi reports much more memory. Which PyTorch counter should I use to compare memory actually occupied by tensors?

标准证据：pt214-cuda-memory-001
- BM25: cuda-memory-forum-87680-context → pt214-cuda-memory-001 → pt214-cuda-memory-004（候选包含证据，但排名靠后）
- Dense: pt214-cuda-memory-001 → pt214-cuda-memory-004 → pt214-cuda-memory-002（首位命中）
- RRF: pt214-cuda-memory-001 → cuda-memory-forum-87680-context → pt214-cuda-memory-004（首位命中）

## 不计分问题

- cuda-memory-probe-45334: The 20-chunk corpus contains no causal diagnosis of CPU RAM growth in this PyTorch 1.6 report. no_grad is already active and loss.item() is already used; 003 and 014 are not sufficient answers.
- cuda-memory-dev-issue173049: 007 describes expandable_segments but not the misleading-message defect or its first fixed release. The issue now links a fix commit, but that fact is absent from the current corpus and does not establish the first release.

## 使用边界

- 同源问题和证据、相关主题重复仍然存在；按来源组/主题规划后续测试集。
- 历史软件版本未核实的状态保持不变，相关性审核不代表故障复现或跨版本验证。
- 不足证据的问题仍可能返回高分相似片段；当前检索流程尚无自动拒答判定。
- 旧实验只有 5 条语料且问题组成不同，不能用两轮平均分直接宣称改进。
- topk.jsonl 保存每路候选和最终前三；excluded.jsonl 保留无充分证据问题的返回结果。
