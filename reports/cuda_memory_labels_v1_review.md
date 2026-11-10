# CUDA memory v1 标注审核记录

## 当前数据入口

- 批次清单：`configs/cuda_memory_data_v1.json`，指定两份 Corpus、两份来源清单及一份审核版评价集。
- 合计 20 条语料、13 个证据来源、18 道真实来源派生问题；不包含原来的 5 道构造玩具题。
- 当前问题文件：`data/eval/cuda_memory_eval_dev_v1.jsonl`；候选文件保留用于历史实验和审核溯源，不作为当前评价输入。
- 最新对照见 [retrieval_dev_v1.md](retrieval_dev_v1.md)；结构检查入口为 `scripts/check_data_batch.py`。
- 片段是自行概括、问题是真实帖子缩窄改写，不能称为未经改动的网页原文或线上查询日志。来源版本未知时仍为 unknown，来源许可未核实状态仍保留。
- 原准备阶段文档 `cuda_memory_data_v1_review.md` 已被本记录和新版对照报告替代并清理。

## 审核结论

审核日期：2026-11-10。用户授权 Codex 自行审核。新增审核属于助手相关性与证据充分性判断，不等于用户逐题确认、故障复现或独立测试。

本轮产出 `data/eval/cuda_memory_eval_dev_v1.jsonl`，数据批次配置已指向此文件。原始三份候选文件保留。

- 共 18 题：原用户确认相关性 1 题；助手审核可由当前证据回答 15 题；助手审核当前证据不足 2 题。
- 16 题参加检索指标计算；2 题只保存返回结果，不能把空 gold 的 Recall 记为 0。
- 没有为了让检索指标更高而调整 gold；证据 ID 保留，补充逐题范围、主题组、审核人和审核说明。
- gold 标注的是能独立支持该题完整窄问题的片段；并非把所有主题相近的片段都算作标准证据。
- 历史版本未知或未核实的状态保留；审核针对当前文本提出的概念问题，不声称历史故障在 2.14 中已复现。

## 两处问题措辞修订

1. Issue173382：改成询问仍被 input_ids / output_ids 引用的存储为何不能由 empty_cache 释放，避免暗示仅删除这两个变量名就一定释放全部引用。
2. forum108619：缩窄为 OOM 后在 except 内重试及异常栈引用，匹配 FAQ 的实际边界，不诊断任意训练异常。

修订前文本保存在对应记录的 `query_before_review`；原候选文件亦保留。

## 逐题审核

| 问题 ID | 结论 | 标准片段 | 审核依据 |
| --- | --- | --- | --- |
| cuda-memory-issue-40989-q01 | 原用户确认，保留 | pt214-cuda-memory-001 | 001 explicitly distinguishes tensor memory from allocator-managed reserved memory; 002 does not independently define both counters. |
| cuda-memory-probe-173382 | 助手审核：窄问题可回答 | pt214-cuda-memory-002 | 002 explains that live tensor storage cannot be released by empty_cache. Deleting two names is not guaranteed to remove every reference. |
| cuda-memory-probe-forum2770-p28 | 助手审核：窄问题可回答 | pt214-cuda-memory-003 | 003 supports converting or detaching statistics before accumulation; deleting local names does not remove references held by epoch totals. |
| cuda-memory-probe-45334 | 助手审核：证据不足 | 无 | The 20-chunk corpus contains no causal diagnosis of CPU RAM growth in this PyTorch 1.6 report. no_grad is already active and loss.item() is already used; 003 and 014 are not sufficient answers. |
| cuda-memory-dev-forum65196 | 助手审核：窄问题可回答 | cuda-memory-forum-65196-cache-cost | The forum cache-cost chunk directly explains repeated allocation and synchronization; 002 only describes which memory empty_cache releases. |
| cuda-memory-dev-forum155701 | 助手审核：窄问题可回答 | pt214-cuda-memory-006 | 006 directly supports inspecting inactive split blocks before last-resort tuning. 012 supplies diagnostic counters but does not independently explain when max_split_size_mb should be tried. |
| cuda-memory-dev-forum151058 | 助手审核：窄问题可回答 | pt214-cuda-memory-006 | 006 covers the conditional benefit and performance cost. Do not assert that fragmentation caused every OOM or recommend one universal split size. |
| cuda-memory-dev-forum144123 | 助手审核：窄问题可回答 | pt214-cuda-memory-014 | 014 directly distinguishes eval and no_grad. Allocator counter chunk 001 does not explain gradient recording. |
| cuda-memory-dev-forum176471 | 助手审核：窄问题可回答 | pt214-cuda-memory-013 | 013 covers peak versus current tensor allocation and reset_peak_memory_stats; 001 lacks the interval-reset behavior. |
| cuda-memory-dev-forum122917 | 助手审核：窄问题可回答 | pt214-cuda-memory-016 | 016 covers replacing gradients with None and optimizer behavior differences; deleting a loss is not equivalent to clearing parameter gradients. |
| cuda-memory-dev-forum34896 | 助手审核：窄问题可回答 | pt214-cuda-memory-015 | 015 covers recomputing intermediates during backward in exchange for activation memory. Model checkpoint persistence is a different topic. |
| cuda-memory-dev-forum108619 | 助手审核：窄问题可回答 | pt214-cuda-memory-017 | 017 explicitly addresses OOM exception stack-frame references and recovery outside except. Narrow the query to OOM recovery rather than diagnosing every training exception. |
| cuda-memory-dev-forum87680 | 助手审核：窄问题可回答 | cuda-memory-forum-87680-context | The context chunk explains both initialization overhead and why tiny changes are not obvious in nvidia-smi. 001 alone omits context overhead. |
| cuda-memory-dev-forum184861 | 助手审核：窄问题可回答 | pt214-cuda-memory-001 | 001 explicitly names memory_allocated as the tensor-memory counter. The question is narrowed to measurement, not whether inheritance caused the observed change. |
| cuda-memory-dev-forum39002 | 助手审核：窄问题可回答 | pt214-cuda-memory-014 | 014 directly supports disabling autograd during prediction. no_grad does not guarantee bounded memory for arbitrarily many stored outputs. |
| cuda-memory-dev-issue173049 | 助手审核：证据不足 | 无 | 007 describes expandable_segments but not the misleading-message defect or its first fixed release. The issue now links a fix commit, but that fact is absent from the current corpus and does not establish the first release. |
| cuda-memory-dev-forum85389 | 助手审核：窄问题可回答 | cuda-memory-forum-85389-retain-graph | The retain-graph chunk answers explicit graph preservation and the final backward call. 003 concerns a distinct loss-accumulation mechanism. |
| cuda-memory-dev-forum19615 | 助手审核：窄问题可回答 | pt214-cuda-memory-014 | 014 directly supports using eval and no_grad for different purposes when inference needs no gradients. |

## 后续检索观察

运行记录见 [新版对照报告](retrieval_dev_v1.md)。数据标签先固定，再运行检索，不根据某个方法的排名反向修改标签。

`forum155701` 的标准片段是 006：BM25 Top-5 缺失，Dense 第一，RRF 第三。008 在两路均第二，所以 RRF 得到 1/62 + 1/62 ≈ 0.032258；006 只在 Dense 第一，所以得 1/61 ≈ 0.016393。另一个单路第一候选与 006 同分，框架按候选插入顺序处理并列，因此 006 位于第三。

这个结果说明融合可能把单路正确结果排后；它不证明 Dense 在独立真实查询上普遍优于混合检索。

## 关键来源

- [PyTorch OOM recovery FAQ](https://docs.pytorch.org/docs/2.14/notes/faq.html#my-out-of-memory-exception-handler-can-t-allocate-memory)
- [PyTorch evaluation mode](https://docs.pytorch.org/docs/2.14/notes/autograd.html#evaluation-mode-nn-module-eval)
- [retain_graph forum](https://discuss.pytorch.org/t/retain-graph-true-out-of-memory-issue/85389)
- [Issue173049](https://github.com/pytorch/pytorch/issues/173049)：可见修复提交引用，不据此推断首次修复的发行版本。
- [Issue45334](https://github.com/pytorch/pytorch/issues/45334)：报告 CPU RAM、no_grad 和 loss.item，不能标成 CUDA loss 累积问题。

