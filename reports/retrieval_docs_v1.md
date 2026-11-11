# 官方正文语料检索对照 docs_v1

235 条片段；18 道问题；15 道计分；3 道证据不足。标注由助手审核，属于开发数据，不是独立测试集。

每路召回 5 条，最终取 Top-3，RRF 常数为 60。文档最长 745 tokens，编码上限 1024，本轮没有输入截断。

| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回率 | 完整证据命中@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.544 | 0.700 | 0.767 | 0.700 | 0.600 |
| Dense | 0.522 | 0.644 | 0.622 | 0.700 | 0.667 |
| RRF | 0.522 | 0.789 | 0.733 | 0.822 | 0.733 |

Recall 衡量已审核相关证据 ID 的覆盖比例；MRR 衡量第一条相关证据的名次。完整证据命中要求前三条包含至少一个完整 sufficient_evidence_set：组间是可替代方案，组内片段需共同出现。

RRF 候选召回率基于两路 Top-5 的并集，与单路候选数量不同。

## 需要分析的题目

### cuda-memory-issue-40989-q01

In a PyTorch CUDA workload, what do allocated and reserved GPU memory represent, and why can reserved memory be greater?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
充分证据组：[["pt214-doc-cuda-semantics-ed1f4734bc0b007f"]]
- BM25: pt214-doc-cuda-memory-12d02048a9455cc2 -> pt214-doc-cuda-semantics-30a4d6e4f164ea5f -> pt214-doc-cuda-semantics-6369e210b75e6403 (候选中没有标准证据)
- Dense: pt214-doc-cuda-semantics-ed1f4734bc0b007f -> pt214-doc-cuda-memory-bcb373700d97230a -> pt214-doc-faq-e4deb2c2c7b55c87 (首位相关；完整证据组已齐)
- RRF: pt214-doc-cuda-semantics-30a4d6e4f164ea5f -> pt214-doc-cuda-memory-12d02048a9455cc2 -> pt214-doc-cuda-semantics-ed1f4734bc0b007f (候选包含部分或全部证据，但首位不相关)

### cuda-memory-probe-173382

Why can torch.cuda.empty_cache() not release GPU storage still referenced by input_ids or output_ids after generation?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
充分证据组：[["pt214-doc-cuda-semantics-ed1f4734bc0b007f"]]
- BM25: pt214-api-empty-cache-d178cb1445bac913 -> pt214-doc-cuda-semantics-ed1f4734bc0b007f -> pt214-doc-cuda-semantics-6387db1174d0a9b7 (候选包含部分或全部证据，但首位不相关)
- Dense: pt214-api-empty-cache-d178cb1445bac913 -> pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-faq-8aa450775980de2f (候选中没有标准证据)
- RRF: pt214-api-empty-cache-d178cb1445bac913 -> pt214-doc-cuda-semantics-ed1f4734bc0b007f -> pt214-doc-faq-e4deb2c2c7b55c87 (候选包含部分或全部证据，但首位不相关)

### cuda-memory-probe-forum2770-p28

My epoch totals accumulate loss tensors, and GPU usage keeps rising even after I delete the local losses. Where should I convert or detach the values?

标准证据：pt214-doc-faq-e4deb2c2c7b55c87
充分证据组：[["pt214-doc-faq-e4deb2c2c7b55c87"]]
- BM25: pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-amp-examples-3d0cf5f86a49bf02 -> pt214-doc-amp-examples-8aba06d4217d9617 (首位相关；完整证据组已齐)
- Dense: pt214-doc-cuda-semantics-6369e210b75e6403 -> pt214-doc-faq-8aa450775980de2f -> pt214-doc-faq-e4deb2c2c7b55c87 (候选包含部分或全部证据，但首位不相关)
- RRF: pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-cuda-semantics-6369e210b75e6403 -> pt214-doc-amp-examples-3d0cf5f86a49bf02 (首位相关；完整证据组已齐)

### cuda-memory-dev-forum65196

Why does calling torch.cuda.empty_cache() on every training iteration slow training rather than speed it up?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
充分证据组：[["pt214-doc-cuda-semantics-ed1f4734bc0b007f"]]
- BM25: pt214-doc-autograd-919099535754a7f6 -> pt214-doc-amp-examples-23be6023be32a009 -> pt214-doc-autograd-b3585eaf5ef11d95 (候选中没有标准证据)
- Dense: pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-api-empty-cache-d178cb1445bac913 -> pt214-doc-cuda-semantics-14a233eff58841f0 (候选中没有标准证据)
- RRF: pt214-doc-autograd-919099535754a7f6 -> pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-amp-examples-23be6023be32a009 (候选中没有标准证据)

### cuda-memory-dev-forum144123

Why does extracting features with a pretrained network in eval mode still use autograd memory, and how can I disable recording when no backward pass is needed?

标准证据：pt214-doc-autograd-58c0c655fd22c796, pt214-doc-autograd-b3585eaf5ef11d95, pt214-api-no-grad-b9fcf908616c32e8
充分证据组：[["pt214-doc-autograd-58c0c655fd22c796"], ["pt214-doc-autograd-b3585eaf5ef11d95", "pt214-api-no-grad-b9fcf908616c32e8"]]
- BM25: pt214-doc-autograd-a6ddd1ead8318887 -> pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-doc-checkpoint-d95e4ca228fbeed9 (候选包含部分或全部证据，但首位不相关)
- Dense: pt214-doc-autograd-a6ddd1ead8318887 -> pt214-doc-autograd-561ecafd353b29fc -> pt214-doc-autograd-f1333e0fa2db8a7c (候选包含部分或全部证据，但首位不相关)
- RRF: pt214-doc-autograd-a6ddd1ead8318887 -> pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-doc-autograd-f1333e0fa2db8a7c (候选包含部分或全部证据，但首位不相关)

### cuda-memory-dev-forum87680

Why can creating a tiny CUDA tensor show hundreds of megabytes in nvidia-smi, while another tiny operation or no_grad makes no visible difference there?

标准证据：pt214-api-memory-allocated-80238e5f78ce7c1e, pt214-api-no-grad-b9fcf908616c32e8
充分证据组：[["pt214-api-memory-allocated-80238e5f78ce7c1e", "pt214-api-no-grad-b9fcf908616c32e8"]]
- BM25: pt214-api-empty-cache-d178cb1445bac913 -> pt214-api-memory-allocated-80238e5f78ce7c1e -> pt214-doc-cuda-semantics-ed1f4734bc0b007f (候选包含部分或全部证据，但首位不相关)
- Dense: pt214-doc-cuda-semantics-c4cec9336d1b82d9 -> pt214-doc-cuda-semantics-8e70209d7b222314 -> pt214-doc-cuda-semantics-711c17b2306cdd48 (候选包含部分或全部证据，但首位不相关)
- RRF: pt214-api-empty-cache-d178cb1445bac913 -> pt214-doc-cuda-semantics-c4cec9336d1b82d9 -> pt214-api-memory-allocated-80238e5f78ce7c1e (候选包含部分或全部证据，但首位不相关)

### cuda-memory-dev-forum39002

My prediction loop stores outputs and runs out of CUDA memory even though I called model.eval(). How do I avoid recording backward information for inference?

标准证据：pt214-doc-autograd-58c0c655fd22c796, pt214-doc-autograd-b3585eaf5ef11d95, pt214-api-no-grad-b9fcf908616c32e8
充分证据组：[["pt214-doc-autograd-58c0c655fd22c796"], ["pt214-doc-autograd-b3585eaf5ef11d95", "pt214-api-no-grad-b9fcf908616c32e8"]]
- BM25: pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-faq-c0dc6cbaf5a8df04 (首位相关，但前三条证据组未齐)
- Dense: pt214-doc-faq-c0dc6cbaf5a8df04 -> pt214-doc-faq-7a56befb7f28adcd -> pt214-doc-faq-e4deb2c2c7b55c87 (候选中没有标准证据)
- RRF: pt214-doc-faq-c0dc6cbaf5a8df04 -> pt214-doc-faq-e4deb2c2c7b55c87 -> pt214-doc-autograd-b3585eaf5ef11d95 (候选包含部分或全部证据，但首位不相关)

### cuda-memory-dev-forum19615

Do model.eval() and torch.no_grad() do the same thing during validation, or should I use both when no gradients are needed?

标准证据：pt214-doc-autograd-b3585eaf5ef11d95, pt214-doc-autograd-58c0c655fd22c796, pt214-api-no-grad-b9fcf908616c32e8
充分证据组：[["pt214-doc-autograd-b3585eaf5ef11d95", "pt214-doc-autograd-58c0c655fd22c796"], ["pt214-doc-autograd-b3585eaf5ef11d95", "pt214-api-no-grad-b9fcf908616c32e8"]]
- BM25: pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-doc-autograd-2f4ad904473833d2 -> pt214-api-inference-mode-f5a17d12e0e170ba (首位相关，但前三条证据组未齐)
- Dense: pt214-api-no-grad-b9fcf908616c32e8 -> pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-doc-autograd-a6ddd1ead8318887 (首位相关；完整证据组已齐)
- RRF: pt214-doc-autograd-b3585eaf5ef11d95 -> pt214-api-no-grad-b9fcf908616c32e8 -> pt214-doc-autograd-2f4ad904473833d2 (首位相关；完整证据组已齐)

## 不计入 Recall 的问题

- cuda-memory-probe-45334: The 235-chunk official-document corpus contains no causal diagnosis of CPU RAM growth in this PyTorch 1.6 report. no_grad is already active and loss.item() is already used; 003 and 014 are not sufficient answers.
- cuda-memory-dev-issue173049: The extracted allocator documentation describes expandable_segments but not the misleading-message defect or its first fixed release. The issue now links a fix commit, but that fact is absent from the current corpus and does not establish the first release.
- cuda-memory-dev-forum85389: The extracted corpus discusses shared graphs across threads and shows a multiple-loss AMP example, but these bounded contexts do not directly establish the full generic memory-and-final-release answer. The earlier sufficient forum reply is not included in this official-only corpus.

## 结论边界

- 助手审核可能遗漏其他充分的等价片段，不能把标注称为穷尽性的人工 gold。
- 复用经过缩窄的问题，但语料、gold ID 和编码上限已改变；新旧平均分不能直接作为受控的效果改进对照。
- 这些是证据单元的检索指标，不是生成答案正确率，也没有验证自动拒答性能。
- results/retrieval_docs_v1 中的候选排名、原始分数及指标保持不变；只澄清多证据问题的报告显示。

