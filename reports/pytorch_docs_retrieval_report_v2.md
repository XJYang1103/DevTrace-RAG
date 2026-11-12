# 新版检索开发对照 pytorch_docs_dev_v2

日期：2026-11-12。助手审核标注；本报告仅运行开发集，不能作为独立测试或泛化效果结论。

语料 447 条；问题 35 道；计分 29 道；证据不足排除 6 道。
两路各取 5 条；最终 Top-3；RRF 常数 60；同一模型和语料顺序。

| 方法 | Recall@1 | Recall@3 | MRR@3 | 候选召回率 | 完整证据命中@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.474 | 0.687 | 0.667 | 0.739 | 0.621 |
| Dense | 0.560 | 0.733 | 0.718 | 0.761 | 0.724 |
| RRF | 0.491 | 0.799 | 0.736 | 0.859 | 0.724 |

候选召回率：BM25/Dense 基于各自 Top-5；RRF 基于两路候选并集，并非相同候选数量。

MRR@3：第一条标准证据在前三名的名次倒数，未进前三为 0，再按题平均。

完整证据命中@3：前三条包含至少一个完整 sufficient_evidence_set。组内片段需共同出现，组间是可替代方案；它与召回所有相关片段的 Recall 不同。

长度检查：文档最长 745 tokens，问题最长 59 tokens，编码上限 1024，没有超限输入。

## 需要分析的题目

首位相关与前三条证据完整是不同条件；只记录现象，不将相关性当作错误原因的证明。

### cuda-memory-issue-40989-q01

In a PyTorch CUDA workload, what do allocated and reserved GPU memory represent, and why can reserved memory be greater?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
- BM25: pt214-doc-cuda-memory-12d02048a9455cc2 → pt214-doc-cuda-semantics-30a4d6e4f164ea5f → pt214-api-memory-stats-098959a552c1b73d（候选缺失）
- Dense: pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-doc-cuda-memory-bcb373700d97230a → pt214-doc-faq-e4deb2c2c7b55c87（首位相关；完整证据组已齐）
- RRF: pt214-doc-cuda-semantics-30a4d6e4f164ea5f → pt214-doc-cuda-memory-12d02048a9455cc2 → pt214-doc-cuda-semantics-ed1f4734bc0b007f（候选包含部分或全部证据，但首位不相关）

### cuda-memory-probe-173382

Why can torch.cuda.empty_cache() not release GPU storage still referenced by input_ids or output_ids after generation?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
- BM25: pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-doc-cuda-semantics-6387db1174d0a9b7（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-faq-8aa450775980de2f（候选缺失）
- RRF: pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-ed1f4734bc0b007f → pt214-doc-faq-e4deb2c2c7b55c87（候选包含部分或全部证据，但首位不相关）

### cuda-memory-probe-forum2770-p28

My epoch totals accumulate loss tensors, and GPU usage keeps rising even after I delete the local losses. Where should I convert or detach the values?

标准证据：pt214-doc-faq-e4deb2c2c7b55c87
- BM25: pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-amp-examples-3d0cf5f86a49bf02 → pt214-doc-amp-examples-8aba06d4217d9617（首位相关；完整证据组已齐）
- Dense: pt214-doc-cuda-semantics-6369e210b75e6403 → pt214-doc-faq-8aa450775980de2f → pt214-doc-faq-e4deb2c2c7b55c87（候选包含部分或全部证据，但首位不相关）
- RRF: pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-faq-8aa450775980de2f → pt214-doc-cuda-semantics-6369e210b75e6403（首位相关；完整证据组已齐）

### cuda-memory-dev-forum65196

Why does calling torch.cuda.empty_cache() on every training iteration slow training rather than speed it up?

标准证据：pt214-doc-cuda-semantics-ed1f4734bc0b007f
- BM25: pt214-api-ddp-8d0decef5ad3d464 → pt214-doc-autograd-919099535754a7f6 → pt214-api-ddp-2951da87b6627940（候选缺失）
- Dense: pt214-doc-faq-e4deb2c2c7b55c87 → pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-14a233eff58841f0（候选缺失）
- RRF: pt214-api-ddp-8d0decef5ad3d464 → pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-autograd-919099535754a7f6（候选缺失）

### cuda-memory-dev-forum144123

Why does extracting features with a pretrained network in eval mode still use autograd memory, and how can I disable recording when no backward pass is needed?

标准证据：pt214-doc-autograd-58c0c655fd22c796, pt214-doc-autograd-b3585eaf5ef11d95, pt214-api-no-grad-b9fcf908616c32e8
- BM25: pt214-doc-autograd-a6ddd1ead8318887 → pt214-doc-checkpoint-d95e4ca228fbeed9 → pt214-doc-autograd-b3585eaf5ef11d95（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-autograd-a6ddd1ead8318887 → pt214-doc-autograd-561ecafd353b29fc → pt214-doc-autograd-f1333e0fa2db8a7c（候选包含部分或全部证据，但首位不相关）
- RRF: pt214-doc-autograd-a6ddd1ead8318887 → pt214-doc-autograd-b3585eaf5ef11d95 → pt214-doc-autograd-f1333e0fa2db8a7c（候选包含部分或全部证据，但首位不相关）

### cuda-memory-dev-forum87680

Why can creating a tiny CUDA tensor show hundreds of megabytes in nvidia-smi, while another tiny operation or no_grad makes no visible difference there?

标准证据：pt214-api-memory-allocated-80238e5f78ce7c1e, pt214-api-no-grad-b9fcf908616c32e8
- BM25: pt214-api-empty-cache-d178cb1445bac913 → pt214-api-memory-allocated-80238e5f78ce7c1e → pt214-doc-cuda-semantics-ed1f4734bc0b007f（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-cuda-semantics-c4cec9336d1b82d9 → pt214-doc-cuda-semantics-8e70209d7b222314 → pt214-doc-cuda-semantics-711c17b2306cdd48（候选包含部分或全部证据，但首位不相关）
- RRF: pt214-api-empty-cache-d178cb1445bac913 → pt214-doc-cuda-semantics-c4cec9336d1b82d9 → pt214-api-memory-allocated-80238e5f78ce7c1e（候选包含部分或全部证据，但首位不相关）

### cuda-memory-dev-forum39002

My prediction loop stores outputs and runs out of CUDA memory even though I called model.eval(). How do I avoid recording backward information for inference?

标准证据：pt214-doc-autograd-58c0c655fd22c796, pt214-doc-autograd-b3585eaf5ef11d95, pt214-api-no-grad-b9fcf908616c32e8
- BM25: pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-autograd-b3585eaf5ef11d95 → pt214-doc-faq-c0dc6cbaf5a8df04（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-faq-c0dc6cbaf5a8df04 → pt214-doc-faq-7a56befb7f28adcd → pt214-doc-faq-e4deb2c2c7b55c87（候选缺失）
- RRF: pt214-doc-faq-e4deb2c2c7b55c87 → pt214-doc-faq-c0dc6cbaf5a8df04 → pt214-doc-autograd-b3585eaf5ef11d95（候选包含部分或全部证据，但首位不相关）

### cuda-memory-dev-forum19615

Do model.eval() and torch.no_grad() do the same thing during validation, or should I use both when no gradients are needed?

标准证据：pt214-api-no-grad-b9fcf908616c32e8, pt214-doc-autograd-58c0c655fd22c796, pt214-doc-autograd-a6ddd1ead8318887, pt214-doc-autograd-b3585eaf5ef11d95
- BM25: pt214-doc-autograd-b3585eaf5ef11d95 → pt214-doc-autograd-2f4ad904473833d2 → pt214-api-inference-mode-f5a17d12e0e170ba（首位相关，但前三条证据组未齐）
- Dense: pt214-api-no-grad-b9fcf908616c32e8 → pt214-doc-autograd-b3585eaf5ef11d95 → pt214-doc-autograd-a6ddd1ead8318887（首位相关；完整证据组已齐）
- RRF: pt214-doc-autograd-b3585eaf5ef11d95 → pt214-api-no-grad-b9fcf908616c32e8 → pt214-doc-autograd-2f4ad904473833d2（首位相关；完整证据组已齐）

### pytorch-docs-issue-40403-q01

Dataset 在初始化时创建 CUDA tensor，多进程 DataLoader 随后报 Cannot re-initialize CUDA in forked subprocess。按当前文档，CUDA 子进程应使用什么启动方式？

标准证据：pt214-doc-multiprocessing-df410fd94c5d0535
- BM25: pt214-doc-faq-d7a56509170c6cbc → pt214-doc-windows-71ffe46d85b23d5f → pt214-doc-cuda-semantics-a888599676ea65fd（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-multiprocessing-df410fd94c5d0535 → pt214-doc-windows-71ffe46d85b23d5f → pt214-doc-data-354d5cd42413b08a（首位相关；完整证据组已齐）
- RRF: pt214-doc-windows-71ffe46d85b23d5f → pt214-doc-multiprocessing-df410fd94c5d0535 → pt214-doc-faq-d7a56509170c6cbc（候选包含部分或全部证据，但首位不相关）

### pytorch-docs-issue-68861-q01

Gunicorn forks workers after a PyTorch model has initialized CUDA. Why can the child process fail with Cannot re-initialize CUDA, and what initialization constraint should I check?

标准证据：pt214-doc-multiprocessing-6273b66300e6d66f
- BM25: pt214-doc-cuda-semantics-a888599676ea65fd → pt214-doc-multiprocessing-6273b66300e6d66f → pt214-doc-cuda-env-b8b823b64f8db8c4（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-cuda-semantics-a888599676ea65fd → pt214-doc-cuda-semantics-ae17005984840ade → pt214-doc-faq-e4deb2c2c7b55c87（候选缺失）
- RRF: pt214-doc-cuda-semantics-a888599676ea65fd → pt214-doc-cuda-env-b8b823b64f8db8c4 → pt214-doc-multiprocessing-6273b66300e6d66f（候选包含部分或全部证据，但首位不相关）

### pytorch-docs-issue-40907-q01

使用 GradScaler 后，我在 scaler.scale(loss).backward() 后直接 clip_grad_norm_，loss 不再下降。按文档，裁剪前应先做什么，为什么？

标准证据：pt214-doc-amp-examples-4c0cd13d0fa7de17, pt214-doc-amp-examples-946e57a1997dfe13
- BM25: pt214-doc-amp-examples-3d0cf5f86a49bf02 → pt214-doc-amp-examples-23be6023be32a009 → pt214-doc-amp-examples-78cefd5819755632（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-amp-examples-946e57a1997dfe13 → pt214-doc-amp-examples-4c0cd13d0fa7de17 → pt214-doc-amp-examples-78cefd5819755632（首位相关；完整证据组已齐）
- RRF: pt214-doc-amp-examples-3d0cf5f86a49bf02 → pt214-doc-amp-examples-4c0cd13d0fa7de17 → pt214-doc-amp-examples-78cefd5819755632（候选包含部分或全部证据，但首位不相关）

### pytorch-docs-issue-40907-clipping-order

When clipping gradients with AMP, what is the documented order of scale(loss).backward(), unscale_, clip_grad_norm_, step, and update?

标准证据：pt214-doc-amp-examples-4c0cd13d0fa7de17
- BM25: pt214-doc-amp-examples-4c0cd13d0fa7de17 → pt214-doc-amp-examples-3d0cf5f86a49bf02 → pt214-doc-amp-examples-946e57a1997dfe13（首位相关；完整证据组已齐）
- Dense: pt214-doc-amp-examples-946e57a1997dfe13 → pt214-doc-amp-examples-4c0cd13d0fa7de17 → pt214-doc-amp-6053327409f0d8ee（候选包含部分或全部证据，但首位不相关）
- RRF: pt214-doc-amp-examples-4c0cd13d0fa7de17 → pt214-doc-amp-examples-946e57a1997dfe13 → pt214-doc-amp-examples-30c2b7a2a35eaee3（首位相关；完整证据组已齐）

### pytorch-docs-issue-39141-q01

GAN 训练中两次 backward 之间执行了 optimizer.step，随后报 tensor version 不匹配。Autograd 怎样检查保存的 tensor 是否被原地修改，retain_graph=True 是否能阻止这种修改？

标准证据：pt214-api-tensor-backward-2199f89c2e7ead05, pt214-doc-autograd-7bcc93477c01a7d6
- BM25: pt214-doc-amp-examples-ad0b8b0867c183b9 → pt214-doc-checkpoint-02b603eeb341cd24 → pt214-doc-autograd-3a03807f0911117e（候选缺失）
- Dense: pt214-doc-autograd-7bcc93477c01a7d6 → pt214-doc-autograd-850e2238e1b47c18 → pt214-doc-autograd-8eb832c9276519c6（首位相关，但前三条证据组未齐）
- RRF: pt214-doc-amp-examples-ad0b8b0867c183b9 → pt214-doc-autograd-7bcc93477c01a7d6 → pt214-doc-checkpoint-02b603eeb341cd24（候选包含部分或全部证据，但首位不相关）

### pytorch-docs-issue-71062-q01

A cached parametrization triggers Trying to backward through the graph a second time. What does retain_graph control, and does that error alone prove that retain_graph=True is the right long-term fix?

标准证据：pt214-api-tensor-backward-2199f89c2e7ead05
- BM25: pt214-doc-autograd-8eb832c9276519c6 → pt214-doc-autograd-3a03807f0911117e → pt214-doc-autograd-0e0a59bebf55d0fa（候选缺失）
- Dense: pt214-doc-autograd-8eb832c9276519c6 → pt214-api-ddp-2951da87b6627940 → pt214-api-ddp-39fa1b79cd8df96d（候选缺失）
- RRF: pt214-doc-autograd-8eb832c9276519c6 → pt214-doc-autograd-3a03807f0911117e → pt214-api-ddp-2951da87b6627940（候选缺失）

### pytorch-docs-issue-78475-unsupported-operation

开启 torch.use_deterministic_algorithms(True) 后，某个 CUDA 算子因没有确定性实现而报错，这符合这个开关的设计吗？

标准证据：pt214-doc-randomness-5248437fcdea35af
- BM25: pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-5248437fcdea35af → pt214-doc-randomness-3007182dc36a7a97（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-randomness-5248437fcdea35af → pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-1b2574674ec16065（首位相关；完整证据组已齐）
- RRF: pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-5248437fcdea35af → pt214-doc-randomness-1b2574674ec16065（候选包含部分或全部证据，但首位不相关）

### pytorch-docs-issue-12207-q01

我设置了 cudnn.deterministic=True 和 benchmark=False，却仍不能复现整个训练。能否只凭这两个开关保证所有 PyTorch 操作、不同版本和 CPU/GPU 结果一致？

标准证据：pt214-doc-randomness-5ddf24ba2b935c59, pt214-doc-randomness-87abafd82062d805
- BM25: pt214-doc-randomness-584206c635e4ae17 → pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-3007182dc36a7a97（候选包含部分或全部证据，但首位不相关）
- Dense: pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-5ddf24ba2b935c59 → pt214-doc-randomness-584206c635e4ae17（首位相关；完整证据组已齐）
- RRF: pt214-doc-randomness-87abafd82062d805 → pt214-doc-randomness-584206c635e4ae17 → pt214-doc-randomness-5248437fcdea35af（首位相关，但前三条证据组未齐）

## 不计分问题

- cuda-memory-probe-45334: The 235-chunk official-document corpus contains no causal diagnosis of CPU RAM growth in this PyTorch 1.6 report. no_grad is already active and loss.item() is already used; 003 and 014 are not sufficient answers.
- cuda-memory-dev-issue173049: The extracted allocator documentation describes expandable_segments but not the misleading-message defect or its first fixed release. The issue now links a fix commit, but that fact is absent from the current corpus and does not establish the first release.
- cuda-memory-dev-forum85389: The extracted corpus discusses shared graphs across threads and shows a multiple-loss AMP example, but these bounded contexts do not directly establish the full generic memory-and-final-release answer. The earlier sufficient forum reply is not included in this official-only corpus.
- pytorch-docs-issue-32424-q01: 一般 pin_memory 文档不足以证明特定版本的 context 分配缺陷。
- pytorch-docs-issue-21081-q01: 要求具体历史修复；当前知识库没有该修复记录。
- pytorch-docs-issue-66504-q01: 不把通用版本计数说明冒充特定 DDP/BatchNorm 故障修复证据。

## 使用边界

- 同源问题和证据、相关主题重复仍然存在；按来源组/主题规划后续测试集。
- 历史软件版本未核实的状态保持不变，相关性审核不代表故障复现或跨版本验证。
- 不足证据的问题仍可能返回高分相似片段；当前检索流程尚无自动拒答判定。
- 旧实验的语料、标准证据或问题组成不同，不能用两轮平均分直接宣称改进。
- topk.jsonl 保存每路候选和最终前三；excluded.jsonl 保留无充分证据问题的返回结果。
