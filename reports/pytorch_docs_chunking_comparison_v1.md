# 同源同预算切片开发对照

本轮连续完成：统一数据规则→审核关键事实→关联新证据集合→两套独立索引→四路检索/重排→逐题改善与退步。没有生成回答、没有消费新测试，也没有切换网页索引。

## 输入、调用与输出

- 输入：411页原始缓存、100道已有开发题中的78道有证据题、预先选定20道题的关键事实审核。
- configs/pytorch_docs_chunking_comparison_v1.json → scripts/pytorch_docs_compare_chunking.py → results/pytorch_docs_chunking_comparison_v1/与indexes/pytorch_docs_chunking_comparison_v1/{fixed,structured}/。
- data/eval/pytorch_docs_chunking_review_v1.json → reviewed_references_all_sources.jsonl → scripts/pytorch_docs_summarize_chunking.py → fixed_eval_reviewed.jsonl、structured_eval_reviewed.jsonl与本报告。
- 旧anchors只用于回到原文；新标签保留充分证据组合，不直接复制旧ID，不把所有相交chunk当标准证据。

## 控制条件与语料

两组同源、统一全局规范正文精确去重及至少5词过滤；512-token目标和64-token重叠预算，BGE-M3、编码上限1024、候选各20、RRF常数60、同一重排模型和FP16。关闭证据组装与生成；结构方案仅重复能完整保留的短正文块，遇代码不强行复制，因此实际overlap不同，这是结构策略的一部分。
这是新的受控结构512方案，不等于旧混合批次2,451条；固定方案也经统一去重，从准备版1,882条变为本轮数量。不是与旧封存成绩直接对比。

| 策略 | chunk数 | 平均tokens | 最长tokens |
| --- | ---: | ---: | ---: |
| fixed | 1872 | 454.4 | 513 |
| structured | 2223 | 336.3 | 512 |

## 20题关键事实评价

初版仅把事实定位在原来源，漏计其他页面中完全相同的定义。现已扩展到全部缓存页面中的相同原文，引用内容及知识要求不变，仅重算已保存排名；初版保留为anchor_only_summary.json及*_anchor_only_evaluation.jsonl。这个变化属于标注修正，不是算法提升。相同事实的不同语义改写仍未穷尽。
按原开发顺序预先选定20道有证据题，集中在CUDA内存、autograd、数据加载与AMP。必要事实由Codex核对原文后冻结，不是独立人工或未见测试，也不代表全主题泛化。
主要指标：固定Top-3的必要事实覆盖率、完整事实命中率；同一4096文档token预算下完整事实率。一个事实可以由多个片段共同保留，重叠部分不能重复计数。

| 策略 | 方法 | 事实覆盖@3 | 完整事实@3 | 完整事实@10 | 完整事实/4096tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed | BM25 | 0.733 | 0.650 | 0.800 | 0.800 |
| fixed | Dense | 0.592 | 0.550 | 0.700 | 0.750 |
| fixed | RRF | 0.742 | 0.650 | 0.900 | 0.900 |
| fixed | Reranker | 0.725 | 0.650 | 0.900 | 0.900 |
| structured | BM25 | 0.633 | 0.600 | 0.800 | 0.800 |
| structured | Dense | 0.650 | 0.650 | 0.650 | 0.700 |
| structured | RRF | 0.692 | 0.600 | 0.850 | 0.850 |
| structured | Reranker | 0.750 | 0.700 | 0.850 | 0.850 |

标准chunk标签Recall@3、MRR@10见summary.json的derived_chunk_label_metrics；不同切片的相关chunk数量不同，不能只比chunk Recall判胜负。first_complete_rr_10是凑齐事实所需前缀深度的倒数，不是标准MRR。

## 78题原正文覆盖诊断

对应原有105个证据单元，检查原chunk正文是否被检索结果保留；原标签单元含额外内容且承袭旧边界，所以这是保守的正文保留诊断，不是78题重新语义审核后的正确率。不能与20题关键事实指标混为一谈。

| 策略 | 方法 | 完整原文@3 | 完整原文/4096tokens |
| --- | --- | ---: | ---: |
| fixed | BM25 | 0.372 | 0.500 |
| fixed | Dense | 0.372 | 0.538 |
| fixed | RRF | 0.449 | 0.615 |
| fixed | Reranker | 0.423 | 0.667 |
| structured | BM25 | 0.474 | 0.603 |
| structured | Dense | 0.564 | 0.679 |
| structured | RRF | 0.564 | 0.769 |
| structured | Reranker | 0.641 | 0.821 |

## 成本、改善与退步

编码/建索引/召回时间与重排时间见summary.json各策略costs；仅本机一次运行，不是SLA。相同token上限不代表相同总token成本，结构方案短块更多，需同时看向量数、正文token量和重排成本。
20题重排Top-3完整事实：结构相对固定改善1题，退步0题。逐题看reviewed_paired_changes.jsonl。

## 本轮需要掌握什么

1. 先读本报告两张结果表，再看summary.json：区分固定K和同token预算；同一方法下比较策略，不能把Reranker收益算成切片收益。掌握标准是能说清哪一组在哪个口径更好、代价是什么。
2. 看reviewed_references_all_sources.jsonl的units.quote与matches，再看两个eval_reviewed文件的sufficient_evidence_sets：标准是必要知识被完整保留，不是相交就相关；多个片段可能共同需要。能解释为什么旧ID不能复制、为什么多组证据可替代即算掌握。
3. 在reviewed_paired_changes.jsonl找一条改善和一条退步，去fixed_evaluation.jsonl与structured_evaluation.jsonl检查methods.Reranker.ranking，并在对应corpus找正文。判断是边界割裂、标题/代码混入、候选缺失还是排序，不凭分数猜根因。
4. 需要改代码时只看compare_chunking.py的structured()、prepare()、covers()/metrics()，以及配置里的window_tokens/overlap_tokens；无需逐行研究索引保存等辅助代码。掌握到能修改一个变量、保持来源/标签/模型/预算不变，并解释结果即可。

## 限制与下一步

没有证明任意引用都正确，没有生成语义准确率，没有证明跨版本兼容。20题是开发子集，原文引用审核由助手完成。新标签不是穷尽相关性；不得按观察结果悄悄改参考事实抬分。
本轮已继续完成逐题复盘与下文证据组装消融；选择暂不切换切片，采用更简单的ranked6组装。后续进入多轮上下文对照，不因单一Top-3数字切换网页或反复重跑测试。

## 继续推进：证据组装消融与实际选择

输入原2,451条语料与release_v1开发集已保存深候选 → pytorch_docs_ablate_assembly.py → results/pytorch_docs_assembly_ablation_v1/。这是另一项实验，使用旧语料，不能与上面的新切片结果混算。未重新检索或运行模型。
固定相同候选、种子顺序、最多6条和4096-token上限；seed3作为小上下文参照，其他四组预算相同。78题依据原充分证据集合，20题补查相同事实原文。

| 组装策略 | 完整证据/78 | 20题完整事实 | 平均文档tokens |
| --- | ---: | ---: | ---: |
| seed3 | 52/78 | 0.700 | 967.0 |
| ranked6 | 60/78 | 0.750 | 1974.2 |
| reference_then_ranked6 | 59/78 | 0.700 | 1951.9 |
| neighbor_then_ranked6 | 55/78 | 0.700 | 1921.7 |
| current6 | 54/78 | 0.700 | 1899.1 |

ranked6相对原current6改善7题、退步1题；唯一退步为issue174763。完整差异见ranked_vs_current_changes.jsonl，不能说所有问题都改善。邻接/参考规则会挤占重排证据的名额，说明“能补上下文”不等于“优先补邻居一定更好”。
当前选择：保留原网页索引，在configs/devtrace_runtime.json设置assembly_policy=ranked6，按重排顺序在预算内补足最多6条；参考/邻接能力及旧配置回退仍保留。EvidenceAssembler默认开关不变，历史冻结源码和结果不回填。配置驱动的代表开发题组装与消融结果一致；未追加网页HTTP或生成质量验收，需重启服务加载配置。
原用户注释未改。pytorch_docs_query.py顶部流程建议更新为：每路20候选→RRF→重排→按重排顺序最多6条/4096文档tokens→生成；正文参考与邻接为可选对照规则，不再是当前默认补充顺序。
学习时先比较ranked6与current6，不能只比较seed3与current6。前者才能区分“加更多证据”和“按邻接/参考补证据”的贡献；可独立解释7题改善与1题退步、指出哪些因果仍需逐题核对，即达到本轮掌握要求。
