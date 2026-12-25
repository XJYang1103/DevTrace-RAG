# Final v1：新来源编译与导出专项评价

## 数据性质与边界

70个去重原始Issue候选中，经Codex核对初始问题及相关复现片段，整理40个不同来源的窄范围问题：30道有官方证据、5道需补用户信息、5道缺历史修复知识，3道含固定构造历史。未复现原故障，不是独立人工标注，也不是整个PyTorch排错领域的代表性随机样本。

新来源与既有100开发/50已用测试无直接重叠，所选Issue正文未发现直接引用已用Issue；按编译追踪/守卫/代码生成/导出契约审核了相关主题。主题标签字面不重叠不自动证明语义独立：与旧题仍共享PyTorch领域概念，公开预训练污染未排除。多个来源可能考查相同事实，不能按40个独立统计观测推断显著性。

5道补信息题刻意省略了原帖细节，标为constructed_abbreviation；3道历史为固定构造夹具。题目是来源启发的当前2.14文档问题，而不是原帖的完整故障问法；涉及旧缺陷时不将当前概念当已验证修复。

## 输入、输出及调用路线

1. data/eval/Final_test_collection_v1.json → scripts/pytorch_docs_collect_issues.py → data/raw/Final_test_v1/issues/原始快照。
2. data/reviews/Final_test_labels_v1.json＋冻结corpus＋旧分区 → scripts/evaluation/Final_prepare_test.py → data/eval/Final_test_v1.jsonl、data/sources/Final_test_sources_v1.jsonl、data/eval/Final_test_freeze_v1.json；机器审计为results/Final_test_preparation_v1.json。
3. scripts/evaluation/Final_evaluate.py → scripts/Final_query.py → 近期历史改写/环境分析 → 常驻混合检索、RRF、重排、ranked6 → Final_generate → 合同/编号检查 → results/Final_test_v1/。

每题只把query、必要history和显式环境送入真实链路；gold、标准事实、预期状态、参考独立问题和原帖标题都只用于评价。没有给模型标准证据ID来选正文。

主要结果文件：Final_execution_identity.json固定本轮评价工具与输入身份；Final_test_freeze_before_evaluation.json保留运行前封存；Final_runs/保存每题原始输出与日志；Final_retrieval.jsonl保存方法排名、原浅候选对照和最终上下文；Final_summary.json保存汇总。文件均在results/Final_test_v1/下。

## 比较口径

- Final实现不变：CPU Embedding、CUDA FP16重排，每路20候选、RRF常数60、3种子、ranked6最多6条/4096文档tokens、近期3轮，回答上限1536。
- BM25、Dense、RRF、RRF＋Reranker比较使用同一有效检索问题和同批逐题候选；有标准证据的30题统一计分。若链路提前澄清或失败，也不能悄悄从分母去掉。
- 浅候选对照从两路20条中各取前5，调用同一RRF，复用相同(query, chunk)的重排分数；同样按ranked6取最多6条/4096。它是可复算的检索/组装反事实，不额外生成浅候选回答，不能据此宣称生成质量也提高。
- Recall基于审核相关片段ID；完整证据按充分集合判定，同事实相同原文在其他页面的出现也有关联。语义等价表述未穷尽，因此完整率仍受标签限制。
- 5道知识缺口不是因为空标签就自动宣布不可答：核对问题是否要求精确历史修复、现有原文是否提供直接版本/提交依据，关键词扫描只是辅助。

## 本轮学习重点

### 先掌握“冻结后测量”，不要拿结果改测试

看Final_test_freeze_v1.json的dataset_sha256、implementation_manifest_sha256、evaluation_runs和status，再看运行前快照。数据与标签先封存，模型之后才调用。运行后应标记消耗；不能把差题删掉、参数调好后继续称未见测试。实现冻结清单保留当时状态，后续测试进度追加在测试标记中，不回填旧封存身份。

### 再掌握“是否完整”，不要只看单个片段命中

从Final_retrieval.jsonl找一条题，对照数据文件中的required_facts与sufficient_evidence_sets，依次检查candidate、Top-3、final_context_ids。能指出缺在哪一阶段才算掌握；有多个必要事实时，一条相关片段不能代替整组。看源码只需Final_evaluate.py的metrics/query_metrics，不必重写评分调度。

### 最后掌握“行为合适”与“回答有据”分开评价

看Final_summary.json的answer_behavior，再沿Final_runs查看structured_output、raw_output、citation_check、实际documents。澄清题的目标是不要虚构具体修复行，并提出必要问题；若answered明确限制并附有效追问，状态不匹配不能自动算语义错误。缺历史修复证据时不能用通用建议冒充PR或修复版本。字段/编号通过都不等于事实正确率。

掌握标准：能够独立解释同预算对照的收益或退步、一个失败所在阶段，以及当前数据不能证明的结论。无需逐行阅读采集或文件落盘代码。

## 评价状态

40题首次运行已完成，本批已标记消耗；实现、原始测试标签及首次输出未改，未自动重试失败。新增评价工具在scripts/evaluation/下，代码SHA另存执行身份，不改变Final运行实现的封存。后续不得将这40题重新称为未见测试。

## 实际检索结果：统一30题分母

| 方法 | 平均候选Recall | Recall@3 | MRR@3 | 完整证据@3 |
| --- | ---: | ---: | ---: | ---: |
| BM25，每路深度20 | 0.517 | 0.267 | 0.161 | 8/30 |
| Dense，深度20 | 0.917 | 0.536 | 0.428 | 15/30 |
| RRF，两路各20 | 0.917 | 0.486 | 0.400 | 13/30 |
| RRF＋Reranker，两路各20 | 0.917 | 0.700 | 0.672 | 20/30 |
| 两路各5＋同模型重排 | 0.669 | 0.528 | 0.567 | 14/30 |

RRF本身没有超过Dense；重排后才取得本批更高的Top-3完整命中。不能把“混合检索”当作天然更优。

| 同预算深度对照 | 两路各5 | 两路各20 |
| --- | ---: | ---: |
| 候选池完整证据 | 19/30 | 27/30 |
| 完整证据@3 | 14/30 | 20/30 |
| 最多6条/4096文档tokens的上下文完整证据 | 19/30 | 24/30 |

候选Recall是相关ID的平均召回，候选池完整率是至少命中一个充分集合，不能把0.917直接乘30说成完整题数。最终上下文按冻结标签改善7题、退步2题，Top-3改善6题、退步0题。保留全部逐题变化及缺失事实在Final_comparison_audit.json，不只报净收益。

上述全部是**原冻结标签口径**。事后审核在117806和113287发现其他表述也能支持核心事实，原锚点集合未收录；117806甚至是标注口径的退步题。因此绝对完整率和逐题变化都受标签覆盖影响，不把24/30包装成精确语义真值。原标签、summary和排名不回填；审计只是报告限制，不是新一轮未见成绩或算法收益。

## 回答、格式与语义分别看

- 40条均有生成API响应，JSON语法与AnswerDecision字段/分支校验均通过；当前主程序的字段＋引用编号联合检查通过37条。
- 3条合同拦截：139064、153955实际漏列正文提到的编号；126127则含代码下标被引用正则误识别的假阳性。全部保留raw_output和validation_error，未悄悄修正为通过。
- 30道可回答题：27条answered、3条被合同检查拦截；这不是27道事实正确。
- 5道需补信息题：4条needs_clarification、1条insufficient_evidence。后者140400实际仍索要报错和代码，提供了有效补信息方向；状态不匹配不自动等于语义澄清失败。
- 5道缺历史修复知识题均为insufficient_evidence。只能说明本批未凭这些正文生成所求修复版本，不能证明对所有无答案问题都可靠拒答。
- 另对14条风险/对照记录审核关键结论，见Final_answer_audit.json；非随机、非独立人工、非全部断言审核，不计算总体事实正确率。

126127还混淆命名Dim与Dim hints的约束能力，并错误否认线性关系；主程序即使修好下标解析，也不能把这条回答算语义正确。192126缺关键fullgraph定义却补出确定语义，属于有真实API知识但缺本轮证据的生成风险。

## 开销

顺序调用的单题完整链路（不含模型启动）P50为14.32秒、P95为50.92秒；重排阶段P50约0.99秒，改写/环境分析P50约4.92秒，生成与检查P50约8.00秒。不同题型路径不同，分阶段分位数不能直接相加；这不是网页端到端SLA或并发吞吐。

保存响应的改写输入23,783/output 2,647 tokens，回答输入136,815/output 10,420 tokens；不是账单金额，没有运行浅候选生成对照，因此不能说加深候选后回答质量或生成成本也提高/降低。

## 本轮最需要掌握的三项判断

1. **收益在哪一层。** 先看Final_comparison_audit.json：候选完整19→27、Top-3完整14→20、同预算上下文19→24。用原始排名解释证据是否新进入候选，还是已有候选被重排选中；再看2条标注退步和漏标审计，不把增加深度说成所有题都改善。
2. **检查器也可能错。** 看Final_answer_audit.json中126127的all_bracket_numbers与diagnostic_numbers_after_omitting_markdown_code，再到Final_answer_schema.py的parse_decision和Final_check_citations.py的正则。理解schema_valid这个现有标志还包含编号一致性；不是看到False就断定模型输出不是JSON。诊断剔除代码仅用于审计，没有改生产解析器。
3. **标注不完备也要保留原始成绩。** 在同一审计文件看117806/113287，再回对应Final_runs的documents。先判断正文是否支持必要事实，不能仅因ID不同判失败；本次只追加审计、不在看结果后回填标签刷分。若后续修订，必须新标签身份、保留原分数并称已用批次的重评分。

重点是上述评价和归因方法；本批具体编译器API按案例回查，不要求全部逐项背熟。当前已有可投递的主链路与算法对照，剩下主要是展示/复现材料收口和已知限制说明，不再为增加数据量或技术名词扩功能。
