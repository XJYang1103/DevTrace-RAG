# 回答依据、拒答边界与案例整理

## 本轮做了什么

对18条已有记录做风险定向审核：14条release开发回答、2条多轮合同错误、2条长历史丢失。核对正文、实际输出和用户问题，保存11处本地原文摘录关联及输入SHA256；没有新API调用、模型推理或新测试，不改冻结结果。审核人为Codex，不是独立人工审核。

这些记录刻意覆盖风险和正例，不是随机抽样，**不能用通过条数计算总体事实正确率**。本轮产物是失败定位与可追溯依据，没有证明回答质量已提高。

## 输入、输出及调用路线

- 输入：data/reviews/pytorch_docs_quality_audit_v1.json，为本轮逐条审核判断。
- 被审核原始回答：results/pytorch_docs_release_v1/development/answers/，以及results/pytorch_docs_conversation_dev_v1/中指定策略、场景、轮次的JSON。
- 输出：results/pytorch_docs_quality_audit_v1/cases.jsonl（18条判断、原文件路径与指纹、编号与原文关联）；summary.json（审核范围与数量）；portfolio.jsonl（跨阶段案例索引）。
- 被审核的运行链路：query/rewrite → BM25、Dense、RRF → Reranker → evidence.assemble → build_messages → generate.complete_context → AnswerDecision/引用编号校验 → 运行JSON。
- 本轮离线审核只读取上述运行JSON并附审核判断，**没有再次执行运行链路**。cases.jsonl的source是追溯入口，checks.document_number对应当轮documents的1起始编号，document_id关联原片段；quote_present_whitespace_normalized只验证摘录确实存在，不自动证明语义判断正确。

## 结论：应改哪个阶段

| 发现 | 记录 | 已确认的含义 | 当前处理 |
| --- | --- | --- | --- |
| 正常有据回答 | QA-001、002 | 定义、机制和回答范围吻合 | 保留正例作对照 |
| 最终上下文缺必要事实 | QA-003至008 | 4条缺证据、1条部分事实、1条缺证据且追问夹带断言；不能一律判过度拒答 | 关联原DEV归因，不新增Prompt特判，不回填旧生成成绩 |
| 澄清/保留不确定性合理 | QA-009、010 | 不能直接确定修复或碎片化；追问方向仍有工具和版本边界 | 保留边界，不称根因已确定 |
| 缺的是历史修复知识 | QA-011 | 通用autograd资料不能证明具体修复版本 | 保留知识不足状态 |
| 拒答没推进任务 | QA-012 | 不造AMD/NVIDIA因果是对的，但泛求文档不替代具体用户信息 | 更新既有拒答问题记录，暂不堆硬编码追问 |
| 证据相关但应用前提错误 | QA-013 | is_available特例替代了模型已初始化CUDA的前提 | 记录Generation Failure，未声称修复 |
| 省略关键限制 | QA-014 | 文档含NVML失败回落等条件，回答结尾却过度保证 | 记录Generation Failure，未增加自动事实通过判断 |
| 输出合同失败 | QA-015、016 | 会话确认无引用；正文编号与列表不一致 | 保留raw与校验错误，工程问题单列 |
| 历史对象丢失 | QA-017、018 | 计数器/loss对象在窗口改写中消失，后续检索偏移 | 记录Context Failure及full/layered对照，不宣称普遍提升 |

QA-008的断言藏在missing_information中；QA-016还有把“可以释放”说成“只有该方式才释放”的语义风险。审核不应只检查answer字段，也不能认为编号修好就解决语义。

## 案例索引不是独立样本数量

portfolio.jsonl有29个失败定位条目，涉及27个不同来源问题ID：原24条按已有证据标签作机械阶段归因，加5条本轮审核定位。分布为Recall 7、Ranking 17、Context 2、Generation 2、Abstention 1。

同一个问题可在召回/排序和生成阶段各有记录，所以不能写“29个独立问题、全部人工语义审核”。QA-015、016这两条工程合同异常不充算法案例数。未找到切片边界直接破坏知识点的充分依据，不为凑六类强贴Chunk Failure。结构切片表现有升有降也不自动等于切坏了知识。

旧DEV条目是历史失败。其部分问题后来被ranked6改善，应到results/pytorch_docs_assembly_ablation_v1/ranked_vs_current_changes.jsonl核对，不能因为索引里还有它就认定当前仍失败；也不能仅检索改善就标记语义修复。

## 你需要学什么，怎样掌握

### 1. 证据支持与关键词相关不同

先在cases.jsonl找到QA-013、014，沿source打开原始回答，依次看query、documents[0].contents、generation.structured_output.answer。将用户前提、原文前提、回答前提对齐，特别核对if、may、限定操作及失败回落。原文摘录已在checks标出，无须重读完整项目。

掌握标准：能独立指出“引用文档确实存在，但为什么这句话仍没被支持”，并说明应该改生成的条件保持，而不是盲目增加候选或换Embedding。无需背CUDA所有细节。

### 2. 判断拒答是否合理，先确认模型看到了什么

对比QA-005与QA-011、012。前者有detach定义但缺storage性质；历史修复题缺知识来源；硬件排错题则需要具体用户信息。再沿linked_case查旧cases.jsonl的candidate_complete和missing_from_context，区分资料未进候选、排序/组装丢失、以及模型有充分资料仍不答。

掌握标准：能解释下一步该补知识、改检索/组装、询问用户还是改回答行为。不能只以expected_status和observed_status不一致决定失败类型。也不应把知道API名称当作有充分证据。

### 3. 格式检查与语义审核各负责什么

看QA-015、016原文件的generation.raw_output及validation_error，再看scripts/pytorch_docs_answer_schema.py的AnswerDecision.check_branch与parse/引用校验部分。它们检查字段、状态分支和编号一致性，不证明条件适用、故障根因或跨版本兼容。

掌握标准：能区分API失败、JSON错误、字段合同错误、编号错误、无据推断；不要为让格式通过而给会话确认硬加引用。无需逐行研究本轮离线文件整理代码。

### 4. 面试讲优化，要同时讲反例和代价

按组装报告→多轮报告→本报告的顺序准备：同6条/4096预算，ranked6的60/78对照原54/78；切片的固定K与相同token预算结论不同；分层状态没有实现节省；最后用QA-013说明检索完整也不能保证结论有据。

掌握标准：独立用“问题在哪一层→假设→同口径结果→代价/退步→最终取舍”讲清一项改动，不把机械指标、模型裁判或功能存在当作事实正确率。

## 下一步

已有技术主链路、检索/切片/组装与上下文对照可以组织为投递成果。接下来优先固定最终演示配置、同步运行/复现说明及简历表述，列清哪些成绩属于旧冻结方案、哪些是当前开发改进。若要给当前ranked6与可选记忆宣称新的泛化成绩，需另备未使用的来源/主题隔离数据并冻结后评价；不拿旧50题反复调参，也不为了宣传数字继续增加小实验。
