# 多轮分层上下文开发对照

20个已有来源问题派生的构造场景，共102个用户轮次，其中6个10轮、14个3轮。不是新增独立测试、真实用户对话或已复现故障。
本轮完成任务状态、证据ID目录、按允许ID取原文、按轮次回查用户原话、会话保存与四种上下文对照。默认策略是否切换需看效果与成本，不因功能已实现就强行启用。

## 输入、调用与输出

- configs/pytorch_docs_conversation_v1.json＋data/eval/pytorch_docs_conversation_dev_v1.jsonl → scripts/pytorch_docs_evaluate_conversation.py → results/pytorch_docs_conversation_dev_v1/。
- 原100道开发题提供来源和标准证据；实际模型只接收本轮问题、历史/状态/环境，不接收目标题ID、gold标签或预期环境。
- 生产入口：pytorch_docs_query.py --context-policy layered → conversation.rewrite_question() → context_memory.recall() → 原混合检索/重排/ranked6 → build_messages()/生成 → update_memory()/save_session()。
- summary.json看汇总，episode_results.jsonl看各场景成本与结果，paired_cases.jsonl按场景比四组；policy/episode/轮次.json保存实际Prompt、用量、查询、证据与任务状态。

## 设计及公平性

full使用完整历史；window只用最近3轮；layered使用最近3轮加有限用户摘录、环境与证据目录；current只用本轮原话、不额外调用改写API。前三组都有环境继承，不能把所有收益归为新环境提取。
历史回复固定：首轮复用已有回答摘录，之后使用构造确认消息；各方案看到相同历史回复，不用本轮实时生成结果改变下一轮条件。这是固定回放，不是自由对话实测。
任务摘要为有原文来源的摘录式状态，随现有改写调用提取，未额外调用自由摘要模型。完整代码留在运行记录；有需要时按记录轮次查回。只有目录内chunk ID可回查；旧证据仍经过本轮重排，不保证直接选中。长期偏好记忆没有实现。
当前三种理解方案的输入长度自然不同，这是成本对照的变量；语料、模型、候选深度、重排、6条/4096文档token预算保持一致。

## 20场景最终轮效果

| 策略 | 完成场景 | 完整标签证据 | 完整事实原文 |
| --- | ---: | ---: | ---: |
| current | 20 | 0.300 | 0.300 |
| full | 20 | 0.700 | 0.650 |
| window | 20 | 0.600 | 0.550 |
| layered | 20 | 0.650 | 0.600 |

完整标签证据依赖原sufficient_evidence_sets；完整事实原文检查冻结必要引用是否出现在最终文档，非穷尽语义支持，也不是答案正确率。
环境评价发现设计冲突：大部分场景在用户环境句中写了“仅为构造场景”，而提取规则要求不把假设当实际环境。模型保留unknown也有合理性。因此summary.json的environment_correct只是原字面预设匹配率，本报告不将其作为正确率或方案收益。后续新数据应把构造属性放在元数据而非业务文本；本轮保留原数据，不事后悄改输入抬分。

## 改写/状态管理成本

| 策略 | 输入tokens | 输出tokens | 请求回查轮次 | 改写澄清次数 |
| --- | ---: | ---: | ---: | ---: |
| current | 0 | 0 | 0 | 0 |
| full | 86237 | 8150 | 0 | 0 |
| window | 73958 | 8149 | 0 | 9 |
| layered | 152961 | 17879 | 36 | 0 |

这是正常完成回放的实际API usage；不是全部RAG生成成本。current没有改写调用，所以输入为0不表示整个查询免费。模型本地推理与API token分别看；共享GPU步骤串行、请求I/O并发，单场景seconds含排队，不是生产响应SLA。

## 一个10轮场景的含生成成本回放

| 策略 | 改写＋生成输入tokens | 改写＋生成输出tokens | 实际生成调用 | 生成字段合法 |
| --- | ---: | ---: | ---: | ---: |
| full | 45742 | 4057 | 10 | 10 |
| layered | 55077 | 5707 | 10 | 9 |
| window | 33862 | 3159 | 8 | 7 |

仅conversation-01有实际生成回放，不能推广成20场景或所有10轮会话的端到端节省；其余生成阶段未运行。字段合法不等于引用正文支持结论。

## 真实失败与修复

初跑留下21条错误记录，最终仍缺0个场景/策略结果；辅助环境提取曾抄回历史值，缺本轮原文时旧校验直接终止。现改为跳过该可选更新并记录原因，保留已有环境，继续检索，不编造值。当前记录中有29条被跳过的字段更新，见ignored_environment_updates.jsonl。
续跑只复用已成功落盘轮次并补缺失部分，原error文件保留。首次本地校验失败前已调用API，但当时未保存其usage，故上表是正常回放用量，不含未落盘失败尝试，不能当作供应商完整账单；后续调用先留rewrite_attempts日志。
环境提取忽略不合法字段并不证明改写其他语义都正确；句义/指代仍需按paired_cases逐题分析。模型返回非对象或字段不合法时，记录原始输出与validation_error，使用当前原问题继续检索；这是明确降级，不是改写成功，rewrite_fallbacks单独统计。

## 你需要学什么、怎样掌握

1. 看context_memory.py的update_memory()：找facts中的quote/turn和records/evidence_catalog；对照某轮JSON的query验证出处。掌握到能区别用户事实、助手建议、摘要和原始证据，不把未执行建议记成成功操作。
2. 看recall()及查询入口的recalled_documents/recalled_turns：ID先来自历史目录，原文从现有语料/运行记录读取，回查证据进入本轮重排；用户原话只说明条件，不算官方知识。掌握到能追踪一个ID/代码片段从存储到生成输入。
3. 看paired_cases.jsonl，同一场景比full/window/layered的最终证据和成本，再看相应最后一轮JSON的rewrite.standalone_query。判断是历史被丢弃、旧主题污染、状态未提取还是本来就召回不到，不能只见成本低就判更好。
4. 看summary.json的policies与ten_turn_generation_replay：分别算输入、输出和额外调用；先确认是否保住证据/环境，再谈节省比例。能解释为什么只测改写不能声称整个RAG省同样比例，为什么本轮不能代表独立测试，即达标。

## 当前使用

CLI可用 --context-policy layered --session指定会话 --extract-environment --rerank --generate；API可传context_policy=layered，网页未新增控件，默认仍由运行配置决定。旧服务需要重启加载代码。没有建立新索引、没有改动旧封存结果。

## 本轮取舍与入口验收

默认保留recent，layered作为可选原型。20场景最终轮完整标签证据为full 14/20、window 12/20、layered 13/20；不能据1题差异宣称稳定提升。分层改写输入152,961 tokens，高于完整历史86,237；目录、状态及更复杂的输出合同增加了开销，并未实现降本。

conversation-01中完整历史和分层均保住最终证据，最近三轮丢失；但分层的改写＋生成输入55,077 tokens，高于完整历史45,742，约增加20.4%。最近三轮只有8次生成，不能把其较低用量当作完成同样任务的节省。该例仅是一个固定历史回放。

真实查询入口两轮CLI验收见results/pytorch_docs_conversation_dev_v1/entry_acceptance.json：状态保存、环境继承、按历史ID回查、重排后生成成功，字段校验通过。临时会话和运行文件自动清理；非HTTP验收，也不代表生成结论已逐条语义审核。

掌握重点：先能沿update_memory→recall→重排→生成追踪一条历史信息，再读成本表解释复杂状态为何可能更贵。下一步优先补回答支持性与拒答边界的分层审核，不继续为了漂亮数字堆记忆规则。
