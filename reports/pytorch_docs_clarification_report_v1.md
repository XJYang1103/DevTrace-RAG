# 有针对性的澄清：本地信息检查

## 本轮完成了什么

将“缺用户排错信息”从检索与生成前提前检查。只对三类明确请求启用：内存不足或增长、权重加载失败、DataLoader异常。最多询问三个缺失项，不给根因诊断。命中时没有检索证据，也没有API调用，仍使用现有回答Schema、引用检查、输出和会话保存方式。

概念解释、修复版本或提交查询不拦截；未覆盖的问题继续交给原链路判断。这不是所有排错请求必须填完的表单，也不能证明未拦截的问题信息一定充足。

## 文件和调用路线

```text
网页 / CLI
  → scripts/pytorch_docs_query.py：参数、历史环境合并
  → src/devtrace/clarification.py：assess_clarification()
      ├─ 缺用户信息：questions + missing_slots + known_facts
      │   → pytorch_docs_answer_schema.parse_decision()
      │   → pytorch_docs_check_citations.check_citations()
      │   → --output指定的JSON、--session指定的会话JSON
      └─ 未触发：原查询改写 → FlashRAG混合检索 → Reranker
          → 证据组装 → complete_context() → 回答与检查记录
```

输入是当前问题str、显式环境dict和最多三轮用户历史list[dict]；输出是路由决策dict。`known_facts`保存识别到的值，`fact_sources`标明当前用户、历史用户或显式环境。历史助手回答不作为用户已提供信息。代码、batch size和输入形状只在明确追问语境下沿用；显式换问题时停止沿用这些历史诊断信息。已有会话环境仍遵循环境合并优先级，另一个项目的环境建议开启新会话。

本地返回与API返回有同样的`generation.structured_output`三状态结构；本地额外标注`backend=local_information_policy`、`api_calls=0`，不会伪装成模型回答或已核验根因。只提取原文明确版本，不从`+cu121`推断实际CUDA环境。

## 验证结果及边界

- 输入：`data/eval/pytorch_docs_clarification_cases_v1.jsonl`，32条助手构造的开发回归，非真实新增独立测试。其中21条预期追问，11条预期放行。
- 首次结果：`results/pytorch_docs_clarification_v1/regression.json`，24/32通过；紧邻中文的OOM被`\b`漏识别。
- 修复后：`results/pytorch_docs_clarification_v1/regression_fixed.json`，32/32通过，覆盖重复追问、历史助手信息污染、概念/知识查询绕过、已知字段和CLI优先级。
- 真实CLI两轮：`results/pytorch_docs_clarification_v1/cli_acceptance.json`；写入临时结果和会话，环境继承、字段检查、不重复询问通过，API调用0次。临时文件自动清理。没有额外启动网页服务或重跑HTTP验收。
- 旧封存测试清单未变化，也没有重跑旧测试。release_v1指标仍对应它的冻结源码；当前新增规则不计入旧指标，不能称为新的独立质量提升。

规则只识别有限的显式表达，不具备完整语义理解。复杂否定、冲突值、隐式输入形状及模糊的新话题仍是限制。32条通过只说明这些已列出的回归约束成立，不是临床式诊断能力或真实澄清准确率。

## 你需要掌握什么、怎么学

### 1. 先区分缺用户信息与缺知识证据

先看`src/devtrace/clarification.py`的`assess_clarification()`：观察`requirements`怎样按故障类别列出候选问题、怎样删除已知字段、怎样限制为最多三问。再看`pytorch_docs_answer_schema.py`的三状态约束。需要理解：本地分支只能指出明确缺少的排错输入；知识库没有修复记录时，不能让用户反复补环境来替代缺失知识。

掌握标准：能判断一个追问是在补诊断条件还是索要知识资料，能说明为什么概念解释通常不需要batch size，能修改一个缺失项且保留1至3问和已有字段跳过规则。

### 2. 状态继承必须带来源

看`clarification.py`的`facts_in_text()`、`related_history`和`fact_sources`；对照`conversation.py`的`merge_environment()`。重点追踪一个字段的三个来源：本轮CLI、本轮用户原文、历史用户。助手猜测不进入已知字段，CLI值优先于提取值；未识别不等于事实不存在。

掌握标准：能从一条输出的`clarification_policy`找出已知字段及其来源，判断重复追问属于“未识别输入”还是“错误继承”，理解换话题需要阻止旧代码和旧输入形状污染本轮。

### 3. 回归通过与效果提升是两种结论

看`regression_fixed.json`的`counts`和逐条`rows.errors/decision`，再看`cli_acceptance.json`。前者检查确定性的行为约束，后者说明正式入口确实保存结果和会话。两者都不能替代新的来源隔离真实问题评价。

掌握标准：能解释32/32为什么不能写成真实澄清准确率100%，能用首次失败与修复后的记录定位中文词边界问题，而不覆盖失败历史。

## 下一步操作

重启现有服务后，用网页发送一个缺信息排错请求，再补充第一轮询问的信息。应显示1至3个问题，下载记录中可见本地backend及0次API调用；已知项不再重复询问。补充充分后会继续原检索与生成流程，最终仍须检查证据支持。

```powershell
python -B -X utf8 scripts/serve_devtrace.py --device cpu --reranker-device cuda --port 8000
```

已有服务请先在原终端Ctrl+C；没有改模型或索引，不需要重建。回归脚本可复用，但现有结果不覆盖，重跑须用新`--output`路径。

## 原有注释需要同步理解

保留了用户原注释。`scripts/pytorch_docs_query.py`文件开头“问题→混合检索→结构化生成”需要补上前置分支：开启生成后先做本地信息检查，命中时直接澄清并保存，不进入检索。开头“各取5条”也是历史默认，当前运行配置为每路20候选，开启重排后3条种子组装最多6条。原纯检索命令仍有效；本轮规则只在`--generate`模式启用。
