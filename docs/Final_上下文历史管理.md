# 上下文历史管理：managed

已实现六个组件，并接入现有CLI和FastAPI请求参数。使用 `--context-policy managed`；旧recent/layered保持可用，`configs/Final_runtime.json`的默认recent未改变。没有覆盖原Final冻结清单或成绩。

## 六个组件在哪里

| 组件 | 代码与关键入口 | 输入→输出 |
| --- | --- | --- |
| 完整档案 | `src/devtrace/memory_store.py`：MemoryStore.begin_turn/finish_turn/turns | 原问题、回答、状态、运行路径→SQLite；不按窗口删除原文 |
| 近期窗口 | `src/devtrace/context_history.py`：ManagedContext.prepare | 当前任务的历史→受字节预算和轮次上限约束的list[dict] |
| 任务状态 | ManagedContext.accept | 已校验的task_updates、环境→带来源轮次的任务事实；新代码/目标使旧项失效 |
| 历史压缩 | prepare中的阈值分支 | 较旧原文/事实→有来源的摘录式summary，不额外调用模型 |
| 历史回查 | _select、_recall_view；MemoryStore.get_turn | 当前问题中的轮次、关键词、代码请求→当前任务的旧用户原文；过长时发摘录，完整内容仍在库中 |
| 上下文组装 | fit_rewrite、build_generation | 近期窗口、状态、摘要、回查、本轮证据→分别适配改写与生成的消息；记录实际选择与长度 |

`context_memory.py`保留为旧layered实现和历史证据ID回查组件，新策略不改变旧实验行为。

## 一次调用的数据路线

`scripts/Final_query.py --session ... --context-policy managed`
→ 读取兼容JSON会话与SQLite状态
→ begin：先把完整用户原文归档，状态pending
→ prepare：近期窗口、摘要、相关原文回查
→ `conversation.py::rewrite_question()`：沿用现有模型调用提取用户任务摘录、补全指代
→ `merge_environment()`：显式参数优先，其次当前原文提取，再继承历史
→ accept：只接收当前原话能支持的task_updates，处理任务切换
→ 原混合检索、Reranker、证据组装；旧证据回查仍需进入当前重排
→ build_generation：加入必要用户状态和历史原文，不把历史助手意见当官方证据
→ 可选Final_generate：生成、字段/编号检查
→ finish：保存完整可展示回答与状态；运行JSON保留原始模型返回和证据
→ 更新近期JSON摘录。

若规划API失败，用户原文仍在档案且记录失败状态；其他中途异常可能留下pending及每轮错误日志，pending不表示已完成问答。模型返回格式错误时仍沿用原查询回退，不能将回退记作成功改写。

## 保存在哪里，保存多少

CLI使用的会话JSON所在目录下新增 `history.sqlite3`，也可用 `--memory-db` 指定。数据库按会话绝对路径作为session_id分区，turn全局递增，task_id区分该会话内的排查任务。原文不因窗口或压缩被删除；未实现自动保留期限或用户删除接口。

表结构：

- sessions：session_id、派生状态JSON，含当前环境、任务事实、摘要、证据目录。
- turns：session_id、turn、task_id、完整query、完整assistant、status、output_path、created_at。

`--history-turns 3`仍控制兼容JSON里的近期摘录，**不再限制managed数据库历史数量**。模型窗口看新配置。旧会话首次转managed时，仅迁移JSON里还能找到的记录；有原运行路径则恢复完整文本，已被删去且无指针的历史不会凭空恢复。

网页API可传 `context_policy: "managed"`。刷新会话时，接口最多显示50轮并返回total_turns；显示分页上限不是存储上限，也不是模型窗口。当前是本地单服务会话隔离，不宣称已实现多租户鉴权、生产级并发或跨会话偏好记忆。

## 状态与遗忘规则

- 环境：保持CLI＞本轮有原文依据的提取＞本任务历史＞unknown，不由助手回复或文档推断。
- 目标/代码：接受新项时使旧同类项失效；症状、尝试和约束保留用户摘录和轮次，按上下文预算选择。
- 助手建议：完整保存在对话档案，可用于理解指代；不自动转为“用户已执行”或事实。
- 任务切换：沿用经过原文依据检查的reset_task；清空活跃旧任务状态和摘要，旧消息仍在库中，当前任务回查不越界。
- 摘要：保留原话片段和turn，不生成自由诊断总结；原话匹配不是语义正确性证明。
- 重复解释和很长的记录：可不进入本轮输入，原文仍保留。长回查的excerpt_only标记表示并未把完整原文发给模型。

## 预算怎样控制

配置：`configs/Final_context_history.json`。

| 参数 | 当前值 | 含义 |
| --- | ---: | --- |
| recent_turn_cap | 6 | 模型近期窗口的轮次上限，另受长度约束 |
| recent_budget | 2400 | 近期问答预算 |
| state_budget / summary_budget | 2200 / 1800 | 任务事实视图、旧消息摘要预算 |
| compact_threshold | 4000 | 较旧历史超过此长度时触发摘录压缩 |
| recall_limit / recall_budget | 2 / 3600 | 回查最多两轮、回查视图预算 |
| rewrite_input_budget | 14000 | 包含改写规则和当前问题的总输入预算 |
| generation_input_budget | 36000 | 生成请求消息预算，结构化规则追加后还会再检查 |
| generation_history_budget | 4800 | 生成阶段的历史信息预算 |

**这些长度单位是UTF-8字节估算，不是Qwen或BGE的精确token数。** 不依赖另一个模型的分词器冒充当前回答模型；API返回的真实input_tokens/output_tokens另记在generation.usage。它是本地可解释的保守预算，不证明请求一定符合任何服务商的最大上下文限制。

改写阶段优先移除较旧近期消息，再缩减可回查的摘要、回查视图和任务摘录；当前问题和显式环境不静默截断。生成阶段先保留本轮问题与证据，再放能装下的历史。若固定问题与证据本身超预算，明确报错，不静默删除证据后继续使用旧引用编号。

## 运行方式

首次运行：

```powershell
python -B -X utf8 scripts/Final_query.py --context-policy managed --session results/devtrace_sessions/managed_demo.json --query "我使用PyTorch 2.5.1、CUDA 12.1和Linux，memory_allocated与memory_reserved有什么区别？" --rerank --generate --output results/devtrace_queries/managed_demo_01.json
```

继续追问时，保持相同session，将query替换为追问、output换成 `managed_demo_02.json`。不要用相同output覆盖旧记录。managed会启用带原文依据的环境分析，通常有一次改写API；压缩器自身没有额外模型调用。原始回答/字段编号通过仍不保证回答事实正确。

## 本轮验证与结论

1. `tests/test_context_history.py`四项测试通过：31轮以上档案与重启回查、原话来源与环境优先级、任务/会话隔离、窗口预算及原文和证据保留。使用自动清理临时目录。
2. `scripts/evaluation/Final_context_history_eval.py`执行3个固定构造的15轮场景：旧代码、失败尝试、操作约束。recent3的目标字符串均缺失，full和managed均保留。这是输入信号保留检查，不是3道题的回答准确率。
3. 真实模型改写对照：一个旧代码场景，recent3缺少指代对象而澄清；full输入2251 tokens；初版managed输入1376 tokens，但独立问题仍有“最开始那段代码”，不能算语义成功。增加通用的具体对象保留规则后，针对性复测managed输入1448 tokens，独立问题明确包含 `total_loss += loss`。保留了失败和复测两份记录，不把这一个场景推广为整体降本。
4. 真实常驻RAG入口连续两轮完成检索、重排和API生成，环境继承正确，SQLite保存完整两轮；字段与编号检查均通过，未额外开展回答事实审核或完整网页HTTP验收。

结果目录 `results/Final_context_history_v1/`：

- replay.json：构造输入、各策略长度与关键字符串保留。
- live_rewrites.json：最初三组真实改写及原始消息/用量。
- live_rewrite_followup.json：发现未消解指代后的针对性复测。
- entry_1.json、entry_2.json：真实RAG证据、回答、context_management轨迹及API用量。
- history.sqlite3、session.json：两轮完整档案与近期兼容视图。
- delivery_identity.json：交付时源码与配置指纹；早期记录先于改写规则修正，followup为修正后，不混写实验身份。

没有证据表明已在50/100轮真实对话或独立数据集上稳定提高答案质量，也没有测得整个RAG的token降幅。默认仍recent，managed先作为可选择的新完整历史策略。

## 学习顺序与掌握标准

1. **重点理解：存储与输入分离。** 先看memory_store.py的begin_turn、finish_turn，再看prepare的recent预算。能解释“数据库有32轮、模型只看其中少量内容”，而不是把窗口裁剪等同于删除档案。
2. **需要掌握：状态有来源，回查不等于已使用。** 看accept的quote校验、事实turn和active，再对照live_rewrites与followup的standalone_query。能指出为什么有原文仍可能改写失败，为什么助手建议不能算已执行。
3. **需要掌握：长度与质量分别测。** 看context_management的recent_turns、recalled_turns、compacted_through、输入字节估算，再看generation.usage的实际tokens。不要把字节降幅称token降幅，不把字符串保留称回答正确。
4. **独立完成：** 能在配置中调整一个窗口/回查预算，并判断变化影响的是模型输入还是原文存储；能沿 `prepare→rewrite_question→accept→build_generation→finish` 定位信息在哪一步丢失。无需逐行背SQL，也无需为了回顾再运行整批模型。
