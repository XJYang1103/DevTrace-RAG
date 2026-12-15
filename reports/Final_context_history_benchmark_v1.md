# 上下文管理量化对照

2026-12-15。复用现有评测入口，未修改线上上下文策略。6组构造历史，每组10或15轮，覆盖两种代码、两种失败尝试、两种操作限制。每组比较full、recent3、managed，执行18条链路、36次真实API调用，模型Qwen3.8-Flash，temperature=0。API均成功。

## 结果与含义

| 指标 | 全量历史full | 最近三轮recent3 | managed |
| --- | ---: | ---: | ---: |
| 生成输入包含目标原话 | 6/6 | 0/6 | 6/6 |
| 模型正确回忆目标原话 | 6/6 | 0/6 | 6/6 |
| 独立查询显式包含关键对象或约束 | 6/6 | 0/6 | 3/6 |
| 每题平均输入tokens（改写＋回忆回答） | 4030.7 | 1326.3 | 1896.5 |
| 每题平均输出tokens | 69.0 | 70.0 | 101.7 |
| 两次调用平均耗时/秒 | 2.80 | 3.30 | 2.48 |

managed相对full输入tokens降低52.9%，相对recent3增加43.0%。含义是以额外输入开销换回早期信息，同时比重复传全量历史更短。耗时受网络、缓存和三路并发影响，只有单次采样，不作稳定提速结论。没有按费用单价或缓存折扣计算金额。

输入包含原话只是信息可用性。回忆正确是模型实际输出的字面匹配，18条回答已对照预设原话检查。独立查询另按预设API/变量/约束片段做事后诊断，不能等同全部改写的语义正确率。

## 必须理解的边界

- 首轮任务摘录使用预设正确标注，并非模拟前10/15轮全部真实模型提取。未测自动摘录准确率及累计调用成本。
- 本轮使用真实rewrite_question、prepare、accept、fit_rewrite、build_generation及生成API，但最终生成是固定提示下的历史回忆任务。未执行官方知识库检索和故障诊断，不能称为RAG回答准确率或完整生产链路收益。
- 6组均刻意把目标放在早期，最近三轮缺失是预期结果。没有覆盖矛盾、切换任务、多目标和长代码，也不代表自然用户分布。
- 所有场景共用大量无新增事实的填充历史，场景简单，结果只适合作为构造长会话专项对照。没有统计显著性结论。
- managed有3题独立问题仍缺具体对象或约束。code_loss、code_outputs、constraint_version可回忆原话，却未明确写入查询。未为改善本轮成绩修改产品代码或重跑调优。
- 生成输入总是组织历史回忆任务，即使改写请求提出澄清也会继续；本轮18条改写均未澄清，未触发fallback。历史窗口、任务笔记、压缩和回查联合使用，未单独消融每个组件。

## 输入、调用路线和输出

`scripts/evaluation/Final_context_history_eval.py --benchmark`
→ 脚本内fixtures和`configs/Final_context_history.json`
→ 临时SQLite归档预设历史，TemporaryDirectory结束自动清理
→ 三种策略分别调用`conversation.rewrite_question()`
→ managed调用`accept()`、`build_generation()`，另外两组直接提供对应历史
→ `Final_generate.generate_answer()`生成回忆回答
→ `results/Final_context_history_benchmark_v1/`。

`manifest.json`保存预设场景、模型名、参数和执行前源码指纹。每个`场景_策略.json`保存改写输入输出、回答messages、原始响应、API实际tokens及耗时。`summary.json`保存汇总，`review.json`保存事后独立问题检查。记录中的临时数据库路径用于标识本轮临时环境，数据库已自动清理，输入内容保存在JSON中。

复现命令如下。已有目录下完成的案例直接复用，新一轮采样请使用新目录。

```powershell
python -B -X utf8 scripts/evaluation/Final_context_history_eval.py --benchmark --output-dir results/Final_context_history_benchmark_v1
```

## 需要学会的判断

1. 在`summary.json`比较full和managed的mean_input_tokens，理解52.9%针对末轮改写＋回忆回答，不是整个10/15轮累计成本。在managed与recent3之间，理解保留更多信息需要额外开销。
2. 对照`attempt_batch_recent3.json`与`attempt_batch_managed.json`的answer_messages、response.answer及tokens，区分输入缺失和模型未使用信息。掌握标准是能说明为什么保留最近三轮会忘记早期尝试结果。
3. 看`code_loss_managed.json`的rewrite.standalone_query与response.answer，再看`review.json`，理解回忆成功和独立查询明确是两项能力。不要用本轮6/6推导检索成功或诊断正确。
4. 看`manifest.json`的fixtures与scope，能主动解释预设摘录、构造数据、单次采样及没有检索带来的边界。现有对照已经完成，本轮不追加优化。
