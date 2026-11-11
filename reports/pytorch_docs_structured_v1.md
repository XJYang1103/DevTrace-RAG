# 回答状态结构化：完整证据与不足证据对照

日期：2026-11-11；审核者 Codex。两次新增真实 API 调用、一个问题的两种证据条件，属于开发案例，不是独立测试集评估。

```text
你启动 pytorch_docs_generate.py --structured
    │
    ├─ 读取 context.json，得到 messages 和 documents
    │
    ├─ 调用 answer_schema.prepare_messages(messages)
    │       └─ 给消息补充结构化输出要求
    │
    ├─ LangChain 调用模型
    │       └─ 返回 AIMessage，正文是一段 JSON 字符串
    │
    ├─ 调用 answer_schema.parse_decision(正文, 证据条数)
    │       ├─ 解析 JSON
    │       ├─ 检查类型和分支约束
    │       └─ 检查引用编号
    │
    └─ 保存 complete_answer.json 等结果文件

你另外启动 pytorch_docs_check_citations.py
    │
    └─ 读取已保存的回答 JSON，检查正文中的引用编号
```


## 改动与文件

- `scripts/pytorch_docs_answer_schema.py`：用 Pydantic 定义字段、类型、两个状态的约束，以及引用编号检查。
- `scripts/pytorch_docs_generate.py`：新增可选 `--structured`，普通模式不变，保留用户注释。模型仍经 LangChain 调用 Paratera，默认关闭追踪。
- `scripts/pytorch_docs_check_citations.py`：兼容证据不足状态没有引用的情况；字段无效仍报错。
- 输出：

    results/pytorch_docs_structured_v1/目录下：

    - 用完整3个证据结构化输出的:`complete_answer.json`

        来源：results/pytorch_docs_structured_v1/complete_answer_traced.json
       
    - 只用[3]结构化输出的:`insufficient_answer.json`
    
        来源：results/pytorch_docs_evidence_ablation_v1/context.json


本轮使用 Prompt 要求 JSON，再在本地校验；不是服务端强制 JSON Schema，也没有调用 with_structured_output。模型违反格式要求时保留 raw_output 和校验错误，不自动重试、不悄悄修正。

## 输出字段

| 字段 | 类型 | answered | insufficient_evidence |
| --- | --- | --- | --- |
| status | str，两个允许值之一 | answered | insufficient_evidence |
| answer | str | 非空、有 [n] 引用 | 严格空字符串 |
| citations | list[int] | 非空，范围有效，与正文编号一致 | 空列表 |
| missing_information | list[str] | 空列表 | 非空，只描述缺失资料主题 |

输入 messages 是 list[dict]，新增规则后送给模型；模型返回的正文仍是 str，只是内容为 JSON。`model_validate_json()` 将其解析并校验为 AnswerDecision，`model_dump()` 返回 dict，保存在 `generation.structured_output`。

`generation.raw_output` 保存模型原始 JSON 字符串；`generation.effective_messages` 保存本次实际发出的消息，原始 context.messages 保持不变；`generation.schema_valid` 仅说明字段和机械约束通过。

## 实际结果与语义审核

| 条件 | 字段校验 | 状态 | 审核 |
| --- | --- | --- | --- |
| 原始三条证据 | 通过 | answered | 核心定义有依据，未过度拒答；“释放后不会立即归还操作系统或驱动”仍过于绝对，结构化没有解决此问题 |
| 仅内存快照片段 | 通过 | insufficient_evidence | answer=""，citations=[]，只列 API 官方定义及缓存分配机制等缺失主题；本次没有像旧回答那样展开具体定义或解决方法 |

本次不足证据输出的 missing_information：

1. torch.cuda.memory_allocated() 和 torch.cuda.memory_reserved() 的官方定义及区别说明。
2. PyTorch CUDA 缓存分配器的工作原理，特别是 reserved 与 allocated 差异的解释。

相比上次普通文本回答，本条证据不足案例的输出边界得到改善；一次观察不证明普遍有效，也不能把格式通过率解释成事实正确率。缺失信息字段是否藏入无依据结论仍需语义审核。

完整证据条件仍有措辞问题，因此本轮结论不是“回答质量问题已全部解决”。

## 运行方式

```powershell
python -B -X utf8 scripts/pytorch_docs_generate.py --structured --context results/pytorch_docs_evidence_ablation_v1/context.json --output results/pytorch_docs_structured_v1/insufficient_answer_v2.json
```

这会再次调用 API。已有本轮结果，学习时直接打开结果，不必重复执行。若生成文件已存在，需要新输出名。生成过程若格式无效，文件仍保存原始输出并以失败状态退出。

离线查看不足状态的引用检查，无 API 调用、不写文件：

```powershell
python -B -X utf8 scripts/pytorch_docs_check_citations.py --answer results/pytorch_docs_structured_v1/insufficient_answer.json
```

## 学习门槛

- 重点理解：Schema 定义数据结构和分支约束，不证明证据是否充分或回答是否正确。
- 需要掌握：区分原始 JSON 字符串、解析后的 dict、Pydantic 对象；沿 status 决定显示答案还是显示缺失资料。
- 独立完成：能用 if 判断两个状态并取出相应字段。暂不要求默写 Pydantic 校验器或读取整套框架源码。

后续接入统一查询入口时，可按此状态分支展示；版本判断、多轮澄清、更多不足证据样例仍需要继续实现和验证。
