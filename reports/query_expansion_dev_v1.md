# 查询扩展：Multi-Query、RAG-Fusion、条件 Step-Back

**结论：已接入实验分支并完成开发集对照；默认保持关闭。** 多查询扩大了正确证据覆盖，但最终上下文没有改善，不能写成整体效果提升。没有修改原 Final 配置、索引、标签或封存成绩。

## 本轮做了什么

沿用 `../rag-from-scratch/rag_from_scratch_5_to_9.ipynb` 的查询生成、`get_unique_union()`、`reciprocal_rank_fusion()`、`FewShotChatMessagePromptTemplate`。教程 Notebook 未修改。

- 原查询＋两个不同问法，查询计划通过已有 `prompt | llm` 和 `StrOutputParser()` 获取。为了同一次调用同时保存意图、改写与后退问题，输出从逐行字符串改成 JSON。
- 去重使用项目已有 chunk ID；并集交替取各查询的结果，避免原查询先填满全部预算。
- RRF 融合不同查询的排名，名次从 1 开始、常数 60，与项目现有约定一致；教程原函数从 0 开始，不能直接混用数值。
- Step-Back 保留原查询。`stepback_routed` 只在模型将主要诉求判断为原理解释时增加背景查询；`stepback_all` 仅作对照。具体修复、找错误行、版本命令不应因为含“为什么”就归入原理题。
- 所有候选继续用**原独立问题**重排，回答仍针对原用户问题，避免回答成后退问题。

## 输入、调用路线与输出

开发评测入口：`scripts/evaluation/query_expansion_evaluate.py`。

`configs/query_expansion_dev_v1.json`
→ 读取 `data/eval/pytorch_docs_eval_dev_v4.jsonl`
→ `src/devtrace/retrieval/query_expansion.py::make_query_plan()` 调用既有生成组件，保存查询计划
→ `ResidentRetriever` 加载 `indexes/pytorch_docs_v4/` 和现有 BGE-M3/Reranker
→ 每个查询分别执行 FlashRAG BM25＋Dense＋路由 RRF
→ `merge_query_results()` 跨查询去重或 RRF，最多 40 条候选
→ 原独立问题与候选组成文本对，调用本地 Reranker
→ 现有 `EvidenceAssembler` 按重排顺序取最多 6 条、4096 文档 tokens
→ 计算指标。

统一 CLI：`scripts/Final_query.py --query-expansion ...` 走同一查询扩展与融合组件，再接原来的生成、编号检查、输出保存。默认 `off`；本轮未接新的网页开关，也未做 HTTP 验收。

产物统一放在 `results/query_expansion_dev_v1/`：

| 文件 | 看什么 |
| --- | --- |
| `manifest.json` | 数据、组件、参数指纹及规划模型；不含密钥 |
| `plans.jsonl` | 原问题、两个改写、Step-Back、意图、原始返回、用量、错误 |
| `cases.jsonl` | 各查询及两路候选、各策略重排顺序、最终证据 ID、组装记录与逐题指标 |
| `summary.json` | 七组同批开发对照；只比较此文件内同口径结果 |
| `cache_provenance.json` | API 中断后复用 69 个成功计划的来源；提示词未变化 |
| `entry_acceptance.json` | 一次真实 CLI 检索→重排→结构化生成记录 |

## 结果与公平比较

100 道开发题规划查询，78 道有标准证据参与检索计分，22 道不计算 Recall。没有读取或重新选择已使用的旧测试集、Final 40 题。

下表“候选齐全”指候选集合包含至少一组充分证据；不是平均 Recall。“上下文齐全”指最后实际给模型的正文中包含至少一组充分证据；不是回答正确率。

| 策略 | 平均检索查询数 | 平均重排候选数 | 候选齐全 | Top-3 齐全 | 上下文齐全 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原方案 `off` | 1.00 | 30.4 | 71/78 | 52/78 | 60/78 |
| 单查询每路60 `single_wide` | 1.00 | 40.0 | 74/78 | 52/78 | 59/78 |
| 多查询交替去重 `multi_union` | 3.00 | 40.0 | 74/78 | 51/78 | 58/78 |
| 多查询 RRF `multi_rrf` | 3.00 | 40.0 | 75/78 | 50/78 | 58/78 |
| 全部 Step-Back `stepback_all` | 2.00 | 39.9 | 70/78 | 51/78 | 58/78 |
| 条件 Step-Back `stepback_routed` | 1.63 | 35.9 | 70/78 | 52/78 | 60/78 |
| 多查询 RRF＋条件 Step-Back | 3.63 | 40.0 | 75/78 | 51/78 | 58/78 |

平均候选 Recall：原方案 0.937，多查询 RRF 0.971；最终上下文反而少命中 2 题。条件 Step-Back 与原方案逐题上下文命中一致，没有证明收益。

控制方式：

- 各方案重排上限相同，都是 40；实际条数会因去重不同而变化，不能说计算量完全一致。
- 最终均采用 ranked6、最多 6 条和 4096 文档 tokens；没有靠放宽上下文预算抬分。
- 去重与 RRF 使用同一批改写、相同查询结果；不会因为重新调用模型得到不同改写而混淆比较。
- 三查询每路20，共有120个原始命中槽位；单查询每路60也有120个。该控制只匹配槽位，不代表编码次数、延迟或 API 成本相同。
- 共享同一个 `(原问题, chunk)` 的 CrossEncoder 分数，减少重复计算；实验批次耗时不是每种方法的线上延迟。

已保存100个计划的返回用量合计52,772 tokens；初次批处理中断后未保存的在途请求不在此数，不能用它推算精确账单。条件路由仍需一次规划 API，节省的是非原理题的额外检索，不是免除规划调用。

## 失败归因与取舍

`cuda-memory-dev-forum19615`：关于 `eval()` 与 `no_grad()` 的标准补充证据在原方案重排第6名，扩展后第8名，未进入最多6条上下文。标准证据仍在候选池，是候选竞争后的排序/选择问题，不是召回完全失败。

`pytorch-docs-issue-109856-q01`：确定性算法性能警告的证据由第4名变第7名，扩展带来的其他相关片段占据了上下文。不能因为新增材料同属“确定性”主题，就视为它们足以替代该题的关键结论。

`pytorch-docs-issue-121631-q01`：规划的第二个改写漏掉 `transformers 4.38.2`，说明提示词要求保留约束并不构成保证。原查询保留；这题不参与检索计分，不把它的风险隐藏在78题平均分里。

API 中断：初版批处理遇到一次连接/超时错误后整体退出。已改成规划失败保留原因并退回原查询；不自动重试。通过异常注入验证此分支，正常API续跑完成。没有为超时增加新的演示脚本。

**本轮选择：保留这些可选方法用于实验和面试讲解，不替换 Final 默认方案。** 扩展收益尚未通过新的独立测试或生成质量评价证明；本轮不继续针对开发题调提示词或参数刷分。

## 应该学什么、看哪些代码

1. **分清两层融合。** 看 `Final_query.py` 的 `search_queries` 和 `merge_query_results()`：输入 `list[str]`，FlashRAG 输出每查询一组 `list[dict]`；先合并同一查询的 BM25/Dense，再合并不同查询的排名。掌握标准：能指出路由 RRF 与 RAG-Fusion 各自融合的对象。
2. **理解查询规划与路由。** 看 `make_query_plan()`、`select_queries()`：前者返回带原始输出的 `dict`，后者返回去重后的 `list[str]`。条件模式最多2个查询，多查询最多3个，组合最多4个；原查询不删除。掌握标准：能解释 Step-Back 为什么只补背景、不能替代具体问题，以及失败为什么能退回原检索。
3. **会按阶段解释实验。** 在 `cases.jsonl` 搜索上述两个退步题，对照 `methods.off` 与 `methods.multi_rrf` 的 `candidates`、`final_context_ids` 和 `assembly`。掌握标准：能用候选是否存在、重排名次、最终是否选中说明原因；不能把 Recall 上升写成最终质量上升。
4. **会说明代价。** 看 `summary.json` 的 `mean_retrieval_queries`、`mean_reranker_pairs`，以及 `entry_acceptance.json` 的 `stage_timings_seconds`。掌握标准：能说明查询扩展多一次规划 API、多次检索，且上限相同不代表实际成本相同。无需逐行学习评测脚本的缓存与写文件代码。

## 下一次操作

在项目根目录运行一次新的查询记录（已有输出不覆盖）：

```powershell
python -B -X utf8 scripts/Final_query.py --device cpu --reranker-device cuda --rerank --query-expansion multi_rrf_stepback --generate --query "Why can reserved GPU memory exceed allocated memory in PyTorch?" --output results/query_expansion_dev_v1/my_query.json
```

看输出记录的 `retrieval_trace.queries`、`retrieval_trace.query_expansion.intent`、`reranking` 和 `assembly`。验收标准是查询流向可解释、原问题保留、候选不超过40、上下文不超过6条和4096文档tokens；生成字段或编号通过仍不等于事实正确。
