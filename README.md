# DevTrace-RAG

面向 PyTorch、CUDA 问题排查的上下文感知、证据可追溯 RAG 系统

**正式版本入口：**[Final项目指南](docs/Final_项目指南.md)。在现有仓库运行`python -B -X utf8 scripts/Final_serve.py`，默认CPU Embedding＋CUDA重排；配置使用`configs/Final_runtime.json`和`Final_models.json`。查询、生成、回答合同及编号检查的正式脚本已统一更名为Final前缀；底层src和既有索引保留原结构。旧报告中的命令属于历史记录，请按新指南启动。

**冻结产物：**`results/Final_freeze_manifest_v1.json`、`Final_source_snapshot_v1.zip`和`Final_acceptance_v1.json`；核对用`python -B -X utf8 scripts/Final_freeze.py --check`。实现清单和指南保留封存时状态，后续测试进度追加记录，不回填旧release_v1成绩。

**Final首次专项评价已完成：**40个不同新来源，30道有标准证据、5道补信息、5道知识缺口，含3道构造多轮；运行前冻结，现已消耗。同预算每路5→20，完整@3为14/30→20/30，上下文为19/30→24/30。均为冻结标签口径，等价证据漏标、代码下标误判另有审计，不是回答准确率。原2451条语料、索引和Final实现不变。看[Final专项评价报告](reports/Final_test_v1.md)、`data/eval/Final_test_freeze_v1.json`和`results/Final_test_v1/Final_summary.json`。

多轮开发进展：已接入用户事实摘录、证据ID目录及原文回查。新版网页默认managed完整归档、预算窗口、摘录压缩与回查，侧栏显示实际状态，高级设置可选择已有查询扩展和证据名次融合；CLI仍沿用recent默认，旧冻结结果保持原样。早期20组构造场景（102用户轮次）的layered对照未体现降本，见[多轮上下文报告](reports/pytorch_docs_conversation_v1.md)。后续managed专项的范围与限制见[上下文管理量化对照](reports/Final_context_history_benchmark_v1.md)，不将构造回忆测试称为独立故障诊断准确率。

## 目标

搭建一套稳定的技术排错 RAG 系统，服务于 PyTorch 和 CUDA 开发者。

## 11 月阶段目标

- 构建技术文档语料库
- 搭建初始评测数据集
- 复现 BM25 检索
- 复现稠密检索（Dense retrieval）
- 评测 Recall@K 指标
- 分析检索失败案例

## 框架

FlashRAG

## 当前可用入口

回答质量与案例整理：已对18条既有开发/多轮记录作风险定向审核，区分缺证据、合理拒答、无效追问、适用条件过强与合同错误；没有新增模型调用或宣称准确率提升。原文关联、案例与学习路线见[质量审核报告](reports/pytorch_docs_quality_audit_v1.md)。索引29条涉及27个问题ID，包含历史机械归因，不等于29个独立语义审核。

算法补强进度：已整理24个开发检索失败，完成同源固定/结构切片的独立索引及四路开发对照，并完成五种证据组装消融。当前保留旧网页索引，默认组装改为ranked6：同候选、最多6条/4096tokens下，开发集完整证据由54/78到60/78，逐题7改善、1退步；不是新独立测试或回答正确率。新切片指标有收益也有退步，不切换网页。结果、标注修正与学习入口见[切片对照和组装消融](reports/pytorch_docs_chunking_comparison_v1.md)。

当前已撤掉缺排错字段就停止的本地拦截：先检索证据，能够提供有据的解释或初步排查时先回答，可附1至2个必要追问；只有问题含义不清时才先澄清，知识库缺证据时明确说明。环境提取和会话继承继续使用，网页和CLI均可展示“回答＋追问”。这属于release_v1之后的改动，不回填旧封存结果。后续重点是切片、召回和排序对照，而非产品细节打磨。

第一版已完成开发改进与首次封存验收，入口统一看 [交付与复现指南](docs/pytorch_docs_release_guide_v1.md) 和 [正式验收报告](reports/pytorch_docs_release_report_v1.md)。网页与CLI使用v4知识库（2,451条），默认每路20候选；开启重排后以3条种子组装最多6条、4096文档tokens。配置在 `configs/Final_runtime.json`；旧服务需重启。

35道有证据的封存题上，候选召回从0.800到0.929，完整证据@3从0.600到0.657；最多6条最终上下文为27/35。全部50题完成生成与辅助裁判，字段和编号50/50通过；这不是50/50事实正确。辅助裁判有6条合同冲突，正式统计读 `results/pytorch_docs_release_v1/summary.json` 和 `test/verified_summary.json`，不要用原始裁判自身verdict混算回答支持率。

50题及其旧测试子集均已标记已使用；不再用于未见调参。仍有澄清质量、跨版本推断和无据补充限制。已整理冻结源码、环境依赖、实际HTTP验收、演示顺序和限定口径的简历表述。

### 数据与独立评价

最新批量采集为 v4：2,451 条机器检查通过的官方片段、388 个原始 Issue 候选；已从该池审核采用84个来源，另外304个尚未晋升为评价题。v4 索引已保存至 `indexes/pytorch_docs_v4/`；来源与审核门槛见 [v4 批量采集说明](reports/pytorch_docs_collection_report_v4.md)。

最新审核后的评价数据为 v4：100 道开发题、50 道来源/主题隔离测试题，绑定2,451条语料。开发集78道可计检索指标、22道需追问或缺证据；测试已在release_v1中完成，35道计检索指标、15道评价澄清/知识缺口。旧测试题包含在新测试快照中，已一并标记消费，不能视作多套独立测试。

已完成 v4 开发集的 BM25、Dense、RRF、RRF＋Reranker 四路对照，指标、失败阶段及学习入口统一看 [v4 四路检索报告](reports/pytorch_docs_rerank_report_v4.md)。这不是生成质量或独立测试结论。历史 v2 结果保留追溯，数据和标签不同，不能直接对比平均分宣称算法提升。问题记录见 [Bad case.md](<Bad case.md>)。网页服务现默认使用 v4 索引。

```powershell
python -B -X utf8 scripts/run_retrieval_comparison.py --config configs/pytorch_docs_retrieval_config_v4.json --device cuda
python -B -X utf8 scripts/run_retrieval_comparison.py --config configs/pytorch_docs_rerank_config_v4.json --device cuda
```

以上两条命令先建索引和三路对照，再复用候选进行重排；本轮均已成功运行，产物存在时拒绝覆盖。直接查看 `results/pytorch_docs_rerank_dev_v4/` 的四路结果。配置采用 GPU FP16、小批量与本进程显存限额；Embedding 上限1024，重排问题和正文合并上限1536，均检查实际长度。`configs/pytorch_docs_data_v4.json` 仅将开发题列入评价输入，保留测试另存，不能拿来调参。

### 回答开发评价

```powershell
python -B -X utf8 scripts/pytorch_docs_evaluate_answers.py --config configs/pytorch_docs_answer_eval_config_v4.json
```

复用v4保存的RRF＋Reranker Top-3，不加载本地模型、不重建索引；只将问题和选中证据交给现有生成API，不将标准答案标签放入Prompt。逐题保存至 `results/pytorch_docs_answer_dev_v4/answers/`，相同输入和配置可以续跑，已生成回答不重复调用。API失败时保留记录并停止，排除原因后才显式使用 `--retry-failed`；格式失败保留原输出，不自动重试或修正。LangSmith关闭。

机器检查与助手审核分开保存：`summary.json` 为生成时机器汇总，`review_queue.jsonl` 为机器检查队列，`semantic_reviews.jsonl` 为后续逐条助手审核，`review_summary.json` 为后续审核计数。本轮100道真实API调用已完成，98条字段及编号校验通过；另核对10条内容与2条格式失败，不是全量语义验收。阅读入口与结论边界见 [v4回答评价报告](reports/pytorch_docs_answer_report_v4.md)。Schema和引用编号合法不能当作事实正确；风险抽查也不能当作总体正确率。测试集不参与本入口。

上述v4回答结果属于旧两状态输出约定，保留为历史基线。当前生成代码已升级三状态和JSON Object模式；原批量命令不能用来覆盖或混合续跑旧结果，输入/代码指纹不一致时会拒绝续跑。该v4批次未回写，新输出约定的完整评价另存在v5目录。

三状态策略的完整开发评价已另存为v5：仍使用v4的100道题与完全相同的证据正文，98条格式通过；9道需澄清题中6道进入澄清分支。已另审核12条内容与2条格式问题，不能据此给出总体正确率，结论与学习方法见 [v5回答评价报告](reports/pytorch_docs_answer_report_v5.md)。v5是回答策略/结果版本，不是新一批数据。批量入口现在支持最多4路有界并发、失败停止提交及逐题续跑。

v5批次后已移除Prompt中的完整Schema，两条真实失败记录的定向回归通过，另存`results/pytorch_docs_answer_contract_fix/`；旧批次分数仍保留98/100。它们是历史开发记录，当前完整验收见release_v1；不能把消费过的测试重新当作未见题。

### 常驻聊天页面与 API

```powershell
conda activate devtrace-rag_312
python -B -X utf8 scripts/Final_serve.py --device cpu --reranker-device cuda --port 8000
```

等待终端出现 `Application startup complete`，打开 `http://127.0.0.1:8000`。检索索引、BGE-M3 和已下载的 Reranker 在服务启动时加载一次；连续请求复用。默认单进程串行处理、仅监听本机。终端 Ctrl+C 停止服务并清理临时索引副本。当前开发环境已安装服务依赖；新环境使用 `python -m pip install -r requirements-service.txt`。

输入：网页问题、可选环境字段、重排/环境提取选项。接口为 `POST /api/query`；`GET /health` 查看就绪状态；`/docs` 提供接口文档。示例请求：

```json
{"query":"memory_allocated() 与 memory_reserved() 有什么区别？","session_id":"my-issue","rerank":false,"extract_environment":true,"generate":true,"trace":false}
```

输出：`results/devtrace_service/runs/<run_id>.json` 保存每轮完整结果；`results/devtrace_service/sessions/<session_id>.json` 保存有限历史和环境。相同 session_id 继续追问，新 ID 开新会话；前端自动维护 ID，刷新后恢复最近会话摘录。页面展示回答、可展开的本轮正文与来源、版本差异和运行记录下载。正式默认开启重排，仍可关闭作对照；LangSmith默认关闭，环境提取和多轮改写会增加API调用。

调用路线：`Final_serve.py` → `server.py` → 常驻 `ResidentRetriever` → 复用 `pytorch_docs_query.main(argv, resident)` → 原有改写/检索/重排/生成/检查 → 保存记录并返回页面。不是在网页端启动新的 Python 子进程。[FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/) 管理启动加载与退出释放。

阅读重点：`src/devtrace/server.py` 的 `lifespan()`、`query()`；`src/devtrace/retrieval/runtime.py` 的模型加载和 `prepare()`。原命令行入口仍可用，每次独立启动仍需加载模型。

2026-11-12 验证：HTTP 两轮流程、真实本地检索/重排模型复用、环境继承、字段与引用检查、会话恢复及记录下载已通过；网页 JavaScript 语法已检查。最初真实生成接口返回 HTTP 401，HTTP 两轮联调因此使用模拟外部响应。用户更换密钥后，已通过一次最小真实生成请求确认认证恢复（Qwen3.8-Flash，finish_reason=stop）；这不等同完整网页两轮真实回答验收。密钥会在调用时重新读取，无需为修改密钥重载本地模型。模型路径或权重改变则应重启服务。

暂时没有有效生成密钥时，页面先“开始新问题”，关闭“从原话提取环境”和“生成回答”，可只查看本地检索证据；已有历史的追问仍需要改写 API。当前没有对外部署或多用户鉴权，运行地址仅为本机。

在 `devtrace-rag_312` 环境运行，`.env` 配置 Paratera Chat API，复用本地 BGE-M3 与现有混合索引：

本地模型位置统一配置在 `configs/Final_models.json`：当前 BGE-M3 为 `D:/devtrace_RAG_model/embedding_models/bge-m3`，Reranker 为 `D:/devtrace_RAG_model/bge-reranker-v2-m3`。移动相同模型目录后修改此配置即可，不必重建索引。命令行 `--model-path` 可覆盖 Embedding 路径，`--reranker-path` 可覆盖重排路径。历史索引元数据和实验配置保留当时的路径，不用于覆盖当前入口的本地配置；换用不同 Embedding 模型时应重建索引，不能仅修改路径。

```powershell
python -B -X utf8 scripts/Final_query.py --device cuda --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference.json
```

输入：问题 + `configs/Final_runtime.json`选定的v4索引 + 本地 API 配置。输出：`results/devtrace_queries/memory_difference.json`，包含证据、结构化回答、用量与引用编号检查；已有文件不覆盖。

调用路线：`Final_query.py` 检索 → `pytorch_docs_generate.complete_context()` → `Final_answer_schema.py` 规则与字段校验 → `pytorch_docs_check_citations.check_citations()` → 保存完整记录。例：`generation.structured_output.status=answered` 时展示正文；`insufficient_evidence` 时展示缺失资料。

不加 `--generate` 不生成最终回答；有会话历史或加 `--extract-environment` 时，上下文分析仍需 API。`--trace` 可选，仅追踪最终回答的生成链，不包含之前的检索或上下文分析。默认关闭追踪。API 失败时指定输出路径可保留已检索证据，供单独生成脚本继续使用。编号和格式检查不能代替事实或证据审核；真实兼容性判定、独立测试集和生产部署仍待完善。

### 多轮会话

同一问题连续排查时，使用相同 `--session` 文件；各轮 `--output` 仍使用新路径。

```powershell
python -B -X utf8 scripts/Final_query.py --device cuda --rerank --generate --session results/devtrace_sessions/memory.json --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_turn1.json
python -B -X utf8 scripts/Final_query.py --device cuda --rerank --generate --session results/devtrace_sessions/memory.json --query "那 empty_cache() 能把它们都释放掉吗？" --output results/devtrace_queries/memory_turn2.json
```

第一轮可加真实的环境参数；第二轮不重复填写，继承已有值。当前 CLI 显式提供的字段覆盖旧值，显式传 `unknown` 可清除某一字段。换排查对象时使用新的 session 文件，避免继承旧环境。默认不从自然语言提取环境；需要时加 `--extract-environment`。

输入：当前问题、会话 JSON、现有索引与模型。路线：`Final_query.py` → `src/devtrace/conversation.py` 读取环境与近期对话 → 有历史时调用已有生成 API 改写独立查询 → 原有检索、重排、带版本提示的生成 → 每轮结果 JSON + 更新会话 JSON。

结果保留 `query`（原始追问）、`retrieval_query`（实际检索问题）、`conversation.query_rewrite`（改写及用量）、`user_environment`。如追问中的“它们”被补全为 allocated/reserved，改写只明确问题，不应提前给出能否释放的结论。语义正确性仍需审核。

默认最多保留最近 3 轮，可用 `--history-turns 1` 至 `5` 调整；每轮问题最多保留 1600 字符、历史回答最多 2400 字符，截取标志记录在会话中。完整内容仍在每轮输出文件。历史回答只帮助理解指代，不是本轮证据；最终引用只指向本轮 documents。

第一轮正常只调用一次回答 API；有历史时多一次改写 API（即使不加 --generate，追问改写也需要 API）。指代不明确时返回 needs_clarification，保存澄清内容，不勉强检索或给出答案。改写失败时停止、不自动重试，原会话不变；后续生成或校验失败保存当轮记录但不追加会话。会话文件会有意更新，普通输出文件不覆盖；不要并行写同一个会话。当前仍是每轮启动一次命令，模型会重新加载，不是常驻聊天服务。

阅读重点：`conversation.py` 的 `merge_environment()` 与 `rewrite_question()`，以及入口中的 `retrieval_query`。

### 从问题中提取显式环境

```powershell
python -B -X utf8 scripts/Final_query.py --device cuda --rerank --generate --extract-environment --session results/devtrace_sessions/new_issue.json --query "我使用 PyTorch 2.7.1+cu118，系统是 Windows。memory_allocated() 与 memory_reserved() 有什么区别？" --output results/devtrace_queries/environment_from_message.json
```

以上版本仅为输入示例，应替换成真实环境。输入是用户当前原话，环境提取与查询改写共用一次 API 分析：`rewrite_question()` → 附原文的 environment_updates → 本地检查原文与提取值确实存在 → `merge_environment()` → 版本提示与生成 → 当轮结果及会话文件。

优先级：当前 CLI 参数 > 当前问题提取值 > 会话旧值 > unknown。`user_environment.field_sources` 记录 current_cli / current_message / session / unknown；`field_evidence` 保存提取依据。例：PyTorch 值为 2.7.1+cu118，依据可为“PyTorch 2.7.1+cu118”；不据此推断 CUDA=11.8。没有提及的字段不更新。不把本机环境当用户环境。

新会话开启提取时增加一次分析调用；已有历史时复用原本的改写调用，不再额外增加。分析输出字段有原文不代表语义必然正确（仍可能标错字段或误读否定），格式检查不替代语义审核。自然语言冲突不应猜测，Prompt 要求先澄清；CLI 与提取冲突时程序明确优先 CLI 并提示。仅接收本轮原文，历史回答不能作为提取依据。

阅读重点：`conversation.py` 的 EnvironmentObservation、`rewrite_question()` 末尾的原文检查、`merge_environment()` 新增 extracted 分支。

### 用户环境与文档版本提示

可在原命令中追加 `--pytorch-version`、`--cuda-version`、`--target-os`、`--target-gpu`，描述用户待排查的环境。以下 2.5.1 / 12.1 / Linux 只是命令示例，应替换为真实环境：

```powershell
python -B -X utf8 scripts/Final_query.py --device cuda --rerank --generate --pytorch-version "2.5.1" --cuda-version "12.1" --target-os "Linux" --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference_with_environment.json
```

输入：问题、显式环境字段、现有索引和模型。输出仍为同一份运行 JSON，新增 `user_environment` 和 `version_check`。未提供的字段为 unknown，程序不会将本机 GPU 或 PyTorch 当作故障环境。`--device cuda` 只选择本助手的计算设备；`--target-gpu` 描述故障发生的 GPU。

调用路线：CLI 环境 → 混合检索与可选重排 → `assess_environment()` 对照文档版本 → `build_messages()` 将环境及提示放入消息 → 原有生成和检查 → 保存记录。

例：用户 2.5.1、文档 2.14，标记 version_mismatch 并打印版本提醒；用户 2.14.0、文档 2.14，只标记同一文档系列，不证明兼容。这里只比较 PyTorch 的主次版本，不验证 CUDA、驱动、操作系统或实际 API 兼容性，也没有过滤或重排文档。Prompt 要求模型说明版本边界，其实际遵守情况仍需审核。一般概念问题不会仅因版本未知就被程序强制拒答。

阅读重点：`Final_query.py` 的 `assess_environment()`、环境参数与 `build_messages()` 新增的上下文。

### 可选 Reranker

下载 `BAAI/bge-reranker-v2-m3` 至本地目录后，加 `--reranker-path`。模型来源与说明：[官方模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3)。不改已有 BGE-M3 Embedding 或索引，不额外安装 FlagEmbedding。

```powershell
python -B -X utf8 scripts/Final_query.py --device cuda --rerank --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference_reranked.json
```

调用路线：`Final_query.py` → 两路召回各 5 条 → RRF 候选并集（最多 10 条）→ `src/devtrace/retrieval/reranker.py:rerank_documents()` → 重排取 3 条 → 编号和组装 messages → 原有生成与检查。

输入示例：`[(问题, 片段A正文), (问题, 片段B正文), ...]`；CrossEncoder 对每对文本返回一个分数，不生成文档向量。输出仍为同一份运行 JSON，`reranking.candidates` 保存前后名次与各自分数，`documents` 是最终证据。RRF 分数、重排分数均独立保存，不相加，也不作为证据充分性的自动阈值。合并输入超过 1024 tokens 时明确报错，不静默截断。不开该参数时保留原有 RRF Top-3 路线。

阅读重点：入口中的 `if reranker_path` 和 `rerank_documents()` 的 `pairs`、`model.predict()`、`order`。模型尚未下载时，只代表重排路径已实现，不代表已完成真实模型验收或证明效果提升。

### 重排开发集回归

已有结果优先阅读 `reports/pytorch_docs_rerank_eval_v1.md`，不必重复运行。重现入口：

```powershell
python -B -X utf8 scripts/run_retrieval_comparison.py --config configs/pytorch_docs_rerank_eval_v1.json --device cuda
```

输入：`results/retrieval_docs_v1/topk.jsonl` 和 `excluded.jsonl` 的已保存候选、`indexes/pytorch_docs_v1/corpus.jsonl`、本地重排模型。路线：现有比较入口 → 复用 RRF 候选 → 同一模型逐题重排 → 原有指标函数 → `results/pytorch_docs_rerank_eval_v1/` 与报告。不重建索引、不调用 API、不改原标签；新结果不覆盖。这里只是开发集回归，不能等同独立测试集质量。

| 目录 | 用途 |
| --- | --- |
| `configs/` | BM25、Dense 配置 |
| `scripts/` | 数据处理和实验启动脚本 |
| `src/devtrace/ingestion/` | 文档采集和清洗 |
| `src/devtrace/chunking/` | 文档切分 |
| `src/devtrace/retrieval/` | 检索逻辑 |
| `src/devtrace/evaluation/` | 指标计算 |
| `data/raw/` | 原始数据 |
| `data/corpus/` | 清洗后供检索的语料 |
| `data/eval/` | 评价数据 |
| `data/sources/` | 数据来源、许可、版本记录 |
| `reports/` | 实验报告 |
| `results/` | 实验输出 |
| `tests/` | 单元测试 |
