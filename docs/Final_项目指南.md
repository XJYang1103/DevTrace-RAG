# Final v1：正式入口、阅读地图与冻结说明

## 当前方案

保留当前仓库，不建立第二套项目目录。正式入口、配置、说明和本轮冻结产物用Final前缀；src/devtrace公共组件、既有语料/索引及FlashRAG保留原名，列入冻结依赖。Final前缀不是“只需读这些文件就懂全部算法”的保证。

既有v4索引2,451条 → BM25、BGE-M3各20候选 → RRF（常数60）→ 本地bge-reranker-v2-m3 → 3条种子，ranked6按重排顺序补齐 → 最多6条、4096文档tokens → Paratera聊天API → 三状态/编号检查 → 运行记录和会话。

文档编码长度1024，重排最大输入1536、batch=1，回答上限1536。正式服务默认CPU Embedding＋CUDA FP16重排，避免本机显存同时承载两个大模型；可改设备作非规范演示，但不能把不同设置冒充同一实验。CLI沿用运行配置中的recent近期三轮；新版网页默认显式选择managed，可切换recent/layered。LangSmith默认关闭。网页适配与后续上下文实验不属于原Final v1冻结快照。

## 正式文件及调用路线

| 文件 | 职责与输入/输出 |
| --- | --- |
| scripts/Final_serve.py | 加载Final运行配置，启动本地网页/API，模型只加载一次 |
| scripts/Final_query.py | 当前问题、环境和会话＋已有索引 → 检索、重排、组装 → 上下文或完整回答JSON |
| scripts/Final_generate.py | messages、documents、.env API配置 → 模型原始响应、usage、结构化结果和检查 |
| scripts/Final_answer_schema.py | 生成原文、证据条数 → 三状态决策及字段/编号合同校验 |
| scripts/Final_check_citations.py | 完整回答JSON → 引用编号及本轮文档映射，非语义裁判 |
| configs/Final_runtime.json | 索引路径、候选/重排/上下文预算、默认会话和设备策略 |
| configs/Final_models.json | 本地Embedding、Reranker实际目录；移动相同权重不需重建向量，但需记录路径迁移 |
| configs/Final_retriever.yaml | FlashRAG基础参数；运行组件注入多路配置及已保存索引，不是单独完整实验配置 |
| configs/Final_evaluation_v1.json | 新评价的分区、范围、对照、指标规程，数据尚待准备和单独冻结 |
| Final_requirements.txt、Final_env.example | 本机已安装直接依赖版本、无密钥的API配置示例；本轮未新建环境验证安装 |
| scripts/Final_freeze.py | 当前代码/依赖、模型、索引与协议 → 不覆盖的冻结清单和源码快照；--check核对身份 |

网页 → src/devtrace/server.py → Final_query.main → conversation改写/环境继承 → retrieval/runtime常驻FlashRAG → reranker → evidence.assemble → Final_generate.complete_context → Final_answer_schema/Final_check_citations → results/devtrace_service/。

旧文件名pytorch_docs_query/generate/answer_schema/check_citations及serve_devtrace已更名；活跃Python导入同步迁移，不保留重复实现。旧报告/聊天命令是历史记录，运行时请使用本指南。旧配置仍供历史实验追溯，正式入口只读取Final运行、模型及检索配置。

## 启动与输入输出

在devtrace-rag_312环境、仓库根目录运行：

```powershell
python -B -X utf8 scripts/Final_serve.py
```

模型加载后打开http://127.0.0.1:8000。环境密钥仍从本机.env读取，不存入冻结清单或源码快照；模型和API名称从实际设置记录。API厂商可改变同名模型服务，不能据模型ID宣称固定了服务端权重。

新版网页侧栏显示历史策略、归档轮数与本轮压缩/回查状态。managed在较早历史达到4000 UTF-8字节且有新增待整理记录时自动整理，摘录预算1800字节；没有手动压缩按钮。阈值来自configs/Final_context_history.json。高级设置可选择已有的Multi-Query、RAG-Fusion、Step-Back及检索/重排名次融合，默认查询扩展关闭、证据按Reranker排序。每轮“链路与上下文”展示实际查询、候选数量、证据预算、用量和阶段耗时，证据可点击来源与查看原始相关分。结论级LLM核验仍离线执行，网页字段/引用检查不代表事实正确。

CLI完整问答入口：

```powershell
python -B -X utf8 scripts/Final_query.py --device cpu --reranker-device cuda --rerank --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/Final_query_memory.json
```

输入：命令行问题、configs/Final_*.json、indexes/pytorch_docs_v4/、本地模型及.env。输出：上述Final_query_memory.json；不覆盖已有输出，第二次请换文件名。网页每轮文件用run_id命名，分别在results/devtrace_service/runs/与sessions/，这些动态记录不是固定方案文件，无需强改成同名Final文件。

## 冻结是什么、如何核对

- results/Final_freeze_manifest_v1.json：固定实际源码、依赖版本、索引、模型/Tokenizer文件SHA256、API公开身份和旧数据使用标记。
- results/Final_source_snapshot_v1.zip：项目运行源码、正式配置和说明、实际FlashRAG fork源码；不包含.env、密钥、权重和大型数据，后者以指纹/路径定位。
- results/Final_acceptance_v1.json：一次代表性真实API生成及ASGI HTTP链路、后续会话请求、下载和模型复用验收；不是端口浏览器人工验收、准确率或性能基准。
- 新测试尚待准备。实现与评价规程冻结不等于测试题及标签已经冻结；最终评价前另写Final_test_freeze_v1，随后一次运行并记录消耗。

```powershell
python -B -X utf8 scripts/Final_freeze.py --check
```

预期matches=true。它会实际读取模型和索引计算指纹，耗时高于一般启动检查，不需要每次问答前运行。任一源码/Prompt/参数/模型更改后都不能沿用原冻结身份；新版本另存清单，不覆盖Final v1。密钥正常轮换不改变模型身份。冻结不依赖提交Git，本仓库已有未提交修改，因此用实际文件指纹及快照记录。

## 按什么顺序学习

1. 先读Final_runtime.json，再看Final_query.py的main：找到retrieval_query、候选重排、assembly和if args.generate。掌握到能说明每个阶段接收什么、输出什么，知道真正送模型的是哪些正文，而非全部知识库。
2. 看src/devtrace/retrieval/evidence.py的assemble，以及reranker.py的rerank_documents。能解释ranked6、条数/token预算和分数不等于证据充分，不要求背辅助资源代码。
3. 看Final_generate.py的complete_context与Final_answer_schema.py的check_branch/parse_decision。能区分API失败、合同失败、编号错误和无据结论；自己能调整一项配置并说明需重测哪些指标。
4. 多轮只看conversation.py的merge_environment/rewrite_question/save_session；可选状态看context_memory.py的update_memory/recall。能追踪用户原话、摘要和官方证据的不同来源，不把建议记成已执行。
5. 看切片/组装、多轮、质量审核报告及Bad case.md。先讲收益发生在哪层，再讲代价与反例。旧封存50题成绩对应旧冻结方案；ranked6的60/78是开发上下文指标；新最终方案暂没有新的独立测试成绩。

重点报告：reports/pytorch_docs_chunking_comparison_v1.md、pytorch_docs_conversation_v1.md、pytorch_docs_quality_audit_v1.md。历史实验报告保留原名，避免伪装成此次Final评价。能独立讲清主链路、一项收益、一项退步和评价分母即可，不要求逐行读所有脚本。
