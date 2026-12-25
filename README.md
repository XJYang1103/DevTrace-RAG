# DevTrace-RAG

**面向 PyTorch 与 CUDA 故障排查的多轮 RAG 系统，支持可追溯的文档引用。**

DevTrace-RAG 复用 FlashRAG 的检索组件，自主实现知识库构建、查询优化、多轮上下文管理和证据核验。输入报错、代码片段或环境信息，系统从 PyTorch 官方文档中检索证据，给出解释和排查步骤，并标注出处。它能在同一会话中继承用户提供的环境、理解追问，并在信息不足时请求补充，或指出知识库缺少哪些证据。覆盖 CUDA 显存、自动混合精度、autograd、数据加载、`torch.compile` 与 `torch.export` 等场景。

[核心实现](#核心实现) · [评测结果](#评测结果) · [快速开始](#快速开始) · [仓库结构](#仓库结构)

## 核心实现

```mermaid
flowchart LR
    A["网页 / API / CLI"] --> B["会话状态与查询改写"]
    B --> C["BM25 关键词检索"]
    B --> D["BGE-M3 向量检索"]
    C --> E["RRF 名次融合"]
    D --> E
    E --> F["Cross-Encoder 重排"]
    F --> G["按预算组装证据"]
    G --> H["生成回答与引用检查"]
    H --> I["展示结果与保存运行记录"]
```

### 语料与评测数据

- **构建含 2,451 条片段的 v4 知识库。** 采集 PyTorch 官方页面，采用结构感知切片，按标题层级解析正文、列表、表格和代码，尽量保留完整内容块，并按正文指纹精确去重。片段保留 ID、来源 URL、页面锚点、文档版本和内容指纹，支持从回答回到原始章节。[采集流程与数据统计](reports/pytorch_docs_collection_report_v4.md)
- **从公开 Issue 和论坛案例整理评测题。** v4 包含 100 道开发题和 50 道按来源与相关主题隔离的封存测试题。Final v1 另整理 40 道编译与导出专项题，在运行前冻结标签。评测题记录预期行为与可替代的充分证据集合。同一集合可能需要多个片段共同支持。[v4 数据说明](reports/pytorch_docs_dataset_report_v4.md) · [Final 专项集冻结记录](data/eval/Final_test_freeze_v1.json)

### 检索、重排与证据组装

- **混合召回。** 复用 FlashRAG 的 BM25、Dense Retriever 与 RRF。默认单查询由 BM25 与 BGE-M3 各召回最多 20 条，分别利用报错字符串、API 名称的词面匹配和问题的语义相似度。RRF 按名次融合并去重，本地 `bge-reranker-v2-m3` 对问题与候选正文逐对评分。[检索入口](scripts/Final_query.py) · [运行配置](configs/Final_runtime.json)
- **按预算选择证据。** `ranked6` 以重排前 3 条为种子，按重排名次补充，最终最多选 6 条、4,096 个文档 token。记录候选、重排分数和证据选择，便于追查证据在召回、排序或组装的哪个阶段丢失。[证据组装实现](src/devtrace/retrieval/evidence.py)
- **保留对照后再选默认策略。** 项目比较了固定窗口与结构切片、邻接或参考补充，并实现 Multi-Query、RAG-Fusion 和条件 Step-Back。可将原查询的检索名次与 Cross-Encoder 的重排名次融合，以缓解查询扩展后的排序偏移。切片对照中不同指标的收益方向不一致，因此沿用 v4 索引。查询扩展与证据名次融合可在网页高级设置中开启，默认使用单查询和重排顺序。[切片与组装消融](reports/pytorch_docs_chunking_comparison_v1.md) · [查询扩展](reports/query_expansion_dev_v1.md) · [名次融合](reports/query_expansion_selection_v1.md)

### 多轮问答与运行记录

- **按会话维护排查上下文。** 用户显式提供的 PyTorch、CUDA、操作系统和 GPU 信息可随会话继承，系统通过 Query Rewriting 将带指代的追问改写为独立检索问题。网页默认使用 `managed`，用 SQLite 归档完整历史并管理排查任务状态，再通过动态窗口、摘录压缩和历史回查，按预算选取近期对话、带出处的事实摘录和相关历史原话。历史证据可按 ID 回查，再进入本轮重排。[上下文管理实现与数据流](docs/Final_上下文历史管理.md)
- **根据证据选择回答、澄清或拒答。** LangChain 调用 Paratera 的聊天 API 生成结构化回答。系统提示 PyTorch 文档与用户版本的差异，并用 Pydantic 和本地规则检查回答结构及引用编号。网页引用指向本轮实际送入模型的片段，结论级证据支持另在离线评测中核验。[回答生成](scripts/Final_generate.py) · [引用检查](scripts/Final_check_citations.py)
- **提供可演示的本地服务。** FastAPI 在启动时加载索引和模型，网页展示来源、实际检索查询、阶段耗时和模型用量，并支持下载运行 JSON。记录包含候选、最终证据和结构化回答，便于从一次输出定位故障阶段。[服务实现](src/devtrace/server.py)

## 评测结果

### Final v1 编译与导出专项

40 道题取材于不同的公开 Issue，由助手审核问题和证据。其中特定文档可以支持 30 道题，5 道需补信息，5 道缺少历史修复证据。下表在同一语料与同一有效查询下比较四种检索方案，统一使用 30 道有标准证据的题。完整证据@3 表示前三条覆盖至少一组充分证据。标签覆盖与任务范围见 [Final 专项评测报告](reports/Final评测报告.md)。

| 方法 | Recall@3 | MRR@3 | 完整证据@3 |
| --- | ---: | ---: | ---: |
| BM25 | 26.7% | 0.161 | 8/30 |
| Dense（BGE-M3） | 53.6% | 0.428 | 15/30 |
| BM25 + Dense + RRF | 48.6% | 0.400 | 13/30 |
| BM25 + Dense + RRF + BGE-Reranker | **70.0%** | **0.672** | **20/30** |

BM25 与 Dense 直接用 RRF 融合时，Recall@3 低于单独使用 Dense。在 RRF 基础上加入 BGE-Reranker 后，Recall@3 由 **48.6% 升至 70.0%**，MRR@3 由 **0.400 升至 0.672**。保持重排模型与组装预算相同，将每路候选由 5 增至 20，完整证据@3 从 **14/30 升至 20/30**，最终上下文完整证据从 **19/30 升至 24/30**。这些结果按冻结标签衡量检索和组装。扩大候选的对照未另行生成回答。[逐题对照与结果口径](reports/Final评测报告.md#实际检索结果统一30题分母)

### 消融与补充评测

| 实验 | 实测结果与适用范围 |
| --- | --- |
| 证据组装 | 比较五种证据组装策略。在候选、片段数上限和文档 token 预算相同的条件下，`ranked6` 将开发集最终上下文完整证据命中率由 **69.2%（54/78）升至 76.9%（60/78）**，7 题改善、1 题退步。[组装消融](reports/pytorch_docs_chunking_comparison_v1.md) |
| 查询扩展 | 开发集的多查询 RRF 将完整证据候选覆盖由 **71/78 提至 75/78**，最终上下文完整命中由 **60/78 降至 58/78**。更大的候选覆盖未转化为最终上下文收益。[查询扩展对照](reports/query_expansion_dev_v1.md) |
| 长对话上下文 | 在 6 组预设正确摘录的 10 或 15 轮构造会话中，`managed` 与全量历史均保持 **6/6 回忆命中**。末轮改写与回忆回答两次调用的平均输入合计由 4,030.7 降至 1,896.5 tokens，下降 **52.9%**。[上下文量化对照](reports/Final_context_history_benchmark_v1.md) |
| 回答证据支持 | 在 40 题配对评测中，用 LLM-as-a-Judge 结合原文逐字核对。相比基础 BM25 RAG，Final 组合方案在可定位并计分的关键结论中，自动核验的无据比例由 **10.64%（10/94）降至 1.36%（2/147）**。估计结果受漏判和无法定位结论影响。[离线核验与配对评测](reports/Final_幻觉核验与对照评测_v1.md) |

当前语料以 PyTorch 2.14 文档为主。精确的历史修复版本、驱动兼容性或实际环境行为需要相应版本的直接证据。专项题聚焦编译与导出，等价证据也可能未被标签覆盖。已运行的封存批次标记为已使用，案例记录保留故障、退步和后续核查结果。[Bad Case 记录](<Bad case.md>)

## 快速开始

在仓库根目录操作。已使用的演示环境为 Windows、Python 3.12，Embedding 在 CPU 上运行，Reranker 在 CUDA 上运行。

### 1. 准备依赖和本地资源

已有 `devtrace-rag_312` 环境可直接激活。准备新环境时，可参考 [Final 依赖清单](Final_requirements.txt) 安装，随后从同级目录安装项目所用的 FlashRAG fork。依赖清单记录的是当时的环境版本。

```powershell
python -m pip install -r Final_requirements.txt
python -m pip install --no-deps --no-build-isolation -e ..\FlashRAG
```

| 资源 | 准备位置 |
| --- | --- |
| FlashRAG | 将项目使用的 fork 放在同级 `FlashRAG/`。复算冻结实验时需使用实际执行版本，见 [FlashRAG fork](https://github.com/XJYang1103/FlashRAG) 和 [Final 冻结说明](docs/Final_项目指南.md#冻结是什么如何核对)。 |
| 模型权重 | 将 BGE-M3 和 bge-reranker-v2-m3 权重放在本地，将目录填入 `embedding_model_path` 和 `reranker_model_path`。[模型配置](configs/Final_models.json) · [BGE-M3](https://huggingface.co/BAAI/bge-m3) · [Reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| 检索索引 | 将匹配的 v4 索引放在 `indexes/pytorch_docs_v4/`，应含 `config.json`、`corpus.jsonl`、`bm25/` 和 `dense.faiss`。语料、索引和权重需要另外准备。已有匹配语料时，可通过检索对照脚本重建索引。新建索引前需确认配置中的模型路径和输出路径，构建脚本会拒绝覆盖已有产物。[v4 采集报告](reports/pytorch_docs_collection_report_v4.md) · [索引构建脚本](scripts/run_retrieval_comparison.py) · [构建配置](configs/pytorch_docs_retrieval_config_v4.json) |
| 生成 API | 将 `Final_env.example` 复制为 `.env`，填写 `PARATERA_API_KEY`、`PARATERA_BASE_URL` 和 `PARATERA_CHAT_MODEL`。[环境变量示例](Final_env.example) |

### 2. 启动网页和 API

```powershell
python -B -X utf8 scripts/Final_serve.py
```

服务就绪后，浏览器可访问本地聊天页面。[打开网页](http://127.0.0.1:8000)

在页面输入「`memory_allocated()` 和 `memory_reserved()` 有什么区别？」，再在同一会话追问「`empty_cache()` 能释放它们吗？」。可在「链路与上下文」查看实际检索问题，并从证据卡片打开原文。无 CUDA 环境可在启动命令加 `--reranker-device cpu`。

| 路径 | 用途 |
| --- | --- |
| `GET /health` | 查看语料规模、模型是否就绪及当前检索配置 |
| `POST /api/query` | 提交问题和可选的 `session_id`，返回回答、证据与运行 ID |
| `GET /api/runs/{run_id}` | 下载单轮运行记录 |
| `GET /docs` | 查看 FastAPI 接口定义并发送示例请求 |

网页调用的记录保存在 `results/devtrace_service/runs/`，会话保存在 `results/devtrace_service/sessions/`。服务仅监听本机，采用单进程串行处理。

### 3. 命令行运行单轮问答

```powershell
python -B -X utf8 scripts/Final_query.py --rerank --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/Final_query_memory.json
```

输出 JSON 包含实际检索问题、候选、送入模型的证据和生成结果。再次运行时请使用新的输出文件名。省略 `--generate` 可查看检索结果。CLI 默认使用 `recent` 策略，连续追问可传入同一个 `--session` 文件，也可加 `--context-policy managed`。[正式入口与复现说明](docs/Final_项目指南.md)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [scripts/](scripts/) | 正式运行入口 `Final_serve.py`、`Final_query.py`、`Final_generate.py`，以及语料采集和索引构建脚本 |
| [scripts/evaluation/](scripts/evaluation/) | 专项评测、查询扩展、多轮上下文与离线结论核验 |
| [src/devtrace/](src/devtrace/) | FastAPI 服务、网页、会话管理、证据组装与重排 |
| [configs/](configs/) | 正式运行、模型路径与实验参数 |
| [data/](data/) | 来源清单、评测题、标签与冻结记录 |
| [reports/](reports/) | 评测、消融、失败分析和结果口径 |
| [docs/](docs/) | 启动复现、数据流水线和组件说明 |

Final v1 的运行身份由本地的 `results/Final_freeze_manifest_v1.json`、源码快照和验收记录保存。当前网页的 `managed` 默认策略与可选查询扩展属于冻结后的实现。完整结果、环境与复算边界见 [Final 复现指南](docs/Final_项目指南.md) 和 [Final 专项评测](reports/Final评测报告.md)。
