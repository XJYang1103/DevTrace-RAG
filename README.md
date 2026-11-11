# DevTrace-RAG

面向 PyTorch、CUDA 问题排查的上下文感知、证据可追溯 RAG 系统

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

在 `devtrace-rag_312` 环境运行，`.env` 配置 Paratera Chat API，复用本地 BGE-M3 与现有混合索引：

本地模型位置统一配置在 `configs/local_models.json`：当前 BGE-M3 为 `D:/devtrace_RAG_model/embedding_models/bge-m3`，Reranker 为 `D:/devtrace_RAG_model/bge-reranker-v2-m3`。移动相同模型目录后修改此配置即可，不必重建索引。命令行 `--model-path` 可覆盖 Embedding 路径，`--reranker-path` 可覆盖重排路径。历史索引元数据和实验配置保留当时的路径，不用于覆盖当前入口的本地配置；换用不同 Embedding 模型时应重建索引，不能仅修改路径。

```powershell
python -B -X utf8 scripts/pytorch_docs_query.py --device cuda --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference.json
```

输入：问题 + `indexes/pytorch_docs_v1/` + 本地 API 配置。输出：`results/devtrace_queries/memory_difference.json`，包含证据、结构化回答、用量与引用编号检查；已有文件不覆盖。

调用路线：`pytorch_docs_query.py` 检索 → `pytorch_docs_generate.complete_context()` → `pytorch_docs_answer_schema.py` 规则与字段校验 → `pytorch_docs_check_citations.check_citations()` → 保存完整记录。例：`generation.structured_output.status=answered` 时展示正文；`insufficient_evidence` 时展示缺失资料。

不加 `--generate` 仍只检索。`--trace` 可选，仅追踪生成链，不包含之前的检索。默认关闭追踪。API 失败时指定输出路径可保留已检索证据，供单独生成脚本继续使用。编号和格式检查不能代替事实或证据审核；自动环境提取、兼容性判定与多轮交互尚待实现。

### 用户环境与文档版本提示

可在原命令中追加 `--pytorch-version`、`--cuda-version`、`--target-os`、`--target-gpu`，描述用户待排查的环境。以下 2.5.1 / 12.1 / Linux 只是命令示例，应替换为真实环境：

```powershell
python -B -X utf8 scripts/pytorch_docs_query.py --device cuda --rerank --generate --pytorch-version "2.5.1" --cuda-version "12.1" --target-os "Linux" --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference_with_environment.json
```

输入：问题、显式环境字段、现有索引和模型。输出仍为同一份运行 JSON，新增 `user_environment` 和 `version_check`。未提供的字段为 unknown，程序不会将本机 GPU 或 PyTorch 当作故障环境。`--device cuda` 只选择本助手的计算设备；`--target-gpu` 描述故障发生的 GPU。

调用路线：CLI 环境 → 混合检索与可选重排 → `assess_environment()` 对照文档版本 → `build_messages()` 将环境及提示放入消息 → 原有生成和检查 → 保存记录。

例：用户 2.5.1、文档 2.14，标记 version_mismatch 并打印版本提醒；用户 2.14.0、文档 2.14，只标记同一文档系列，不证明兼容。这里只比较 PyTorch 的主次版本，不验证 CUDA、驱动、操作系统或实际 API 兼容性，也没有过滤或重排文档。Prompt 要求模型说明版本边界，其实际遵守情况仍需审核。一般概念问题不会仅因版本未知就被程序强制拒答。

阅读重点：`pytorch_docs_query.py` 的 `assess_environment()`、环境参数与 `build_messages()` 新增的上下文。

### 可选 Reranker

下载 `BAAI/bge-reranker-v2-m3` 至本地目录后，加 `--reranker-path`。模型来源与说明：[官方模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3)。不改已有 BGE-M3 Embedding 或索引，不额外安装 FlagEmbedding。

```powershell
python -B -X utf8 scripts/pytorch_docs_query.py --device cuda --rerank --generate --query "What is the difference between memory_allocated() and memory_reserved() in PyTorch?" --output results/devtrace_queries/memory_difference_reranked.json
```

调用路线：`pytorch_docs_query.py` → 两路召回各 5 条 → RRF 候选并集（最多 10 条）→ `src/devtrace/retrieval/reranker.py:rerank_documents()` → 重排取 3 条 → 编号和组装 messages → 原有生成与检查。

输入示例：`[(问题, 片段A正文), (问题, 片段B正文), ...]`；CrossEncoder 对每对文本返回一个分数，不生成文档向量。输出仍为同一份运行 JSON，`reranking.candidates` 保存前后名次与各自分数，`documents` 是最终证据。RRF 分数、重排分数均独立保存，不相加，也不作为证据充分性的自动阈值。合并输入超过 1024 tokens 时明确报错，不静默截断。不开该参数时保留原有 RRF Top-3 路线。

阅读重点：入口中的 `if reranker_path` 和 `rerank_documents()` 的 `pairs`、`model.predict()`、`order`。模型尚未下载时，只代表重排路径已实现，不代表已完成真实模型验收或证明效果提升。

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
