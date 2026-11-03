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
