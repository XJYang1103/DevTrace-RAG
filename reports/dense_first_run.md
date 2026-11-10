# 首次 BGE-M3 Dense 检索观察

- 日期：2026-11-09。
- 模型：本地 BGE-M3，用户模型目录为 `D:\embedding_models\bge-m3`。
- 语料及问题：与 `results/bm25_dev_v0` 对应；原始 5 条片段，8 道参与评价的问题，标注状态保留。
- 编码：原文输入，不添加 E5 前缀；最大长度 512，batch size 8，向量归一化。
- 运行：`python -X utf8 practice/dense_first_run.py --model-path D:\embedding_models\bge-m3 --device cuda --inspect-question cuda-memory-q005`。
- 形状：文档向量 `(5, 1024)`，问题向量 `(8, 1024)`，相似度矩阵 `(8, 5)`。

## 逐组比较

| 问题组 | BM25 Recall@1 | Dense Recall@1 | BM25 Recall@3 | Dense Recall@3 |
| --- | ---: | ---: | ---: | ---: |
| toy，5 题 | 0.800 | 0.800 | 1.000 | 0.800 |
| Issue #40989，1 题 | 0.000 | 1.000 | 1.000 | 1.000 |
| 新来源问题，2 题 | 1.000 | 1.000 | 1.000 | 1.000 |

Dense 把 toy q001 和 Issue #40989 的标准证据排到首位，但 toy q005 从 BM25 首位命中变为 Dense Top-3 未命中。toy 的平均 Recall@1 相同并不代表两种方法错在同一题。

## q005：snapshot 与 NCCL

问题：Why might a PyTorch CUDA memory snapshot miss GPU memory allocated by NCCL?

当前草稿标注为 `pt214-cuda-memory-005`，BM25 Top-3 为 `005、001、002`。Dense 全部排名如下（ID 省略共同前缀）：

| 排名 | 片段 | 余弦相似度，四舍五入 |
| --- | --- | ---: |
| 1 | 001 | 0.6820 |
| 2 | 004 | 0.6389 |
| 3 | 002 | 0.6373 |
| 4 | 005，标准证据 | 0.6365 |
| 5 | 003 | 0.5603 |

`005` 已在候选语料中，但没有进入固定的 Top-3，属于当前标注下的召回失败。提高 K 至 4 可在本题纳入该片段，但会改变实验配置，应与同一 K 的方法比较；不能改写已经得到的 Recall@3。

当前仅确认排序现象，没有验证具体原因。`005` 说明了 PyTorch 分配器之外的内存可能不可见，但正文未显式提到 NCCL，可作为后续证据表述实验的线索，不能直接断定这就是排错的原因。相似度分数也不是答案正确概率。

用户此前提供的 CPU 与 CUDA 运行输出在 Top-1 和汇总指标上相同；本次 CUDA 运行复现了该观察，并额外检查 q005 的完整排名。没有测量运行速度，也没有独立盲测集，因此此处仅报告小规模开发结果。
