# 查询扩展后的证据排序对照

**结论：名次融合有有限收益，暂不替换默认排序。** 单查询的最终上下文齐全60/78→61/78；多查询RRF为58/78→60/78。恢复了上一轮两道代表退步题，也产生两道新的退步题。本轮只验证这一个改动，没有同时增加MMR、修改查询规划或调权重。

## 输入 → 调用路线 → 输出

输入：`results/query_expansion_dev_v1/cases.jsonl` 的78道开发题、原查询检索排名、各策略候选和已有重排分数；标签仍为 `data/eval/pytorch_docs_eval_dev_v4.jsonl`。

`configs/query_expansion_selection_v1.json`
→ `scripts/evaluation/query_expansion_evaluate.py --replay-selection`
→ 读取旧候选，先重放并确认原上下文逐题一致
→ `src/devtrace/retrieval/rank_selection.py::fuse_selection_ranks()`
→ 同一 `EvidenceAssembler` 按新顺序组装，仍最多6条、4096文档tokens
→ `results/query_expansion_selection_v1/{manifest.json,cases.jsonl,summary.json}`。

离线评测仅加载本地BGE-M3分词器计算预算：0次新API调用、0对新的Reranker推理。标签、候选、原始重排分数及正文均未改变。旧结果不回写，新结果的指纹单独记录。

真实入口：`scripts/Final_query.py --rerank --evidence-ranking rank_fusion` 调用同一排序函数，接原有证据组装。默认仍是 `--evidence-ranking reranker`。可与已有 `--query-expansion` 组合。

## 改了什么

每条候选同时保留两种名次：

- `rerank_rank`：原问题与候选的CrossEncoder相关性排序。
- `original_query_rank`：扩展前，原问题的BM25＋Dense融合名次；不是扩展查询的投票名次。

新分数为 `0.5 ÷ (60＋rerank_rank) ＋ 0.5 ÷ (60＋original_query_rank)`。原查询结果中不存在该候选时，第二项为0。按新分数降序选证据，原重排分数和名次仍保存，不伪装成模型分数发生变化。

这是事先指定的等权单组对照，没有网格搜索。单查询每路60的控制组也使用公共原查询每路20的参考排名，保持参考信号一致。融合不增加或删除候选，故候选Recall不变。

## 同口径结果

下面的“Top-3”均指各自**最终选择顺序**的前三条。原方案是重排名次，新方案是融合后的名次，不把它称为Reranker本身提升。

| 候选策略 | Top-3齐全：原排序→融合排序 | 上下文齐全：原排序→融合排序 | 上下文改善/退步 |
| --- | ---: | ---: | ---: |
| 单查询 `off` | 52→54 /78 | 60→61 /78 | 3 / 2 |
| 单查询每路60 | 52→53 /78 | 59→60 /78 | 3 / 2 |
| 多查询去重 | 51→53 /78 | 58→60 /78 | 4 / 2 |
| 多查询RRF | 50→54 /78 | 58→60 /78 | 4 / 2 |
| 全量Step-Back | 51→54 /78 | 58→60 /78 | 3 / 1 |
| 条件Step-Back | 52→54 /78 | 60→60 /78 | 2 / 2 |
| 多查询RRF＋条件Step-Back | 51→54 /78 | 58→60 /78 | 4 / 2 |

边界：开发集上的净改善很小，没有证明统计显著或独立泛化，也未评价生成回答正确率。不能把多查询恢复到60/78写成优于原单查询60/78。原Final配置与封存成绩保持原样，本分支新增源码不属于原冻结快照。

## 为什么有帮助，又为什么会退步

看 `cases.jsonl` 的对应 `question_id`，比较 `methods.*.before_context_ids`、`candidates` 与 `final_context_ids`：

- `cuda-memory-dev-forum19615`：多查询下的必要补充证据由重排第8名变为选择第3名，完整证据恢复。
- `pytorch-docs-issue-109856-q01`：必要性能警告由重排第7名变为选择第1名，完整证据恢复。
- `pytorch-docs-issue-68861-q01`：单查询下关键证据重排第15、原检索第5，融合后第6；保留了检索提供的有效信号。
- `pytorch-docs-issue-83733-q01`：CUDA可用性检查证据重排第3，但原检索仅第32，融合后第12，反而丢失。
- `pytorch-docs-issue-49038-q01`：autocast精度控制证据重排第5、原检索第12，融合后第9，同样丢失。

经验是：两种排序会犯不同错误，固定等权并不能知道谁在当前题更可靠。缺失原查询名次的新增证据也只获得一半来源的贡献，可能压低真正的新证据。本轮没有针对这几题加特殊规则。

## 真实入口验收

已执行以下命令并保存 `entry_acceptance.json`：

```powershell
python -B -X utf8 scripts/Final_query.py --device cpu --reranker-device cuda --rerank --evidence-ranking rank_fusion --query "Do model.eval() and torch.no_grad() do the same thing during validation, or should I use both when no gradients are needed?" --output results/query_expansion_selection_v1/entry_acceptance.json
```

结果：38条候选→6条证据、1515文档tokens；证据ID和顺序与离线结果完全一致。该次CLI重新执行了38对重排，用于核验接入；没有生成回答或进行HTTP测试。已有输出不覆盖，如需自己运行，换成 `my_query.json`。

## 本轮需要学到什么程度

### NDCG补充（2026-11-15）

已在共享评价函数加入 `ndcg_at_3`、`ndcg_at_6`。它们评价候选的给定排名，不是按token预算筛选后的实际上下文，也不是回答正确率。实现见 `src/devtrace/retrieval/metrics.py::binary_ndcg()`；由 `scripts/evaluation/Final_evaluate.py::metrics()` 调用，查询扩展评价复用同一入口。

本次只有二值证据标签：`gold_chunk_ids` 中计1，其他ID按现有标注口径计0；没有自动生成0/1/2/3等级。未标注按0计算是评价约定，不表示全部未标注片段已被人工判为无关。

计算：`DCG@K = Σ[相关性 ÷ log₂(名次＋1)]`，再除以全部已标注证据理想排序下的 `IDCG@K`。归一化不能只考虑本次找到的证据，否则会掩盖漏召回。无正例的问题不计入均值。定义参考 [scikit-learn NDCG文档](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html)。

补算路线：

`results/query_expansion_dev_v1/cases.jsonl` ＋ `results/query_expansion_selection_v1/cases.jsonl`
→ `scripts/evaluation/query_expansion_evaluate.py --rescore-ndcg`
→ `results/query_expansion_ndcg_v1/{manifest.json,cases.jsonl,summary.json}`。

覆盖同一78道开发题及7种策略，未重做检索、API或模型推理，未回写旧结果。新计算的原有指标与缓存逐题一致；NDCG与scikit-learn参考计算核对100组截止位置结果一致。

| 候选策略 | NDCG@3：重排→名次融合 | NDCG@6：重排→名次融合 |
| --- | ---: | ---: |
| 单查询 | 0.650→0.675 | 0.690→0.713 |
| 多查询RRF | 0.640→0.679 | 0.681→0.712 |
| 多查询RRF＋条件Step-Back | 0.647→0.679 | 0.681→0.712 |

注意：多查询名次融合NDCG@3略高，但上下文齐全60/78，仍低于单查询名次融合61/78。二值NDCG把所有已标注替代证据都算相关，不表达“哪一组已经足够”或多条证据的互补关系；充分证据集合指标仍需保留。

学习顺序：先看 `binary_ndcg()` 的位置折扣与理想分母，再看新 `summary.json` 的 `before_metrics`、`after_metrics`，最后对照上面的上下文齐全。掌握标准：能区分Recall看覆盖、MRR看首条相关结果、NDCG看前K整体相关排序、证据组命中看回答所需证据是否齐全；不要把NDCG记作准确率。无需重跑整批模型。

**重点理解**：区分候选召回、模型重排和最终证据选择。这里没有训练模型或改变其分数，只改变最终名次。候选Recall不变而Top-3/上下文变化，正是这层改动的表现。

**需要掌握**：先看 `rank_selection.py::fuse_selection_ranks()`。输入是候选 `list[dict]` 和原查询ID `list[str]`；输出是带三种名次、两项贡献和最终分数的新候选列表，以及参数记录。再看 `Final_query.py` 的 `evidence_candidates`、`evidence_selection`：重排结果保留原样，新顺序单独传给组装器。无需逐行学习缓存读取代码。

**独立完成标准**：能写出等权名次融合，并对照83733解释为什么重排第3仍会被融合降到第12；能区分“修复某两题”与“总体净提高1题”，同时报告新增退步。最终选择策略的效果看 `summary.json` 的前后指标和改善/退步ID，不只挑成功案例。

下一步先阅读此函数，再定位83733的 `original_query_rank`、`rerank_rank`、`selection_rank` 和两项贡献。能解释分数计算及该题的取舍，就达到本轮学习要求；无需为了学习重复跑整批评测。
