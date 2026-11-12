# 批量数据采集 v4

本文记录采集完成时点。后续已从388个候选采用84道新题，审核后评价题达到150道，见 [v4评价说明](pytorch_docs_dataset_report_v4.md)；下文的“仍为66道”保留为采集阶段历史记录。

本轮采集 374 个新官方页面，均成功。与原有语料合并后得到 2,451 条通过机器检查的片段，以及 388 个待审核 Issue 候选。没有生成新评价标签、重建索引或调用生成 API。

| 产物 | 数量 | 状态 |
| --- | ---: | --- |
| 原有片段 | 447 | ID、正文及元数据原样保留 |
| 新增提取片段 | 2,052 | 合并前的提取产物 |
| 新增正文重复 | 14 | 合并时去除，保留 ID 对照记录 |
| 超出第一版范围的片段 | 34 | XPU/HIP/MPS 内容隔离保留 |
| 最终知识库片段 | **2,451** | 格式、指纹、来源、长度检查通过；未声称逐条人工审核 |
| 已记录官方页面来源 | 411 | 402 个来源实际贡献保留片段；其余可能只含重复内容、短块或被隔离内容 |
| 搜索获取的不同 Issue | 435 | 原始候选池，含部分已用来源及不适用条目 |
| 新的待审核候选 | **388** | 排除已用来源、空正文、停用测试报告和 RFC；尚未分配开发/测试 |
| 审核后评价题 | **仍为 66** | 本轮没有把原始候选冒充已审核问题 |

最长片段为 961 tokens，上限 1024，没有静默截断。未执行语义去重；同标题的不同 Issue 可能是不同故障，保留 `title_group` 供审核，不只因标题相同就删除。

## 输入 → 处理 → 输出

```text
configs/pytorch_docs_ingest_config_v4.json（220 页）
configs/pytorch_docs_ingest_supplement_v4.json（100 页）
configs/pytorch_docs_ingest_compiler_v4.json（9 页）
configs/pytorch_docs_ingest_compiler_guide_v4.json（45 页）
  → scripts/ingest_pytorch_docs.py
  → data/raw/pytorch_docs_v4/*.html、*.json
  → data/corpus/pytorch_docs_corpus_*v4.jsonl（各采集分批产物）
  → data/sources/pytorch_docs_sources_*v4.jsonl

configs/pytorch_docs_issue_collection_v4.json（12 个主题，每主题最多 40 个）
  → scripts/pytorch_docs_collect_issues.py
  → data/raw/pytorch_docs_v4/issues/*.json（原始公开 API 快照）

上述分批产物 + 旧 v2 语料 + v3 开发/测试来源
configs/pytorch_docs_collection_prepare_v4.json
  → scripts/pytorch_docs_prepare_collection.py
  → data/corpus/pytorch_docs_corpus_v4.jsonl（2,451 条）
  → data/sources/pytorch_docs_sources_v4.jsonl（官方来源）
  → data/quarantine/pytorch_docs_chunks_v4.jsonl（34 条隔离内容）
  → data/eval/pytorch_docs_issue_candidates_v4.jsonl（388 个待审核候选）
  → data/sources/pytorch_docs_issue_sources_v4.jsonl（候选来源及快照指纹）
  → reports/pytorch_docs_collection_report_v4.json（数量、指纹、去重及排除记录）
```

每个新片段仍有 `id`、`contents`、`source_id`、URL、版本及内容指纹。原有 447 条完整保留；旧评价文件与冻结测试未修改。新语料保留本地使用及公开导出许可待核验的原有标记。

## 这次只需掌握一个区别

打开 `data/eval/pytorch_docs_issue_candidates_v4.jsonl`，候选类似：

```json
{
  "annotation_status": "raw_candidate_needs_review",
  "gold_chunk_ids": null,
  "sufficient_evidence_sets": null,
  "answerability": "not_reviewed",
  "split": "unassigned_do_not_mix_with_evaluation"
}
```

- `null`：还没有审核，不知道当前语料是否足够回答。
- 已审核题中的 `[]`：审核后认为缺少充分证据。

两者不能混为一谈，不能把 388 个候选加进 Recall 分母，也不能宣称已经有 388 道拒答测试题。候选包含原题、正文预览、原始快照位置和主题；原始正文没有自动转成知识库证据。

## 后续验收

1. 从候选池按主题批量筛选，审核问题范围、证据、预期回答要点和版本边界，优先将评价题补到 150–200 道。
2. 依据新知识库重新检查原题标签，特别是原先证据不足的题；不能默认扩充后仍然不足。
3. 同源、同标题潜在重复及相关主题联合检查，再划分开发与保留测试，记录测试池继承关系。
4. 标签和语料对齐后再建立新索引、运行开发对照。当前服务和旧分数都不能代表这份新知识库的效果。

采集与整理可由助手继续完成，无需用户手动搜集、复制录入或逐条预审。
