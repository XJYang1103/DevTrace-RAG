# 评价数据与标注 v4

本轮采用 84 个不同 Issue，新增 84 道限定范围的改写题。连同旧题，共 150 道，来自 148 个来源组；官方知识库为 2,451 条片段。所有新标签由助手核对来源问题及相关复现片段与官方证据，不是独立人工验收，也未执行原故障复现。

| 集合 | 总题数 | 有充分证据，可计检索指标 | 需补用户信息 | 缺少可靠知识证据 |
| --- | ---: | ---: | ---: | ---: |
| 开发集 | 100 | 78 | 9 | 13 |
| 保留测试 | 50 | 35 | 4 | 11 |
| 合计 | **150** | **113** | **13** | **24** |

中文 86 道、英文 64 道。未审核候选仍保留在原采集快照中；388 个候选采用 84 个，另外 304 个尚未晋升为评价题，不计入上述数量。

**本轮没有运行检索、生成或测试集，没有新效果分数，也没有重建索引或切换网页服务。** 数据规模达到先前规划的起步目标，不代表项目效果已经验收。

## 输入 → 调用 → 输出

```text
data/eval/pytorch_docs_issue_candidates_v4.jsonl（原始候选池）
data/raw/pytorch_docs_v4/issues/*.json（Issue正文快照）
data/corpus/pytorch_docs_corpus_v4.jsonl（官方证据）
  → 助手阅读、限定问题范围、核对预期结论与证据
  → data/eval/pytorch_docs_annotations_v4.jsonl（84道新题）
  → data/eval/pytorch_docs_evidence_units_v4.json（证据简称 → 片段定位）

旧v3开发/测试题及冻结清单
data/eval/pytorch_docs_previous_label_reviews_v4.jsonl（原空标签逐题复核及一处替代证据修订）
configs/pytorch_docs_dataset_build_config_v4.json
  → scripts/pytorch_docs_build_dataset.py
  → data/eval/pytorch_docs_eval_dev_v4.jsonl（100道）
  → data/eval/pytorch_docs_eval_test_v4.jsonl（50道）
  → data/eval/pytorch_docs_test_freeze_v4.json
  → data/sources/pytorch_docs_question_sources_v4.jsonl
  → configs/pytorch_docs_data_v4.json（评价入口仅列开发集）
```

输入的 `evidence_keys` 是人工式审核时使用的证据简称，构建器将其解析为正式 `sufficient_evidence_sets` 和 `gold_chunk_ids`。解析不使用检索排名，不会自动判断相关性。最终记录保存证据URL、source_id与内容指纹。

## 三类题怎样评价

- **有证据可答**：例如 `pytorch-docs-issue-13246-q01`，大文件名Python列表导致多worker内存压力。官方DataLoader说明可支持这一限定机制；不能因此声称所有RAM增长都定位完成。计算检索指标，并检查回答结论、引用和边界。
- **需要追问**：例如 `pytorch-docs-issue-958-q01`，只提供OOM错误，没有模型、batch和环境。正确行为是请求必要信息，不能编造唯一原因。
- **知识证据不足**：例如 `pytorch-docs-issue-112583-q01`，要求确认历史autocast/no_grad交互故障的修复版本。一般上下文文档不能支持一个具体修复版本，正确行为是说明缺少核验资料。

后两类不计算检索Recall，后续分别评价追问和拒答行为。返回相似片段不意味着就应作确定回答。

## 本轮修订与检查

- 原来的16道空证据题逐条复核：`cuda-memory-dev-forum85389` 的retain_graph问题已有API证据，应转为可答；其余保留相应追问或证据不足状态。
- `pytorch-docs-issue-40907-q01` 只问裁剪前操作及原因，两个已标片段可分别支持这一范围，改为可替代证据组，不再强制两条同时出现。保留原标签历史，不回写旧实验。
- 所有原开发题仍在开发集，原测试题仍在测试集；本轮新增题均来自未使用候选来源。
- 来源组、主题标签与规范化问题文本无跨集合交集；这不是所有语义近重复都被排除的形式化证明。尤其同一主题内部多题有关联，不能当作完全独立同分布样本。
- 非空gold及充分证据组全部能关联当前语料；组内共同需要、组间可替代。标签是有范围的相关性判断，不保证已穷举全部替代证据。
- v3测试的16道题是v4测试的一部分，不是新增的独立测试。旧文件不修改；新快照重新绑定新语料和标签，并保留输入指纹与继承记录。查看某题评价结果后，不得在其他快照里重新称其为未见题。
- 只有标签核对，没有用测试题运行模型或调参；测试清单记录运行次数为0。公共问题仍可能存在预训练污染，不能宣称对模型绝对未见。

## 接下来

固定这批数据，建立2,451条语料的新索引，在100道开发题上完成BM25、Dense、RRF、RRF＋Reranker对照。其中78道计检索指标，22道保留用于后续追问/拒答评价。之后批量生成并审核回答；方案固定后再运行50道保留测试。

本轮只需看上述三个开发样例的 `query`、`answerability`、`expected_answer_points`、`scope_note`。重点掌握“有证据可答、需要补用户信息、缺知识证据”三种状态；无需逐行读构建器，也无需手动补录数据。
