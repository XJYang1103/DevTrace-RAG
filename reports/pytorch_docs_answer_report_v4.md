# v4 开发集回答评价

复用保存的重排Top-3调用生成API；未重新检索、未重建索引、未运行保留测试。

计划100题，已保存100条；API失败0条；字段通过98条；编号通过98条。
机器检查不等于答案正确性、引用支持度或追问质量审核。

| 标签要求 | 题数 | 模型状态分布 |
| --- | ---: | --- |
| answer | 78 | {"answered": 71, "insufficient_evidence": 5, "generation_or_schema_failed": 2} |
| insufficient_evidence_in_current_corpus | 13 | {"insufficient_evidence": 13} |
| needs_clarification | 9 | {"insufficient_evidence": 9} |

## 输入、调用、输出

- 输入：`results/pytorch_docs_rerank_dev_v4/topk.jsonl`、`excluded.jsonl` 与 `indexes/pytorch_docs_v4/corpus.jsonl`。
- 调用：pytorch_docs_evaluate_answers.py → build_messages() → complete_context() → 字段和引用编号检查 → 保存逐题记录。
- 生成只看到query与选中正文；gold、answerability、expected_answer_points不进入messages。
- 输出：`results/pytorch_docs_answer_dev_v4/answers/`、`summary.json`、`review_queue.jsonl`、`manifest.json`。

## 需要掌握与阅读入口

- 区分格式、行为与语义：看 `results/pytorch_docs_answer_dev_v4/summary.json` 的 schema_valid、numbering_valid、by_expected_behavior；这些不是事实正确率。
- 核对具体回答：看 `results/pytorch_docs_answer_dev_v4/answers/` 内的 generation.structured_output、documents、evaluation.question 与 citation_check。
- 定位待审核题：看 `results/pytorch_docs_answer_dev_v4/review_queue.jsonl` 的 needs_behavior_review 和 retrieved_complete_gold_set。标注未穷尽时也需检查替代证据。
- 需要看实现时只看本脚本machine_checks()，以及pytorch_docs_generate.py的complete_context()；无需逐行阅读辅助代码。
- 当前Schema只有answered和insufficient_evidence；追问是否具体、是否问到必要信息仍需语义审核。

## 结论边界

助手审核开发标签不是独立人工标注。检索标签不足不代表任何回答都错误；需要逐条检查结论与本轮正文。
未追加模型裁判调用；不将生成模型的自我判断当作独立评价。语义审核另存semantic_reviews.jsonl，未审核部分保持unknown。

## 本轮后续审核与下一步

实际生成模型为Qwen3.8-Flash；共100次生成调用，API报告输入138,702 tokens、输出17,423 tokens；没有追加模型裁判调用。字段与编号检查98/100通过，不是98%的答案正确率。

后续另审核12条风险与对照记录：10条核对内容和证据，2条核对格式错误；仍有90条未完成语义审核。助手审核不是独立人工验收，也不是随机样本，不能估计总体正确率。`summary.json`中的semantic_reviewed=0是机器阶段的记录；后续计数单独看`results/pytorch_docs_answer_dev_v4/review_summary.json`。

- **重点理解**：回答完整性、结论有据、引用定位、澄清是否具体是不同维度；answered状态不保证完整作答。
- **需要看什么**：看`results/pytorch_docs_answer_dev_v4/semantic_reviews.jsonl`的groundedness、task_completion、citation_support、finding；问题汇总看根目录`Bad case.md`的011至014。
- **需要能独立做什么**：结合某条answers记录的documents和generation，判断问题发生在检索、生成还是字段校验；无需逐行读批量脚本。
- **下一步实现**：区分缺用户信息与缺知识证据，约束无据补充和格式输出；保留本轮结果作为改进前基线，使用相同开发数据对照。保留测试题继续封存。
