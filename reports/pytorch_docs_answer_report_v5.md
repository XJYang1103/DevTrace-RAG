# pytorch_docs_answer_dev_v5 回答评价

复用保存的重排Top-3调用生成API；未重新检索、未重建索引、未运行保留测试。

计划100题，已保存100条；API失败0条；字段通过98条；编号通过98条。
机器检查不等于答案正确性、引用支持度或追问质量审核。

| 标签要求 | 题数 | 模型状态分布 |
| --- | ---: | --- |
| answer | 78 | {"answered": 74, "insufficient_evidence": 3, "generation_or_schema_failed": 1} |
| insufficient_evidence_in_current_corpus | 13 | {"insufficient_evidence": 13} |
| needs_clarification | 9 | {"needs_clarification": 6, "generation_or_schema_failed": 1, "insufficient_evidence": 2} |

与旧输出约定配对100题：旧字段通过98条，新字段通过98条。
问题和所选正文相同；提示词、JSON模式及状态约定一起变更，不能归因于单一改动，也不能视为事实正确率提升。数据仍是v4，v5指本轮回答输出策略及结果版本。

## 输入、调用、输出

- 输入：`results/pytorch_docs_rerank_dev_v4/topk.jsonl`、`excluded.jsonl` 与 `indexes/pytorch_docs_v4/corpus.jsonl`。
- 调用：pytorch_docs_evaluate_answers.py → build_messages() → complete_context() → 字段和引用编号检查 → 保存逐题记录。
- 生成只看到query与选中正文；gold、answerability、expected_answer_points不进入messages。
- 输出：`results/pytorch_docs_answer_dev_v5/answers/`、`summary.json`、`review_queue.jsonl`、`manifest.json`。

## 需要掌握与阅读入口

- 区分格式、行为与语义：看 `results/pytorch_docs_answer_dev_v5/summary.json` 的 schema_valid、numbering_valid、by_expected_behavior；这些不是事实正确率。
- 核对具体回答：看 `results/pytorch_docs_answer_dev_v5/answers/` 内的 generation.structured_output、documents、evaluation.question 与 citation_check。
- 定位待审核题：看 `results/pytorch_docs_answer_dev_v5/review_queue.jsonl` 的 needs_behavior_review 和 retrieved_complete_gold_set。标注未穷尽时也需检查替代证据。
- 需要看实现时只看本脚本machine_checks()，以及pytorch_docs_generate.py的complete_context()；无需逐行阅读辅助代码。
- 当前Schema区分answered、needs_clarification和insufficient_evidence；状态匹配仍不能证明追问具体或答案有依据。

## 结论边界

助手审核开发标签不是独立人工标注。检索标签不足不代表任何回答都错误；需要逐条检查结论与本轮正文。
未追加模型裁判调用；不将生成模型的自我判断当作独立评价。语义审核另存semantic_reviews.jsonl，未审核部分保持unknown。

## 怎么学、掌握到什么程度

### 先判断程序是否接受了输出

看`results/pytorch_docs_answer_dev_v5/summary.json`的schema_valid和numbering_valid，再到对应answers文件看validation_error与raw_output。字段通过说明符合当前输出约定，不能解释为事实正确。需要能区分API失败、JSON/字段失败、编号不一致。

### 再判断模型是否选择了合适的行为

按evaluation.question.answerability → generation.structured_output.status → missing_information的顺序阅读。需要用户补代码、报错或环境时应具体追问；问题清楚但文献不支持时应说明知识缺口。状态和标签一致只是待审核信号，还要看追问是否必要、具体。

### 最后判断结论与引用是否站得住

按query → documents → answer → citation_check阅读。将核心结论与其引用编号对应的正文核对；看正文是否直接支持、是否覆盖全部核心问题、是否擅自增加版本或API结论。不要用自己知道的常识替缺失证据补证明。

### 定位失败阶段，而不是只看均分

看machine_checks.retrieved_complete_gold_set，再看semantic_reviews.jsonl的groundedness、task_completion、citation_support和finding。所选正文缺关键内容，先检查检索/证据组装；正文已齐但答错或遗漏，检查生成。标注可能未穷尽替代证据，不能只凭gold没命中就断言无据。

本轮已有14条另存审核记录，其中12条内容审核；助手审核不是独立人工评价。未审核部分不计事实正确率。

学习完成标准：能指出一个结果的问题发生在哪一层，并给出对应字段或正文依据。无需逐行读批量调度、文件读写等辅助代码。

## 本轮结论与已做的修复

- 完整开发批次：100题均完成真实调用，API失败0；字段与编号通过仍为98/100，没有比旧轮提升。78道可答题中74道输出answered，不能解释为74道正确。
- 9道需澄清题中6道输出needs_clarification，2道仍被当成知识缺口，1道格式失败。状态选对后仍要检查有没有重复询问已知信息。
- 已审核14条记录：12条内容、2条格式，属于有目的的风险与对照选择，不是随机样本或独立人工审核。未审核内容不计算事实正确率。
- 审核发现，回答数量增加可能伴随无据补充；不能以提高answered比例作为优化目标。重点先定位缺关键正文、错误引用、先验补全和无效追问。

两条新格式失败都是Schema回显。完整批次结束后，已从生成提示中移除完整Schema定义，只保留紧凑字段约束，Pydantic校验继续保留。两条真实失败记录的定向回归均返回合法实例，另存在`results/pytorch_docs_answer_contract_fix/`。这不表示完整批次变成100/100，也不证明两题内容和行为选择正确。

本轮实际执行源码已按原manifest指纹归档到`results/pytorch_docs_answer_dev_v5/source_snapshot/`，用以区分完整批次的策略与后续修复。原始回答及分数未回写，50道保留测试仍未运行。

下一轮应优先处理证据召回与组装缺口，以及关键结论的支持度；不继续靠增加状态或盲目改提示词追求更高回答比例。固定完整方案后再做保留测试。
