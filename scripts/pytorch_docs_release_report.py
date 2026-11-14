"""从冻结验收记录生成交付报告；按实际回答状态核对裁判合同，不调用模型。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/pytorch_docs_release_v1")
    args = parser.parse_args()
    base = root / args.results
    plan = json.loads((base / "frozen_plan.json").read_text(encoding="utf-8"))
    dev = json.loads((base / "development/summary.json").read_text(encoding="utf-8"))
    raw = json.loads((base / "test/summary.json").read_text(encoding="utf-8"))
    rows = read_jsonl(base / "test/retrieval.jsonl")
    answers = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (base / "test/answers").glob("*.json")}
    judgments = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((base / "test/judgments").glob("*.json"))]
    audits = read_jsonl(base / "test/assistant_audit.jsonl")
    freeze = json.loads((root / plan["config"]["test_freeze"]).read_text(encoding="utf-8"))
    if freeze["status"] != "evaluation_completed" or sha(root / freeze["test_file"]) != freeze["test_sha256"]:
        raise ValueError("正式测试状态或题目指纹不一致。")
    if len(rows) != 50 or set(answers) != {row["question"]["id"] for row in rows}:
        raise ValueError("正式测试记录不完整。")
    verified = []
    for judgment in judgments:
        status = answers[judgment["question_id"]].get("generation", {}).get("structured_output", {}).get("status")
        verdict = judgment.get("decision", {}).get("verdict")
        valid = judgment["valid"] and (verdict in {"supported", "unsupported", "uncertain"} if status == "answered" else verdict == "not_applicable")
        verified.append({"question_id": judgment["question_id"], "actual_status": status,
            "raw_local_valid": judgment["valid"], "judge_contract_valid": bool(valid), "verdict": verdict,
            "reason": "matches_predeclared_contract" if valid else "nonanswer_verdict_conflict_or_invalid_output"})
    accepted_ids = {item["question_id"] for item in verified if item["judge_contract_valid"]}
    actual_answered = {qid for qid, record in answers.items() if record.get("generation", {}).get("structured_output", {}).get("status") == "answered"}
    support_counts = Counter(item["decision"]["verdict"] for item in judgments if item["question_id"] in accepted_ids & actual_answered)
    proof = {"purpose": "reporting audit under original judge rule, no model/label/parameter changes",
        "test_questions": len(rows), "actual_answered": len(actual_answered),
        "judge_contract_valid": len(accepted_ids), "judge_contract_conflicts": len(judgments)-len(accepted_ids),
        "judge_answered_verdicts": dict(support_counts), "assistant_audited": len(audits),
        "overall_factual_accuracy": "not_established", "raw_summary_sha256": sha(base / "test/summary.json"),
        "report_code_sha256": sha(Path(__file__)), "note": "原始summary的answered_verdicts按裁判自身verdict筛选，会误把部分拒答算入；本文件按实际generation状态及既定合同纠正分母。原始输出保留。"}
    (base / "test/verified_summary.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (base / "test/judge_contract_audit.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False)+"\n" for item in verified), encoding="utf-8")
    service_path = base / "service_acceptance.json"
    service = json.loads(service_path.read_text(encoding="utf-8")) if service_path.exists() else None
    answer_metrics = {key: value for key, value in raw["answers"].items() if key != "model_judge"}
    consolidated = {"status": "completed_with_known_limits", "test_consumed": True,
        "development": dev, "test": {"retrieval": raw["retrieval"], "answers": answer_metrics, "judge_audit": proof},
        "service_acceptance": service, "frozen_plan_sha256": sha(base / "frozen_plan.json"),
        "canonical_report": "reports/pytorch_docs_release_report_v1.md", "not_factual_accuracy": True}
    (base / "summary.json").write_text(json.dumps(consolidated, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    summary = raw["retrieval"]
    lines = ["# DevTrace-RAG 第一版冻结验收", "", "## 两步完成了什么", "",
        "第一步：固定2,451条语料和100道开发题；候选从每路5条扩大到20条，重排后保留3条种子，再按正文显式参考、同章节相邻块和候选排名补充，最多6条、4096文档tokens。不改写原文，不读取标准证据来选正文。",
        "第二步：根据事先写好的开发门槛选择方案，冻结源码、模型权重、环境与参数，再一次性运行50道来源/主题隔离测试。包含的旧测试子集也已标记消耗。测试后未调整检索、模型或提示词。", "",
        "## 固定开发数据上的改动", "", "| 指标 | 浅候选基线 | 深候选与证据组装 |", "| --- | ---: | ---: |"]
    old = dev["retrieval"]["methods"]["RRF+Reranker"]
    new = dev["retrieval"]["methods"]["DeepReranker"]
    for label, key in [("候选召回", "candidate_recall"), ("Recall@3", "recall_3"), ("MRR@3", "mrr_3"), ("完整证据@3", "evidence_set_hit_3")]:
        lines.append(f"| {label} | {old[key]:.3f} | {new[key]:.3f} |")
    lines += [f"| 最终上下文完整证据 | {old['evidence_set_hit_3']:.3f}（3条） | {dev['retrieval']['context']['complete_context']:.3f}（最多6条） |", "",
        "上下文指标使用更大条数预算，不能把它当成相同Top-3排序收益；开发集没有出现MRR改善，候选覆盖收益也不自动变成最终排序收益。", "",
        "## 封存测试结果", "", f"50道题中{summary['scored']}道有标准证据，{summary['excluded']}道保留评价澄清/知识缺口，不计检索Recall。", "",
        "| 方法 | Recall@3 | MRR@3 | 完整证据@3 | 候选召回 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, values in summary["methods"].items():
        lines.append(f"| {name} | {values['recall_3']:.3f} | {values['mrr_3']:.3f} | {values['evidence_set_hit_3']:.3f} | {values['candidate_recall']:.3f} |")
    lines += ["", f"最终最多6条上下文：完整证据命中{summary['context']['complete_context']:.3f}（{round(summary['context']['complete_context']*summary['scored'])}/{summary['scored']}）；平均{summary['mean_document_tokens']:.1f}个文档tokens。",
        "对相同Top-3口径，深候选提高了该批完整证据覆盖；Dense的MRR仍略高，不能说新方案所有指标都最优。", "",
        "## 回答与裁判", "", f"50条回答中API失败{raw['answers']['api_failed']}条，字段通过{raw['answers']['schema_valid']}条，编号通过{raw['answers']['numbering_valid']}条。", "",
        "| 预期行为 | 数量 | 实际状态 |", "| --- | ---: | --- |"]
    for name, item in raw["answers"]["by_expected_behavior"].items():
        lines.append(f"| {name} | {item['count']} | {json.dumps(item['observed'], ensure_ascii=False)} |")
    lines += ["", f"辅助裁判使用同一个Qwen模型，非独立人工真值。按实际回答状态核对原有合同后，有{proof['judge_contract_conflicts']}条裁判输出跨字段矛盾，不能混进回答支持率；实际answered为{len(actual_answered)}条，剩余可用回答裁判分布为{json.dumps(dict(support_counts), ensure_ascii=False)}。",
        f"助手另审核{len(audits)}条风险与对照记录，发现部分泛求文档不能替代有效澄清，裁判也会把空answer描述成完整回答。没有计算总体事实正确率。原始模型输出、裁判和统计保留，纠正统计口径不是测试后调参。", "",
        "## 输入、调用、输出", "",
        "- 配置：configs/pytorch_docs_release_config_v1.json；运行参数：configs/devtrace_runtime.json。",
        "- 调用：pytorch_docs_evaluate_release.py → ResidentRetriever → BM25/Dense → RRF → rerank_documents() → EvidenceAssembler.assemble() → complete_context() → 冻结后测试与辅助裁判。",
        "- 结果：results/pytorch_docs_release_v1/development/与test/；正式辅助裁判读数见test/verified_summary.json，原始读数见test/summary.json。",
        "- 冻结：frozen_plan.json、source_snapshot/与test_freeze_before_evaluation.json；当前消费状态见data/eval/pytorch_docs_test_freeze_v4.json。",
        "- 启动、复现、演示、简历表述：docs/pytorch_docs_release_guide_v1.md。", "",
        "## 学什么、怎么掌握", "",
        "### 1. 召回、排序和证据组装是三个阶段", "",
        "先比较development/summary.json中浅候选与DeepReranker的candidate_recall，再比较evidence_set_hit_3和context.complete_context。候选有了而前三没选中，是排序瓶颈；扩展正文后才齐，是上下文预算带来的收益。随后读development/retrieval.jsonl的assembly.decisions，看每条正文为什么进入、用了多少tokens。",
        "需要能独立指出收益发生在哪个阶段，不能把最多6条的覆盖率包装成Top-3收益。实现只看src/devtrace/retrieval/evidence.py的assemble()，理解条数、token预算、去重和来源追踪即可。", "",
        "### 2. 评价分区和冻结必须能落实到文件", "",
        "按frozen_plan.json → test_freeze_before_evaluation.json → 当前test_freeze_v4.json的顺序读，核对冻结策略、输入指纹、消费时间和完成状态。旧测试题在新集合中被观察后，也不能重新称为未见题。",
        "需要能解释开发集负责选择方案、保留测试负责一次验收；若看过测试后继续优化，必须承认已使用，并准备新的独立数据。", "",
        "### 3. 结构通过、行为合适和结论有据分开检查", "",
        "选一条test/answers记录，依次读query、documents、generation.structured_output和evaluation.machine_checks。查answer的关键句是否被对应编号正文直接支持，再查是否覆盖核心问题；若是澄清，看问题是否具体且没有重复已知信息。",
        "再对照test/assistant_audit.jsonl的finding。需要能区分合理拒答、未完成任务、无据补充和格式错误，不要求逐行阅读辅助调度代码。", "",
        "### 4. 模型裁判也必须被审核", "",
        "对照test/judgments、test/judge_contract_audit.jsonl和test/verified_summary.json，查看裁判是否对空回答给出了supported，以及理由是否描述了实际不存在的句子。字段类型合法不保证跨字段合同或评价结论正确。",
        "需要能说明同模型裁判有相关偏差，它的supported计数不是事实正确率；检查实际生成状态和统计分母，保留unknown，不偷偷把无效结果改成通过。", "",
        "### 5. 复现的是冻结方案，不是相似的运行命令", "",
        "先读frozen_plan.json中的运行参数、包版本和模型SHA，再读启动配置和source_snapshot/manifest.json。启动后由health和运行记录确认索引、设备与证据数量。",
        "需要能说明哪些参数改变后旧分数不能沿用，哪些是记录、下载或调度层的运维修复。无需背完整环境安装命令。", "",
        "## 开销与结论边界", "",
        f"测试生成调用P50={raw['answers']['generation_seconds_p50']:.2f}秒，P95={raw['answers']['generation_seconds_p95']:.2f}秒；这是最多3路批量调用中的单次生成耗时，不含检索、加载和裁判，不是网页端到端延迟或QPS测试。",
        "- 本机使用CPU Embedding和GPU FP16重排；当前为Windows本地单进程服务，未验收跨平台部署、鉴权或多用户负载。",
        "- 标签由助手审核，替代证据未穷尽；来源/主题隔离不排除模型预训练见过公共资料。",
        "- 文档版本提示不是兼容性证明；无据补充、澄清质量和部分公式抽取重复仍是已知限制。",
        "- 没有训练或微调模型，没有发布原始文档或模型权重；投递材料只能引用本报告限定口径的实际结果。"]
    report = root / "reports/pytorch_docs_release_report_v1.md"
    if service:
        lines += ["", "## 实际服务接入验收", "",
            f"另用已知开发问题完成一次真实HTTP请求：2,451条索引、每路{service['candidate_depth']}候选、{service['context_documents']}条最终正文、{service['document_tokens']}文档tokens；字段通过、模型复用、会话保存和记录下载均通过。单次请求{service['http_seconds']:.2f}秒，不是延迟分布。",
            "记录见results/pytorch_docs_release_v1/service_acceptance.json。临时问答记录已自动清理，模型与测试参数未改变；该请求不是新的一次独立测试。"]
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(proof, ensure_ascii=False, indent=2))
    print("Report:", report)


if __name__ == "__main__":
    main()
