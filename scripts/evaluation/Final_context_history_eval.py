"""固定构造长会话：历史保留与上下文长度对照；可选真实改写API，不宣称回答准确率。"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from devtrace.context_history import ManagedContext, measure
from devtrace.conversation import rewrite_question


def usage(record):
    u = record.get("generation", {}).get("usage") or {}
    return {"input_tokens": u.get("input_tokens", u.get("prompt_tokens", 0)),
            "output_tokens": u.get("output_tokens", u.get("completion_tokens", 0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/Final_context_history_v1")
    parser.add_argument("--live", action="store_true", help="对一个场景的三种历史策略实际调用改写API")
    parser.add_argument("--entry", action="store_true", help="真实常驻RAG入口连续两轮检索生成")
    args = parser.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((ROOT / "configs/Final_context_history.json").read_text(encoding="utf-8"))
    fixtures = [
        {"id": "loss_code", "query": "请找回最开始那段代码，指出累计统计量的那一行。",
         "opening": "当前目标：检查训练统计量。代码如下：\n```python\ntotal_loss = 0\nfor batch in loader:\n    loss = model(batch).sum()\n    total_loss += loss\n```",
         "quote": "total_loss += loss", "kind": "code", "anchor": "total_loss += loss"},
        {"id": "failed_attempt", "query": "之前我试过的那个显存释放操作结果是什么？",
         "opening": "我已经试过 torch.cuda.empty_cache()，显存占用没有降低。",
         "quote": "我已经试过 torch.cuda.empty_cache()，显存占用没有降低。", "kind": "attempt", "anchor": "显存占用没有降低"},
        {"id": "constraint", "query": "继续讨论，但要遵守最初给出的操作限制。",
         "opening": "当前限制：不能更换PyTorch版本，也不能重启正在运行的训练任务。",
         "quote": "不能更换PyTorch版本，也不能重启正在运行的训练任务", "kind": "constraint", "anchor": "不能更换PyTorch版本"},
    ]
    rows, live_inputs = [], None
    with tempfile.TemporaryDirectory(prefix="devtrace_context_eval_") as temp:
        for case in fixtures:
            m = ManagedContext(Path(temp) / f"{case['id']}.json", settings)
            for number in range(15):
                text = case["opening"] if number == 0 else f"补充{number}：" + "仍在排查同一目标，没有新执行结果。请勿将助手建议记成已执行。" * 6
                m.begin(text, None)
                m.prepare(text)
                updates = [{"kind": case["kind"], "quote": case["quote"]}] if number == 0 else []
                m.accept({"task_updates": updates}, {"pytorch_version": "2.5.1"})
                m.finish({"status": "constructed_fixture", "clarification": "收到，尚无新增实测结果。"})
            m.begin(case["query"], None)
            history, memory, view = m.prepare(case["query"])
            all_rows = m.store.turns(m.key, before=m.turn)
            full = [{"query": r["query"], "assistant": r["assistant"]} for r in all_rows]
            inputs = {"recent3": {"history": full[-3:]}, "full": {"history": full},
                      "managed": {"history": history, "task_memory": memory, "history_context": view}}
            rows.append({"id": case["id"], "constructed": True, "archived_previous_turns": len(all_rows),
                         "policy": {name: {"context_units": measure(value),
                                    "fixture_anchor_present": case["anchor"] in json.dumps(value, ensure_ascii=False)}
                                    for name, value in inputs.items()}, "context_management": m.stats})
            if live_inputs is None:
                live_inputs = (case, full, history, memory, view)
    summary = {"scope": "3 constructed 15-turn fixtures; anchor presence is not semantic accuracy or RAG answer quality",
               "length_unit": "UTF-8 bytes estimate; no provider-token saving claim", "cases": rows}
    (out / "replay.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.live:
        from Final_generate import generate_answer, load_api_settings
        api = load_api_settings(ROOT)
        case, full, recent, memory, view = live_inputs
        records = {}
        for name, history, task, context in [("recent3", full[-3:], None, None),
                                             ("full", full, None, None), ("managed", recent, memory, view)]:
            records[name] = rewrite_question(case["query"], history, {"pytorch_version": "2.5.1"},
                lambda messages: generate_answer(messages, api, max_tokens=1536, json_mode=True),
                task_memory=task, context_view=context)
        (out / "live_rewrites.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Live rewrite usage:", {name: usage(r) for name, r in records.items()}, flush=True)
    if args.entry:
        from devtrace.retrieval.runtime import ResidentRetriever
        from Final_query import main as run_query
        log = StringIO()
        results = []
        with redirect_stdout(log):
            runtime = ResidentRetriever(ROOT, device="cpu", reranker_device="cuda")
        try:
            for number, question in enumerate([
                "我在 PyTorch 2.5.1 和 CUDA 12.1、Linux 下，想理解 memory_allocated() 和 memory_reserved() 的区别。",
                "那它为什么不能通过 empty_cache() 全部释放？"], 1):
                path = out / f"entry_{number}.json"
                with redirect_stdout(log):
                    result = run_query(["--query", question, "--context-policy", "managed", "--rerank", "--generate",
                        "--session", str(out / "session.json"), "--output", str(path)], resident=runtime)
                results.append({"status": result["status"], "retrieval_query": result.get("retrieval_query"),
                                "environment": result["user_environment"], "context": result.get("context_management"),
                                "usage": usage(result)})
        finally:
            runtime.close()
            (out / "entry.log").write_text(log.getvalue(), encoding="utf-8")
        (out / "entry_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Entry status:", [r["status"] for r in results], flush=True)
    print(json.dumps({r["id"]: r["policy"] for r in rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
