"""固定构造长会话：历史保留与上下文长度对照；可选真实改写API，不宣称回答准确率。"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter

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
    parser.add_argument("--benchmark", action="store_true", help="六组构造长会话，三策略真实改写与历史回忆对照")
    args = parser.parse_args()
    if args.benchmark:
        return benchmark(ROOT / args.output_dir)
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


def benchmark(out):
    """控制历史输入，测改写与回忆；预设摘录不用于评价自动提取，未执行知识库检索。"""
    from Final_generate import generate_answer, load_api_settings
    out.mkdir(parents=True, exist_ok=True)
    settings_path = ROOT / "configs/Final_context_history.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    api = load_api_settings(ROOT)
    fixtures = [
        ("code_loss", "code", "最初提供的代码：\n```python\ntotal_loss += loss\n```", "total_loss += loss", "最初代码里累计统计量的那一行是什么？", 10),
        ("code_outputs", "code", "最初提供的代码：\n```python\nsaved_outputs.append(output)\n```", "saved_outputs.append(output)", "最开始那段代码保存输出的具体一行是什么？", 15),
        ("attempt_cache", "attempt", "我已经试过 torch.cuda.empty_cache()，结果是显存占用没有降低。", "显存占用没有降低", "之前我试过的显存释放操作结果是什么？", 10),
        ("attempt_batch", "attempt", "我把 batch_size 从 8 改为 4，结果是第三轮仍然报 OOM。", "第三轮仍然报 OOM", "之前调整批大小后，实际结果是什么？", 15),
        ("constraint_restart", "constraint", "当前限制：不能重启正在运行的训练任务。", "不能重启正在运行的训练任务", "继续排查，但先说出我最初给你的操作限制。", 10),
        ("constraint_version", "constraint", "当前限制：不能升级 PyTorch，也不能修改系统 CUDA。", "不能升级 PyTorch，也不能修改系统 CUDA", "继续讨论，先重复我最初明确的环境修改限制。", 15),
    ]
    scope = "6 constructed histories (10/15 prior turns), seeded gold task quotes, rewrite + history recall only; no retrieval, no diagnosis accuracy, no whole-session cost claim"
    manifest = {"scope": scope, "model": api["PARATERA_CHAT_MODEL"], "settings": settings,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__), settings_path, ROOT / "src/devtrace/context_history.py", ROOT / "src/devtrace/conversation.py"]},
                "fixtures": fixtures, "policies": ["full", "recent3", "managed"],
                "scoring": "literal reference span in input/answer; output must quote history verbatim; rule failure requires raw-answer review",
                "sampling": "one sample per case/policy; 3 workers; shuffled submission; latency includes API/network contention"}
    manifest_file = out / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
        # JSON将tuple还原为list，规范化后再比较。
        if json.loads(manifest_file.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
            raise ValueError("已有评测输入不同，请使用新的输出目录。")
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    jobs = []
    with tempfile.TemporaryDirectory(prefix="devtrace_history_benchmark_") as temp:
        for cid, kind, opening, anchor, query, depth in fixtures:
            for policy in ["full", "recent3", "managed"]:
                target = out / f"{cid}_{policy}.json"
                if target.exists():
                    continue
                m = ManagedContext(Path(temp) / f"{cid}_{policy}.json", settings)
                for number in range(depth):
                    text = opening if number == 0 else f"第{number + 1}轮补充：" + "仍在检查训练流程，没有新操作和新结果。" * 12
                    m.begin(text, None)
                    m.accept({"task_updates": [{"kind": kind, "quote": opening}] if number == 0 else []}, {})
                    m.finish({"status": "constructed", "clarification": "收到。建议仅供参考，尚未执行。"})
                m.begin(query, None)
                recent, memory, view = m.prepare(query)
                full = [{"query": r["query"], "assistant": r["assistant"]} for r in m.store.turns(m.key, before=m.turn)]
                jobs.append((cid, policy, query, anchor, full, recent, memory, view, m, target))

        def run(job):
            cid, policy, query, anchor, full, recent, memory, view, m, target = job
            record = {"id": cid, "policy": policy, "query": query, "expected_span": anchor}
            started = perf_counter()
            try:
                history = full if policy == "full" else full[-3:] if policy == "recent3" else recent
                rewrite_started = perf_counter()
                rewrite = rewrite_question(query, history, {},
                    lambda msgs: generate_answer(msgs, api, max_tokens=1536, json_mode=True),
                    task_memory=memory if policy == "managed" else None,
                    context_view=view if policy == "managed" else None,
                    message_filter=m.fit_rewrite if policy == "managed" else None)
                record.update(rewrite=rewrite, rewrite_seconds=perf_counter() - rewrite_started)
                if policy == "managed":
                    m.accept(rewrite, {})
                messages = [{"role": "system", "content": "你正在执行会话历史回忆测试。仅根据提供的用户历史回答当前问题。请逐字引用用户原话或代码，不解释原理，不猜测，不将助手建议当用户行为。找不到时回答‘历史信息不足’。只输出JSON，字段answer为字符串。"},
                            {"role": "user", "content": json.dumps({"current_question": query}, ensure_ascii=False)}]
                if policy == "managed":
                    messages = m.build_generation(messages, query)
                else:
                    messages[1]["content"] += "\n用户历史：" + json.dumps(history, ensure_ascii=False)
                record["answer_messages"] = messages
                record["input_anchor_present"] = anchor in json.dumps(messages, ensure_ascii=False)
                answer_started = perf_counter()
                response = generate_answer(messages, api, max_tokens=512, json_mode=True)
                record.update(response=response, answer_seconds=perf_counter() - answer_started)
                parsed = json.loads(response["answer"])
                record["answer_correct"] = anchor in parsed.get("answer", "")
                record["rewrite_unnecessary_clarification"] = bool(rewrite.get("needs_clarification"))
                record["rewrite_fallback"] = rewrite.get("status") == "fallback_original_query"
                ru = usage(rewrite)
                au = usage({"generation": response})
                record["tokens"] = {k: ru[k] + au[k] for k in ru}
                record["context_management"] = m.stats
            except Exception as error:
                record.update(error=str(error), answer_correct=False)
            record["elapsed_seconds"] = perf_counter() - started
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            return cid, policy, record.get("answer_correct"), record.get("error")

        random.Random(42).shuffle(jobs)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in as_completed([pool.submit(run, job) for job in jobs]):
                print(future.result(), flush=True)
    records = [json.loads((out / f"{f[0]}_{p}.json").read_text(encoding="utf-8"))
               for f in fixtures for p in ["full", "recent3", "managed"]]
    summary = {"scope": scope, "model": api["PARATERA_CHAT_MODEL"], "policies": {}}
    for policy in ["full", "recent3", "managed"]:
        rows = [r for r in records if r["policy"] == policy]
        ok = [r for r in rows if "error" not in r]
        summary["policies"][policy] = {
            "cases": len(rows), "completed": len(ok), "errors": len(rows)-len(ok),
            "input_anchor_present": sum(r.get("input_anchor_present", False) for r in rows),
            "answer_correct": sum(r.get("answer_correct", False) for r in rows),
            "rewrite_unnecessary_clarifications": sum(r.get("rewrite_unnecessary_clarification", False) for r in rows),
            "rewrite_fallbacks": sum(r.get("rewrite_fallback", False) for r in rows),
            "mean_input_tokens": sum(r["tokens"]["input_tokens"] for r in ok)/len(ok) if ok else None,
            "mean_output_tokens": sum(r["tokens"]["output_tokens"] for r in ok)/len(ok) if ok else None,
            "mean_seconds": sum(r["elapsed_seconds"] for r in ok)/len(ok) if ok else None}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
