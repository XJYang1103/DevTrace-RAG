"""验证持久化、跨窗口回查、状态来源、任务隔离与输入预算；不调用模型。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from devtrace.context_history import ManagedContext, measure
from devtrace.conversation import merge_environment
from devtrace.memory_store import load_archived_session


class ContextHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "session.json"
        self.settings = json.loads((ROOT / "configs/Final_context_history.json").read_text(encoding="utf-8"))

    def manager(self, path=None):
        return ManagedContext(path or self.path, self.settings)

    def add(self, manager, query, updates=(), environment=None, reset=False):
        manager.begin(query, None)
        manager.prepare(query)
        manager.accept({"task_updates": list(updates), "reset_task": reset}, environment or {})
        manager.finish({"status": "test_fixture", "clarification": "构造回复，不是用户实际操作"})

    def test_archive_survives_window_and_restart_and_full_code_recall(self):
        m = self.manager()
        code = "原始训练代码：\n```python\ntotal_loss = 0\nfor batch in loader:\n    loss = model(batch).sum()\n    total_loss += loss\n```"
        self.add(m, code, [{"kind": "code", "quote": "total_loss += loss"}])
        for i in range(30):
            self.add(m, f"第{i+2}次补充：" + "仍在讨论同一故障，没有新的执行结果。" * 8)
        restarted = self.manager()
        restarted.begin("最开始那段训练代码怎么改？", None)
        recent, memory, view = restarted.prepare(restarted.query)
        self.assertEqual(len(restarted.store.turns(restarted.key)), 32)
        self.assertLessEqual(measure(recent), self.settings["recent_budget"])
        self.assertNotIn(1, [r["turn"] for r in recent])
        self.assertEqual(view["archive_recall"][0]["query"], code)
        self.assertTrue(restarted.state["summary"])
        self.assertGreater(restarted.state["compacted_through"], 0)
        self.assertEqual(restarted.store.get_turn(restarted.key, 1)["query"], code)
        shown = load_archived_session(self.path)
        self.assertEqual(shown["total_turns"], 32)

    def test_source_quotes_and_environment_precedence(self):
        m = self.manager()
        self.add(m, "我试过empty_cache，没有改善。", [
            {"kind": "attempt", "quote": "我试过empty_cache，没有改善。"},
            {"kind": "attempt", "quote": "用户已经执行detach并解决"}])
        self.assertEqual(len(m.state["facts"]), 1)
        env = merge_environment({"pytorch_version": "2.5.1", "os": "Linux"},
            {"pytorch_version": "2.7.1"}, {"pytorch_version": {"value": "2.6.0", "evidence": "2.6.0"}})
        self.assertEqual(env["pytorch_version"], "2.7.1")
        self.assertEqual(env["os"], "Linux")
        self.assertEqual(env["field_sources"]["pytorch_version"], "current_cli")

    def test_task_and_session_isolation(self):
        m = self.manager()
        self.add(m, "旧任务GPU报错", [{"kind": "goal", "quote": "旧任务GPU报错"}])
        self.add(m, "换个任务，只看CPU数据加载", [{"kind": "goal", "quote": "只看CPU数据加载"}], reset=True)
        m.begin("最开始是什么问题", None)
        recent, _, _ = m.prepare(m.query)
        self.assertEqual(m.state["task_id"], 2)
        self.assertEqual(len(recent), 1)
        self.assertNotIn("旧任务", json.dumps(recent, ensure_ascii=False))
        other = self.manager(self.path.parent / "other.json")
        self.assertEqual(other.store.turns(other.key), [])
        self.assertEqual(len(m.store.turns(m.key)), 3)

    def test_budget_does_not_erase_raw_messages_or_modify_evidence(self):
        m = self.manager()
        raw = "用户长代码" * 3000
        self.add(m, raw)
        m.begin("继续", None)
        m.prepare(m.query)
        messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": json.dumps({
            "current_question": "继续", "environment": {}, "history": [{"query": raw}],
            "history_context": {}, "task_memory": {}}, ensure_ascii=False)}]
        fitted = m.fit_rewrite(messages)
        self.assertLessEqual(measure(fitted), self.settings["rewrite_input_budget"])
        self.assertEqual(m.store.get_turn(m.key, 1)["query"], raw)
        base = [{"role": "system", "content": "规则"}, {"role": "user", "content": "[1] 官方证据正文"}]
        generated = m.build_generation(base, "继续")
        self.assertTrue(generated[1]["content"].startswith(base[1]["content"]))
        self.assertLessEqual(measure(generated) + self.settings["generation_contract_reserve"], self.settings["generation_input_budget"])


if __name__ == "__main__":
    unittest.main()
