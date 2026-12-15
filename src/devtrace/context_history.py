"""managed上下文：完整档案＋任务原话＋预算窗口＋摘录压缩＋原文回查。"""

from copy import deepcopy
import json
from pathlib import Path
import re

from devtrace.memory_store import MemoryStore


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def measure(value):
    # 不冒充Qwen分词器：用UTF-8字节作保守长度估算，实际API tokens另记。
    return len((value if isinstance(value, str) else encoded(value)).encode("utf-8"))


def pack(items, budget):
    selected = []
    for item in items:
        if measure(selected + [item]) <= budget:
            selected.append(item)
    return selected


class ManagedContext:
    def __init__(self, session_path, settings, legacy=None, db_path=None):
        self.key = str(Path(session_path).resolve())
        self.store = MemoryStore(db_path or Path(session_path).parent / "history.sqlite3")
        self.settings = settings

        #恢复当前任务状态
        self.state = self.store.load_state(self.key)
        if self.state is None:
            self.state = {"task_id": 1, "environment": (legacy or {}).get("user_environment", {}),
                            "facts": [], "summary": [], "compacted_through": 0, "evidence_catalog": []}
            # 只迁移已知会话记录，有原运行文件时恢复完整原文；不扫描其他会话。
            for row in (legacy or {}).get("turns", []):
                full = row
                p = Path(row.get("output") or "")
                if p.is_file():
                    full = json.loads(p.read_text(encoding="utf-8"))
                query = full.get("query", row["query"])
                assistant = full.get("generation", {}).get("answer", row.get("assistant", ""))
                turn = self.store.begin_turn(self.key, 1, query, row.get("output"))
                self.store.finish_turn(self.key, turn, assistant, "imported_legacy", 1)
            self.store.save_state(self.key, self.state)
        self.turn = None
        self.stats = {"policy": "managed", "length_unit": "utf8_bytes_estimate_not_provider_tokens",
                        "compaction_model_calls": 0, "archive_database": str(self.store.path),
                        "task_id": self.state["task_id"]}
        self.recalled = []

    @property
    def environment(self):
        return self.state.get("environment", {})

# 1.恢复完状态后，先归档问题
    def begin(self, query, output_path):
        self.query = query
        self.turn = self.store.begin_turn(self.key, self.state["task_id"], query, output_path)
        return self.turn

    def _rows(self):
        return self.store.turns(self.key, self.state["task_id"], before=self.turn)

    def _select(self, query, rows):
        requested = {int(n) for n in re.findall(r"第\s*(\d+)\s*[轮条]", query)}
        if re.search(r"最开始|第一段|最初|first|earliest", query, re.I) and rows:
            requested.add(rows[0]["turn"])
        tokens = set(re.findall(r"[a-zA-Z_][\w.]{2,}", query.lower()))
        wants_code = bool(re.search(r"代码|脚本|code|script", query, re.I))
        # 关键词/代码标记仅决定回查优先级，不把命中视为事实正确或根因确定。
        def priority(row):
            score = 100 if row["turn"] in requested else 0
            score += 3 * len(tokens & set(re.findall(r"[a-zA-Z_][\w.]{2,}", row["query"].lower())))
            score += 5 if wants_code and "```" in row["query"] else 0
            return score, row["turn"]
        chosen = sorted(rows, key=priority, reverse=True)
        return [row for row in chosen if priority(row)[0] > 0][:self.settings["recall_limit"]]

# 2. 为问题改写代词准备 近期历史窗口，是最值得先看的函数
    def prepare(self, query):
    # 调用turns获取之前的历史记录
        rows = self._rows()
    # 选择近期窗口
        recent = []
        #只取最后的recent_turn_cap（默认是6），参数放在configs\Final_context_history.json里
        for row in reversed(rows[-self.settings["recent_turn_cap"]:]):
            item = {"turn": row["turn"], "query": row["query"], "assistant": row["assistant"]}
            if measure([item] + recent) <= self.settings["recent_budget"]:
                recent.insert(0, item)
            else:
                break

        # 假如当前是第16轮，近期上线是6
        # recent_ids（近期窗口）：10 ~ 16 
        # older（其余记录） ： 1~ 15
        recent_ids = {r["turn"] for r in recent}
        older = [row for row in rows if row["turn"] not in recent_ids] #row代表一个历史记录对象

# 3.压缩old：当old长度大于compact_threshold时
        compact = older and measure(older) >= self.settings["compact_threshold"]
        if compact:
            # 表示从old的最后一个记录的turn（轮次），开始下一个上下文。
            through = older[-1]["turn"]
            if through > self.state["compacted_through"]:
                # 3.1 优先收集"重要原话"（就是任务状态里面的 fact[]里面记录的）
                # 把在fact里的重要信息放在note的前面
                notes = [{"kind": f["kind"], "quote": f["quote"], "turn": f["turn"]}
                        for f in reversed(self.state["facts"]) if f["turn"] <= through and f["active"]]
                # 3.2 known查找有哪些记录做过摘要（改写代词的时候顺便生成摘要）
                # 3.2然后把没有做过摘要的记录，取前180个字符作为摘要，压缩存储
                known = {n["turn"] for n in notes}
                notes += [{"kind": "user_excerpt", 
                            "quote": row["query"][:180],  # 180
                            "turn": row["turn"],
                            "excerpt_only": True} for row in reversed(older) if row["turn"] not in known]

                self.state["summary"] = pack(notes, self.settings["summary_budget"]) #在预算内选取摘录
                self.state["compacted_through"] = through
                self.store.save_state(self.key, self.state)
                self.stats["compaction_triggered"] = True  # 记录本轮触发过压缩

        self.recalled = self._select(query, older)
        self.recalled_view = self._recall_view(self.recalled)
        self.stats.update({"archived_turns_before_request": len(self.store.turns(self.key, before=self.turn)),
                            "recent_turns": [r["turn"] for r in recent],
                            "recent_units": measure(recent), "compacted_through": self.state["compacted_through"],
                            "summary_units": measure(self.state["summary"]),
                            "recalled_turns": [r["turn"] for r in self.recalled]})
        # task_memory供现有结构化改写复用；上下文视图单独传摘要和回查，不塞整个档案。
        facts = self._facts_view(query)
        grouped = {}
        for f in facts:
            grouped.setdefault(f["kind"], []).append({"quote": f["quote"], "turn": f["turn"]})
        memory = {"turn_count": (self.turn or 1) - 1, "facts": grouped,
                    "evidence_catalog": self.state["evidence_catalog"][-12:]}
        fact_quotes = {f["quote"] for f in facts}
        view = {"summary": [n for n in self.state["summary"] if n["quote"] not in fact_quotes],
                "archive_recall": self.recalled_view, "source": "user_history_not_official_evidence"}
        return recent, memory, view

    def _facts_view(self, query):
        facts = [f for f in reversed(self.state["facts"]) if f["active"]]
        # 当前目标/约束优先；相关性不是按用户身份跨会话搜索。
        facts.sort(key=lambda f: (f["kind"] not in {"goal", "constraint"}, -f["turn"]))
        return pack(facts, self.settings["state_budget"])

    def _recall_view(self, rows):
        result = []
        for row in rows:
            item = {"turn": row["turn"], "query": row["query"], "source": "archived_user_message"}
            if measure(result + [item]) <= self.settings["recall_budget"]:
                result.append(item)
            else:
                result.append({"turn": row["turn"], "query": row["query"][:240],
                                "excerpt_only": True, "source": "archived_user_message"})
        return pack(result, self.settings["recall_budget"])

    def accept(self, decision, environment):
        if decision.get("reset_task"):
            self.state = {"task_id": self.state["task_id"] + 1, "environment": {}, "facts": [],
                            "summary": [], "compacted_through": 0, "evidence_catalog": []}
            self.recalled = []
            self.recalled_view = []
        for observation in decision.get("task_updates", []):
            kind, quote = observation["kind"], observation["quote"]
            if not quote or quote not in self.query:
                continue
            if kind in {"goal", "code"}:
                self.state["summary"] = [n for n in self.state["summary"] if n["kind"] != kind]
                for f in self.state["facts"]:
                    if f["kind"] == kind:
                        f["active"] = False
            self.state["facts"].append({"kind": kind, "quote": quote, "turn": self.turn,
                                        "active": True, "source": "user_quote_not_verified_diagnosis"})
        self.state["environment"] = deepcopy(environment)
        ids = set(decision.get("recall_turns", []))
        extra = [r for r in self._rows() if r["turn"] in ids]
        by_turn = {r["turn"]: r for r in self.recalled + extra}
        self.recalled = list(by_turn.values())[-self.settings["recall_limit"]:]
        self.recalled_view = self._recall_view(self.recalled)
        self.stats["task_id"] = self.state["task_id"]
        self.stats["recalled_turns"] = [r["turn"] for r in self.recalled]

    def add_documents(self, documents):
        for doc in documents:
            self.state["evidence_catalog"] = [e for e in self.state["evidence_catalog"] if e["id"] != doc["id"]]
            self.state["evidence_catalog"].append({"id": doc["id"], "version": doc.get("software_version", "unknown"),
                                                    "title": doc.get("document_title", ""), "turn": self.turn})
        self.state["evidence_catalog"] = self.state["evidence_catalog"][-12:]

    def fit_rewrite(self, messages):
        messages = deepcopy(messages)
        data = json.loads(messages[1]["content"])
        # 当前问题和显式环境不能静默截断；超预算先删除可回查的历史视图。
        history = data.get("history", [])
        context = data.get("history_context", {})
        memory = data.get("task_memory", {})
        pools = [(history, 0), (context.get("summary", []), -1),
                (context.get("archive_recall", []), -1)]
        pools += [(items, -1) for items in memory.get("facts", {}).values()]
        for items, position in pools:
            while items and measure(messages) > self.settings["rewrite_input_budget"]:
                items.pop(position)
                messages[1]["content"] = encoded(data)
                self.stats["rewrite_items_omitted"] = self.stats.get("rewrite_items_omitted", 0) + 1
        if measure(messages) > self.settings["rewrite_input_budget"]:
            raise ValueError("当前问题和规则超过改写输入预算，请缩短问题或调整managed配置。原文已归档。")
        self.stats["rewrite_input_units"] = measure(messages)
        return messages

    def build_generation(self, messages, query):
        messages = deepcopy(messages)
        reserve = self.settings["generation_contract_reserve"]
        base = measure(messages)
        if base + reserve > self.settings["generation_input_budget"]:
            raise ValueError("问题与证据超过managed生成输入预算；未静默裁剪证据，请调整预算。")
        candidates = self._facts_view(query) + self.recalled_view
        seen = {f["quote"] for f in candidates if "quote" in f}
        candidates += [n for n in self.state["summary"] if n["quote"] not in seen]
        history = pack(candidates, min(self.settings["generation_history_budget"],
                                        self.settings["generation_input_budget"] - base - reserve))
        if history:
            suffix = "\n\n历史任务上下文（不是官方证据；用户报告不代表已证实根因，助手建议不代表已执行；当前环境以上方显式字段为准，勿沿用历史旧版本）：\n" + encoded(history)
            if measure(messages) + measure(suffix) + reserve <= self.settings["generation_input_budget"]:
                messages[1]["content"] += suffix
        self.stats.update({"generation_input_units": measure(messages),
                            "generation_contract_reserve": reserve, "history_items_for_generation": len(history)})
        return messages

    def finish(self, payload):
        decision = payload.get("generation", {}).get("structured_output") or {}
        assistant = "\n".join(x for x in [decision.get("answer", payload.get("clarification", "")),
                            "; ".join(decision.get("missing_information", []))] if x)
        self.store.finish_turn(self.key, self.turn, assistant, payload["status"], self.state["task_id"])
        self.store.save_state(self.key, self.state)
        self.stats["archived_turn_count"] = len(self.store.turns(self.key))
        payload["context_management"] = deepcopy(self.stats)

    def fail(self, error):
        self.store.finish_turn(self.key, self.turn, "", "failed: " + str(error), self.state["task_id"])
