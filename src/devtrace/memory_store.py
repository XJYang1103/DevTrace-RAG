"""完整会话档案：追加原文，独立保存派生状态；窗口裁剪不删除历史。"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


class MemoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL, turn INTEGER NOT NULL, task_id INTEGER NOT NULL,
                    query TEXT NOT NULL, assistant TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL, output_path TEXT, created_at TEXT NOT NULL,
                    PRIMARY KEY(session_id, turn));
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def load_state(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT state FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return json.loads(row["state"]) if row else None

    def save_state(self, session_id, state):
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES (?,?) ON CONFLICT(session_id) DO UPDATE SET state=excluded.state",
                       (session_id, json.dumps(state, ensure_ascii=False)))

    def begin_turn(self, session_id, task_id, query, output_path=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            turn = db.execute("SELECT COALESCE(MAX(turn),0)+1 FROM turns WHERE session_id=?", (session_id,)).fetchone()[0]
            db.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?)",
                       (session_id, turn, task_id, query, "", "pending", str(output_path) if output_path else None,
                        datetime.now(timezone.utc).isoformat()))
        return turn

    def finish_turn(self, session_id, turn, assistant, status, task_id):
        with self.connect() as db:
            db.execute("UPDATE turns SET assistant=?,status=?,task_id=? WHERE session_id=? AND turn=?",
                       (assistant, status, task_id, session_id, turn))

    def turns(self, session_id, task_id=None, before=None):
        sql, params = "SELECT * FROM turns WHERE session_id=?", [session_id]
        if task_id is not None:
            sql += " AND task_id=?"
            params.append(task_id)
        if before is not None:
            sql += " AND turn<?"
            params.append(before)
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql + " ORDER BY turn", params)]

    def get_turn(self, session_id, turn, task_id=None):
        rows = self.turns(session_id, task_id)
        return next((row for row in rows if row["turn"] == turn), None)


def load_archived_session(path, limit=50):
    """网页恢复显示与模型上下文分别限量；只读本会话，不向模型发送全部档案。"""
    key = str(Path(path).resolve())
    store = MemoryStore(Path(path).parent / "history.sqlite3")
    state = store.load_state(key)
    if state is None:
        return None
    rows = store.turns(key)
    return {"schema_version": 2, "context_policy": "managed", "user_environment": state.get("environment", {}),
            "turns": [{"turn": row["turn"], "query": row["query"], "assistant": row["assistant"],
                       "status": row["status"]} for row in rows[-limit:]],
            "total_turns": len(rows), "display_limit": limit, "task_id": state["task_id"]}
