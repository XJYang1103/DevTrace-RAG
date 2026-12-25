"""
完整会话档案：追加原文，独立保存派生状态；窗口裁剪不删除历史。
    负责把对话和任务状态保存到 SQLite，并在需要时读出来。
"""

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
# 读取、保存 任务状态state
    def load_state(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT state FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        return json.loads(row["state"]) if row else None
    
    def save_state(self, session_id, state):
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES (?,?) ON CONFLICT(session_id) DO UPDATE SET state=excluded.state",
                        (session_id, json.dumps(state, ensure_ascii=False)))

    # 根据提供的session_id，先把问题存放到数据库中。
    # 然后再返回turn（本次是第几轮对话）
    def begin_turn(self, session_id, task_id, query, output_path=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            turn = db.execute("SELECT COALESCE(MAX(turn),0)+1 FROM turns WHERE session_id=?", (session_id,)).fetchone()[0]
            db.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?)",
                        (session_id, turn, task_id, query, "", "pending", str(output_path) if output_path else None,
                        datetime.now(timezone.utc).isoformat()))
        return turn

    # 根据session_id，和由begin得到的turn，找到对应的记录
    # 把记录表里面的assistant字段，补充上补充llm回答，更新最终状态（之前可能证据不够，导致是拒答状态）
    def finish_turn(self, session_id, turn, assistant, status, task_id):
        with self.connect() as db:
            db.execute("UPDATE turns SET assistant=?,status=?,task_id=? WHERE session_id=? AND turn=?",
                        (assistant, status, task_id, session_id, turn))

    # turns()：读取符合条件的对话记录，按轮次从早到晚返回。
    # 取出第brfore轮之前的对话历史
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


# 打开网页的时候，打开对应数据库，按照limit，在页面最多显示50条历史记录
def load_archived_session(path, limit=50):
    """网页恢复显示与模型上下文分别限量；只读本会话，不向模型发送全部档案。"""
    # key是session_id，把会话文件路径 当做是会话id
    key = str(Path(path).resolve())
    store = MemoryStore(Path(path).parent / "history.sqlite3")

    state = store.load_state(key)
    if state is None:
        return None
    # 此时turn函数的befor默认是none，所以返回全部的对话记录
    rows = store.turns(key) 

    return {"schema_version": 2, "context_policy": "managed", "user_environment": state.get("environment", {}),
            "turns": [{"turn": row["turn"], "query": row["query"], "assistant": row["assistant"],
                        "status": row["status"]} for row in rows[-limit:]],
            "total_turns": len(rows), "display_limit": limit, "task_id": state["task_id"]}
