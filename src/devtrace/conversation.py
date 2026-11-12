"""
1.有限会话状态、环境继承与追问改写；历史模型回答不是本轮证据。
把对话的历史记录保存在results\devtrace_sessions\memory.json，每次对话更新，但是只能保存有限数量的对话问答

2.多轮提问，将追问补全为独立检索问题：

上一轮：allocated 与 reserved 有什么区别？
本轮：Can empty_cache() release both of **those**?
    ↓ 改写
Can torch.cuda.empty_cache() release both memory_allocated
and memory_reserved in PyTorch?
    ↓
重新检索 → 重排 → 生成回答

- 环境继承：本轮没填的字段沿用历史；明确填写的新值覆盖旧值。
- 查询改写：补全“它们”等指代，不应提前编造答案。
- 重新取证：历史回答只用于理解指代，最终引用来自本轮检索。

3.流程
results/devtrace_sessions/memory.json
    ↓ load_session()
历史环境 + 最近几轮对话
    ↓ merge_environment()
本轮环境 environment
    ↓ rewrite_question()
独立问题 standalone_query
    ↓ 赋给 retrieval_query
混合检索 → 重排 → 生成
    ↓ save_session()
更新 memory.json

"""

import json
import os
from pathlib import Path
import tempfile

from pydantic import BaseModel, ConfigDict, model_validator


class RewriteDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    standalone_query: str
    needs_clarification: bool
    clarification: str

    @model_validator(mode="after")
    def check_branch(self):
        if self.needs_clarification:
            if self.standalone_query != "" or not self.clarification.strip():
                raise ValueError("需要澄清时，独立问题应为空，并给出澄清问题。")
        elif not self.standalone_query.strip() or self.clarification != "":
            raise ValueError("可改写时要求非空独立问题，clarification 为空。")
        return self


def load_session(path, history_turns=3):
    if not path.exists():
        return {"schema_version": 1, "user_environment": {}, "turns": []}
    if path.stat().st_size > 100000:
        raise ValueError("会话状态文件过大，请使用新会话。")
    session = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(session, dict) or session.get("schema_version") != 1
            or not isinstance(session.get("user_environment"), dict) or not isinstance(session.get("turns"), list)):
        raise ValueError("会话文件格式无效。")
    for key in ["pytorch_version", "cuda_version", "os", "gpu"]:
        if key in session["user_environment"] and not isinstance(session["user_environment"][key], str):
            raise ValueError("会话环境字段应为字符串。")
    for turn in session["turns"]:
        if (not isinstance(turn, dict) or not isinstance(turn.get("query"), str)
                or not isinstance(turn.get("assistant"), str)):
            raise ValueError("会话轮次格式无效。")
    session["turns"] = session["turns"][-history_turns:]
    return session

"""输入
previous = {"pytorch_version": "2.5.1", "os": "Linux"}

supplied = {
    "pytorch_version": None,  # 本轮没传参数
    "cuda_version": "12.1",   # 本轮明确传入
    "os": None,
    "gpu": None,
}
得到
{
    "pytorch_version": "2.5.1",  # 继承
    "cuda_version": "12.1",      # 本轮输入
    "os": "Linux",              # 继承
    "gpu": "unknown",           # 两边都没有
    "field_sources": {
        "pytorch_version": "session",
        "cuda_version": "current_cli",
        ...
    },
    ...
}
"""
def merge_environment(previous, supplied):
    environment, sources = {}, {}
    for key in ["pytorch_version", "cuda_version", "os", "gpu"]:
        value = supplied.get(key) # 本轮提供的值
        #如果本轮有，就用当前的
        if value is not None:
            environment[key] = value.strip() or "unknown"
            sources[key] = "current_cli"
        #本轮没有，就用previous之前的
        else:
            environment[key] = previous.get(key, "unknown")
            sources[key] = "session" if key in previous else "unknown"

    environment.update({"provenance": "explicit_cli_or_session_no_automatic_detection", "field_sources": sources})
    return environment

"""
    调用现有生成函数，把追问改写成独立查询；不回答问题。让模型补全追问中的指代。
    把query, history, environment传到message里，调用generate生成问题
"""
def rewrite_question(query, history, environment, generate):
    messages = [
        {"role": "system", 
        "content": (
            "将用户当前问题改写成可独立检索的问题，不要回答。"
            "只根据用户当前问题和会话记录补全指代，保留 API 名称、否定和版本约束。"
            "历史回答只帮助定位指代，不是真实证据；不得将历史回答的结论写成已知事实。"
            "若用户换了话题，使用新问题，不强行继承旧主题；指代无法确定就提出一个简短澄清问题。"
            "不得编造环境或补入用户没问的解决方案。只输出符合以下规则的 JSON，不加代码围栏："
            + json.dumps(RewriteDecision.model_json_schema(), ensure_ascii=False)
        )},
        {"role": "user", 
        "content": json.dumps({"environment": environment,
                    "history": history, 
                    "current_question": query}, ensure_ascii=False)
        },
    ]
    response = generate(messages)
    
    if response.get("finish_reason") == "length":
        raise ValueError("追问改写达到长度上限，请缩短问题或开启新会话。")
    decision = RewriteDecision.model_validate_json(response["answer"]).model_dump()
    return {**decision, "history_turns_used": len(history),
            "generation": response, "effective_messages": messages}


def save_session(path, session, environment, query, assistant, output_path, history_turns=3):
    """仅保存有限的对话摘录；完整证据和回答保留在每轮输出文件。"""
    turns = session["turns"] + [{"query": query[:1600], 
                                "assistant": assistant[:2400],
                                "output": str(output_path),
                                "excerpt_truncated": len(query) > 1600 or len(assistant) > 2400}]
    data = {"schema_version": 1, "user_environment": environment,
            "turns": turns[-history_turns:], "history_limit": history_turns}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,prefix=".session-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
