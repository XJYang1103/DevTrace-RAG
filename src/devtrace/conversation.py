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
pytorch_docs_query.py
读取 --session 指定的会话文件
    ↓
merge_environment(历史环境, 命令行参数)
先得到已知环境
    ↓
rewrite_question(当前问题, 历史, 已知环境, ...)
    ├─ 调用模型
    ├─ RewriteDecision 校验输出结构
    └─ 原文检查
    ↓
merge_environment(历史环境, 命令行参数, 提取结果)
得到最终环境及来源
    ↓
retrieval_query = rewrite["standalone_query"]
    ↓
检索 → 重排 → 版本提示 → 回答生成
    ↓
--output：保存本轮完整结果
--session：更新环境和近期对话

4.优先检查用户message指明的environment，在去找本轮文档提供的，还没有的话考虑历史对话里
"""

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EnvironmentObservation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    value: str = Field(description="保持用户原文写法，不根据其他字段推断；明确未知可填 unknown")
    evidence: str = Field(description="从当前用户问题逐字摘取、支持该字段的原文，不引用历史回答")


class RewriteDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    standalone_query: str
    needs_clarification: bool
    clarification: str

    # 从用户对话中提取的环境信息
    environment_updates: dict[Literal["pytorch_version", "cuda_version", "os", "gpu"], EnvironmentObservation] = Field(
        default_factory=dict, description="只提取当前问题明确提供的环境；未提及的字段不要返回")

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
def merge_environment(previous, supplied, extracted=None):
    extracted = extracted or {}
    environment, sources = {}, {}
    field_evidence = dict(previous.get("field_evidence", {}))
    for key in ["pytorch_version", "cuda_version", "os", "gpu"]:
        value = supplied.get(key) # 本轮提供的值
        #如果本轮有，就用当前的
        if value is not None:
            environment[key] = value.strip() or "unknown"
            sources[key] = "current_cli"
            field_evidence.pop(key, None)
        elif key in extracted:
            environment[key] = extracted[key]["value"].strip()
            sources[key] = "current_message"
            field_evidence[key] = extracted[key]["evidence"]
        #本轮没有，就用previous之前的
        else:
            environment[key] = previous.get(key, "unknown")
            sources[key] = "session" if key in previous else "unknown"

    # 在原有的environment后面添加几个新的字段（用户输入的环境信息）
    environment.update({
        "provenance": "cli_or_message_or_session_no_machine_detection",
        "field_sources": sources, 
        "field_evidence": field_evidence})
    return environment

"""
    调用现有生成函数，把追问改写成独立查询；不回答问题。让模型补全追问中的指代。
    把query, history, environment传到message里，调用generate生成问题
"""
def rewrite_question(query, history, environment, generate, extract_environment=False):
    messages = [
        {"role": "system", 
        "content": (
            "将用户当前问题改写成可独立检索的问题，不要回答。"
            "只根据用户当前问题和会话记录补全指代，保留 API 名称、否定和版本约束。"
            "历史回答只帮助定位指代，不是真实证据；不得将历史回答的结论写成已知事实。"
            "若用户换了话题，使用新问题，不强行继承旧主题；指代无法确定就提出一个简短澄清问题。"
            + (
                "同时提取当前问题明确陈述的环境到 environment_updates，逐字段附上逐字原文 evidence。"
                "只陈述用户实际使用的环境才提取，不提取假设、提问、备选值、被否定值或文档版本。"
                "多个候选不能确定时请求澄清，不猜一个。不要从 cu118 推断 cuda_version=11.8，"
                "cu118 也不能原样填入 cuda_version；只有用户明确写了 CUDA 版本才提取该字段，"
                "且 CUDA 字段的 evidence 必须包含 CUDA 字段名及其版本。"
                "PyTorch 版本必须完整保留 +cuXXX 或其他构建后缀，不能把 2.7.1+cu118 截短为 2.7.1。"
                "不要将 Ubuntu 自动改成 Linux，不从历史模型回答提取环境。"
                "命令行提供的环境由程序优先处理，改写问题时不主动添加历史版本约束，避免携带过期环境。"
                if extract_environment else "本次不提取环境，environment_updates 必须为 {}。"
            )
            +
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
    if not extract_environment and decision["environment_updates"]:
        raise ValueError("未启用环境提取，不应返回环境更新。")
    for key, observation in decision["environment_updates"].items():
        value, evidence = observation["value"].strip(), observation["evidence"]
        if not value or not evidence.strip() or evidence not in query:
            raise ValueError("提取环境缺少当前用户原文依据，拒绝更新。")
        unknown = value == "unknown" and re.search(r"unknown|未知|不知道|不清楚", evidence, re.IGNORECASE)
        if not unknown and value.casefold() not in evidence.casefold():
            raise ValueError("提取值不在其原文中，拒绝推断或自动规范化。")
        if key == "cuda_version" and not unknown:
            if (not re.fullmatch(r"v?\d+(?:\.\d+){0,2}", value)
                    or not re.search(r"(?<!\w)cuda(?:_version)?(?![a-z_])", evidence, re.IGNORECASE)):
                raise ValueError("CUDA 字段需要用户明确写出的数值版本和 CUDA 原文标签；构建标记 cuXXX 不算。")
        if key == "pytorch_version" and not unknown:
            end = query.index(evidence) + evidence.casefold().index(value.casefold()) + len(value)
            if end < len(query) and query[end] in ".+-" and end + 1 < len(query) and query[end + 1].isalnum():
                raise ValueError("PyTorch 版本被截短，请保留原文的完整版本及构建后缀。")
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
