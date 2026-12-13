"""
1.有限近期对话、环境继承与追问改写；layered模式另保留有来源的任务摘录和证据ID。历史模型回答不是本轮证据。
近期摘录保存在--session指定的JSON；managed模式另外把完整历史写入同目录history.sqlite3，不受history_turns裁剪。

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
Final_query.py
读取 --session 指定的会话文件
    ↓
1.merge_environment
    (历史环境, 命令行参数)
    先得到已知环境
    ↓
rewrite_question(当前问题, 历史, 已知环境, ...) 补全代词
    ├─ 调用模型
    ├─ RewriteDecision 校验输出结构
    └─ 原文检查
    ↓
2.merge_environment
    (把输入llm的prompt里面的环境信息合并)
    得到最终环境及来源
    ↓
retrieval_query = rewrite["standalone_query"]
    ↓
检索 → 重排 → 版本提示 → 回答生成
    ↓
--output：保存本轮完整结果
--session：更新环境和近期对话

4.用户环境优先使用命令行，其次是当前用户原文，再继承会话；未知就保留unknown，不从检索文档或助手回答推断用户环境。
"""

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MANAGED_HISTORY_RULES = (
    "回查已经提供原文时，不再要求用户重复粘贴。独立检索问题必须明确补出与本轮目标相关的API、变量或操作名称，"
    "不能继续用‘最开始那段代码’‘之前那个操作’等未消解指代代替具体对象；"
    "补全对象来自原文，不能把可能原因或建议修复写成已确认结论。"
)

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
        if self.standalone_query.strip():
            self.needs_clarification = False
            self.clarification = ""
        elif self.clarification.strip():
            self.standalone_query = ""
            self.needs_clarification = True
        else:
            raise ValueError("改写需要给出独立检索问题或具体澄清问题。")
        return self


class TaskObservation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    kind: Literal["goal", "symptom", "attempt", "constraint", "code"]
    quote: str = Field(max_length=320, description="当前用户原文的短摘录，不能改写或从助手回复提取")


class LayeredRewriteDecision(RewriteDecision):
    task_updates: list[TaskObservation] = Field(default_factory=list, max_length=4)
    reset_task: bool = False
    reset_evidence: str = ""
    recall_evidence_ids: list[str] = Field(default_factory=list, max_length=2)
    recall_turns: list[int] = Field(default_factory=list, max_length=2)

# 默认保留history_turns=3  三轮历史问答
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
def rewrite_question(query, history, environment, generate, extract_environment=False, task_memory=None,
                     context_view=None, message_filter=None):
    decision_model = LayeredRewriteDecision if task_memory is not None else RewriteDecision
    messages = [
        {"role": "system", 
        "content": (
            "将用户当前问题改写成可独立检索的问题，不要回答。"
            "只根据用户当前问题和会话记录补全指代，保留 API 名称、否定和版本约束。"
            "历史回答只帮助定位指代，不是真实证据；不得将历史回答的结论写成已知事实。"
            "若用户换了话题，使用新问题，不强行继承旧主题；指代无法确定就提出一个简短澄清问题。"
            "needs_clarification只用于无法消解的指代或无法确定要检索什么；"
            "能够写出独立检索问题时，needs_clarification=false、clarification=''；"
            "确实无法确定检索意图时，standalone_query=''、needs_clarification=true并给出clarification。"
            "缺代码、完整报错、batch_size或环境不妨碍检索通用排查资料，不因此拦截。"
            + (
                "同时提取当前问题明确陈述的环境到 environment_updates，逐字段附上逐字原文 evidence。"
                "只陈述用户实际使用的环境才提取，不提取假设、提问、备选值、被否定值或文档版本。"
                "多个环境候选不能确定时不更新该字段，但继续改写和检索，不因此要求澄清。不要从 cu118 推断 cuda_version=11.8，"
                "cu118 也不能原样填入 cuda_version；只有用户明确写了 CUDA 版本才提取该字段，"
                "且 CUDA 字段的 evidence 必须包含 CUDA 字段名及其版本。"
                "PyTorch 版本必须完整保留 +cuXXX 或其他构建后缀，不能把 2.7.1+cu118 截短为 2.7.1。"
                "不要将 Ubuntu 自动改成 Linux，不从历史模型回答提取环境。"
                "命令行提供的环境由程序优先处理，改写问题时不主动添加历史版本约束，避免携带过期环境。"
                if extract_environment else "本次不提取环境，environment_updates 必须为 {}。"
            )
            +
            "不得编造环境或补入用户没问的解决方案。只输出符合以下规则的 JSON，不加代码围栏："
            + "字段：standalone_query字符串、needs_clarification布尔值、clarification字符串、environment_updates对象。"
            "environment_updates只允许pytorch_version/cuda_version/os/gpu，值为{value:字符串,evidence:当前原文字符串}；没提到的字段不返回。"
        )},
        {"role": "user", 
        "content": json.dumps({"environment": environment,
                    "history": history, 
                    "current_question": query}, ensure_ascii=False)
        },
    ]
    if task_memory is not None:
        from devtrace.context_memory import prompt_memory
        messages[0]["content"] += (
            "分层模式另有字段：task_updates数组，每项{kind,quote}；reset_task布尔值、reset_evidence字符串、"
            "recall_evidence_ids字符串数组、recall_turns整数数组；都需返回。"
            "当前任务状态仅帮助理解历史，不是官方知识或已确认诊断。"
            "task_updates只摘录本轮明确提供的排错目标goal、症状symptom、实际尝试attempt、约束constraint或代码code，"
            "最多4条，每条quote不超过320字符且逐字来自当前用户，不抄助手建议；没有新信息就返回空列表。"
            "goal仅在开始任务或用户明确改变目标时更新，不把‘继续’等追问替换原目标。"
            "明确切换排查对象时reset_task=true，reset_evidence逐字摘录切换原文，否则false及空字符串。"
            "必要时从evidence_catalog选最多2个ID请求回查原证据；长代码等需要原文时按facts的turn请求recall_turns，"
            "不要编造ID或轮次。历史助手回答不能作为用户事实，未知环境不猜。")
        data=json.loads(messages[1]["content"])
        data["task_memory"]=prompt_memory(task_memory)
        messages[1]["content"]=json.dumps(data,ensure_ascii=False)
    if context_view is not None:
        data = json.loads(messages[1]["content"])
        data["history_context"] = context_view
        messages[1]["content"] = json.dumps(data, ensure_ascii=False)
        messages[0]["content"] += "history_context中的摘要和回查来自用户历史，不是官方证据；环境以当前environment为准。"
        messages[0]["content"] += MANAGED_HISTORY_RULES
    if message_filter is not None:
        messages = message_filter(messages)
    response = generate(messages)
    
    if response.get("finish_reason") == "length":
        raise ValueError("追问改写达到长度上限，请缩短问题或开启新会话。")
    try:
        decision = decision_model.model_validate_json(response["answer"]).model_dump()
    except ValueError as error:
        return {"standalone_query":query,"needs_clarification":False,"clarification":"",
            "environment_updates":{},"task_updates":[],"reset_task":False,
            "recall_evidence_ids":[],"recall_turns":[],"history_turns_used":len(history),
            "status":"fallback_original_query","validation_error":str(error),
            "generation":response,"effective_messages":messages,
            "ignored_environment_updates":{}}
    if task_memory is not None:
        decision["task_updates"]=[item for item in decision["task_updates"] if item["quote"] and item["quote"] in query]
        decision["reset_task"]=bool(decision["reset_task"] and decision["reset_evidence"].strip() and decision["reset_evidence"] in query)
    ignored_updates = {}
    accepted_updates = {}
    for key, observation in decision["environment_updates"].items():
        value, evidence = observation["value"].strip(), observation["evidence"]
        reason = None
        if not extract_environment:
            reason = "environment_extraction_not_enabled"
        elif not value or not evidence.strip() or evidence not in query:
            reason = "missing_current_user_quote"
        unknown = value == "unknown" and re.search(r"unknown|未知|不知道|不清楚", evidence, re.IGNORECASE)
        if not unknown and value.casefold() not in evidence.casefold():
            reason = "value_not_in_quote"
        if key == "cuda_version" and not unknown:
            if (not re.fullmatch(r"v?\d+(?:\.\d+){0,2}", value)
                    or not re.search(r"(?<!\w)cuda(?:_version)?(?![a-z_])", evidence, re.IGNORECASE)):
                reason = "cuda_requires_explicit_label_and_numeric_version"
        if key == "pytorch_version" and not unknown and evidence in query and value.casefold() in evidence.casefold():
            end = query.index(evidence) + evidence.casefold().index(value.casefold()) + len(value)
            if end < len(query) and query[end] in ".+-" and end + 1 < len(query) and query[end + 1].isalnum():
                reason = "truncated_pytorch_version"
        if reason:
            ignored_updates[key] = {"reason": reason, "observation": observation}
        else:
            accepted_updates[key] = observation
    decision["environment_updates"] = accepted_updates
    return {**decision, "history_turns_used": len(history),
            "generation": response, "effective_messages": messages, "ignored_environment_updates": ignored_updates}


def save_session(path, session, environment, query, assistant, output_path, history_turns=3, task_memory=None):
    """保存有限近期对话及可选分层状态；完整证据、回答和用户原文保留在每轮输出文件。"""
    turns = session["turns"] + [{"query": query[:1600], 
                                "assistant": assistant[:2400],
                                "output": str(output_path),
                                "excerpt_truncated": len(query) > 1600 or len(assistant) > 2400}]
    data = {"schema_version": 1, "user_environment": environment,
            "turns": turns[-history_turns:], "history_limit": history_turns}
    if task_memory is not None or session.get("task_memory"):
        data["task_memory"]=task_memory if task_memory is not None else session["task_memory"]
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
