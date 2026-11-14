"""针对明确排错请求的保守信息检查；不诊断根因，不读取机器环境或评价标签。"""

import re


VERSION = "targeted_information_v1"
UNKNOWN = {"", "unknown", "未知", "none"}
ENV_PATTERNS = {
    "pytorch_version": r"(?:pytorch|torch)(?:\s+version|版本)?\s*[:=：]?\s*(v?\d+\.\d+(?:\.\d+)?(?:[+\-][a-z0-9.]+)?)",
    "cuda_version": r"\bCUDA(?:\s+version|版本)?\s*[:=：]?\s*(v?\d+(?:\.\d+){0,2})",
    "os": r"\b(Windows(?:\s+\d+)?|Linux|Ubuntu(?:\s+\d+(?:\.\d+)?)?|macOS)\b",
}


def facts_in_text(text):
    facts, updates = {}, {}
    for key, expression in ENV_PATTERNS.items():
        matches = list(re.finditer(expression, text, re.IGNORECASE))
        values = {match.group(1) for match in matches}
        if len(values) == 1:
            match = matches[-1]
            facts[key] = match.group(1)
            updates[key] = {"value": match.group(1), "evidence": match.group(0)}
    patterns = {
        "batch_size": r"(?:batch[_ ]?size|批大小)\s*[:=：为是]?\s*(\d+)\b",
        "num_workers": r"num_workers\s*[:=：为是]?\s*(\d+)\b",
        "input_shape": r"(?:input[_ ]?shape|输入形状|输入尺寸|输入大小)\s*[:=：为是]?\s*([\[(]?\s*\d+[\d, x×\[\]()]{2,60})",
        "gpu_memory": r"(?:显存|GPU\s*(?:memory|capacity))\s*[:=：为是]?\s*(\d+(?:\.\d+)?\s*(?:GiB|GB|MiB|MB|G))\b",
        "file_integrity": r"(?:(?:SHA256|MD5|checksum|校验和)\s*[:=：]\s*([a-f0-9]{8,64})|(?:文件大小|file size)\s*[:=：为是]?\s*(\d+\s*(?:bytes|KB|MB|GB|字节)))",
        "file_origin": r"(?:文件来源|file_source|下载地址)\s*[:=：]\s*([^\n，。;；]{2,120})",
    }
    for key, expression in patterns.items():
        matches = list(re.finditer(expression, text, re.IGNORECASE))
        if matches:
            match = matches[-1]
            facts[key] = next((group for group in match.groups() if group is not None), match.group(0)).strip()
    if re.search(r"Traceback\s*\(most recent call last\)[\s\S]*?File\s+[\"']|CUDA out of memory[\s\S]{0,100}Tried to allocate", text, re.IGNORECASE):
        facts["error_detail"] = "explicit_trace_or_allocation_error"
    if re.search(r"```(?:python)?\s*\n[\s\S]+?```|(?:代码|code)\s*[:：]\s*\S+[\s\S]*(?:=|\()", text, re.IGNORECASE):
        facts["code"] = "user_supplied_code"
    if "loss.item()" in text or "float(loss)" in text:
        facts["loss_scalar_conversion"] = "explicitly_provided"
    return facts, updates


def category_for(text):
    if re.search(r"out.of.memory|(?<![a-z])OOM(?![a-z])|显存不足|显存.*(?:增长|上涨|增加)|内存.*(?:增长|上涨|增加)|memory (?:keeps )?(?:growing|increasing)", text, re.IGNORECASE):
        return "memory"
    if re.search(r"invalid load key|pickle data was truncated|storage has wrong size|(?:加载|load)[\s\S]{0,50}(?:checkpoint|\.pth|权重)[\s\S]{0,50}(?:报错|错误|error|fail)", text, re.IGNORECASE):
        return "checkpoint"
    if re.search(r"DataLoader|数据加载|worker", text, re.IGNORECASE) and re.search(r"卡住|报错|失败|变慢|crash|error|hang|stuck|slower", text, re.IGNORECASE):
        return "dataloader"
    return None


def assess_clarification(query, environment=None, history=None):
    """当前问题、显式环境、有限用户历史 → 本地澄清决策与可追溯已知字段。"""
    environment, history = environment or {}, history or []
    empty = {"policy_version": VERSION, "needs_clarification": False, "category": None,
        "questions": [], "missing_slots": [], "known_facts": {}, "fact_sources": {},
        "environment_updates": {}, "scope": "conservative_local_information_check_not_root_cause_diagnosis"}
    if re.search(r"修复(?:版本|提交)|具体.{0,15}(?:补丁|commit|修复记录)|哪个版本.{0,15}修复|which.{0,30}(?:release|commit|patch)|release notes", query, re.IGNORECASE):
        return {**empty, "reason": "explicit_knowledge_lookup"}
    if re.search(r"区别|什么是|是什么意思|原理|定义|如何工作|解释|what (?:is|are|does)|difference|explain|why (?:does|do)|how .{0,20}works|只检索|只找资料", query, re.IGNORECASE):
        return {**empty, "reason": "concept_or_document_request"}
    reset = bool(re.search(r"另一个(?:程序|问题|项目)|换个(?:话题|问题)|新问题|new (?:issue|problem)|different program", query, re.IGNORECASE))
    facts, sources = {}, {}
    current_category = category_for(query)
    followup = bool(re.search(r"还是|继续|刚才|上面|仍然|still|same|batch_size|input_shape|代码如下|code:", query, re.IGNORECASE))
    related_history = history if not reset and followup else []
    if related_history:
        for turn in related_history[-3:]:
            extracted, _ = facts_in_text(turn.get("query", ""))
            facts.update(extracted)
            sources.update({key: "user_history" for key in extracted})
    for key in ENV_PATTERNS:
        value = environment.get(key, "unknown")
        if isinstance(value, str) and value.casefold() not in UNKNOWN and (not reset or environment.get("field_sources", {}).get(key) == "current_cli"):
            facts[key], sources[key] = value, environment.get("field_sources", {}).get(key, "explicit_environment")
    current, updates = facts_in_text(query)
    for key, value in current.items():
        if environment.get("field_sources", {}).get(key) != "current_cli":
            facts[key], sources[key] = value, "current_user_message"
    if current_category is None and related_history:
        current_category = next((category_for(turn.get("query", "")) for turn in reversed(related_history)
            if category_for(turn.get("query", ""))), None)
    requirements = {
        "memory": [("error_detail", "请贴完整的内存错误或Traceback，保留申请量、当前占用及错误发生位置。"),
            ("code", "请提供触发问题的最小代码，包含前向、反向及统计量或输出的保存方式。"),
            ("input_shape", "请提供输入形状或序列长度。"), ("batch_size", "请提供当前batch_size。")],
        "checkpoint": [("file_origin", "请提供权重文件的实际来源或下载地址，以及保存和传输方式。"),
            ("file_integrity", "请提供实际文件大小及可获得的校验值，以便先核对文件完整性。"),
            ("error_detail", "请贴完整加载报错堆栈，不只提供最后一行。"),
            ("pytorch_version", "请提供保存端与加载端的PyTorch版本；不知道的部分明确说未知。")],
        "dataloader": [("num_workers", "请提供当前num_workers设置。"),
            ("code", "请提供Dataset及DataLoader的最小代码，以及程序启动方式。"),
            ("error_detail", "请提供完整报错或卡住的位置和可复现步骤。"),
            ("os", "请提供发生问题的操作系统。")],
    }
    if current_category == "memory" and not re.search(r"out.of.memory|(?<![a-z])OOM(?![a-z])|显存不足|报错|error", query, re.IGNORECASE):
        requirements["memory"] = [(key, question) for key, question in requirements["memory"] if key != "error_detail"]
    missing = [(key, question) for key, question in requirements.get(current_category, []) if key not in facts]
    selected = missing[:3]
    return {**empty, "category": current_category, "known_facts": facts, "fact_sources": sources,
        "environment_updates": updates, "needs_clarification": bool(selected),
        "questions": [question for _, question in selected], "missing_slots": [key for key, _ in selected],
        "all_missing_slots": [key for key, _ in missing], "reason": "missing_diagnostic_inputs" if selected else "no_obvious_local_information_gap"}
