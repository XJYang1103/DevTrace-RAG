"""回答状态与字段校验；格式通过不代表证据判断正确。"""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnswerDecision(BaseModel):

    # 规定每个字段的格式
    model_config = ConfigDict(strict=True, extra="forbid")

    status: Literal["answered", "needs_clarification", "insufficient_evidence"] # 三种状态：回答、需澄清、知识证据不足

    answer: str = Field(description="证据足够时的回答，关键结论附 [n]；证据不足时必须为空字符串")
    citations: list[int] = Field(description="回答实际引用的证据编号；证据不足时必须为空列表")
    missing_information: list[str] = Field(description="answered时可为空或列1至2个进一步定位的追问；needs_clarification时列1至3个必要问题；insufficient_evidence时列缺少的知识资料")


    # 检查状态与字段是否一致；answered可附少量追问，另外两种状态不生成答案正文。
    @model_validator(mode="after") 
    def check_branch(self):
        if self.status in {"insufficient_evidence", "needs_clarification"}:
            if self.answer != "" or self.citations or not self.missing_information:
                raise ValueError("证据不足时要求 answer=''、citations=[]，且列出缺失资料。")
        elif not self.answer.strip() or not self.citations:
            raise ValueError("可以回答时要求非空 answer 和 citations。")
        if self.status == "answered" and len(self.missing_information) > 2:
            raise ValueError("回答后的追问最多2项。")
        if any(not item.strip() for item in self.missing_information):
            raise ValueError("缺失资料描述不能为空。")
        if self.status == "needs_clarification" and len(self.missing_information) > 3:
            raise ValueError("澄清只询问1至3个必要问题。")
        if len(self.citations) != len(set(self.citations)):
            raise ValueError("引用编号不能重复。")
        return self


def prepare_messages(messages):
    """复制现有 list[dict] 后补充格式要求，原始上下文不变。"""
    rule = (
        "\n本次只输出一个符合下面 Schema 的 JSON 对象，不要 Markdown 代码围栏或额外说明。"
        "先判断给定证据能否支持用户问题的核心结论，再选 status。"
        "证据不足时 answer 必须为严格的空字符串、citations 必须为 []；"
        "missing_information 只列需要补充的资料主题，例如‘这两个 API 的官方定义’，"
        "禁止在缺失信息描述里解释具体定义、给出解决方案或猜测答案。"
        "能够给出有用且有据的回答时，answer 包含 [n] 引用，citations 列出实际使用的编号；"
        "missing_information 可为空，或列1至2个进一步定位所需的追问。"
        "不要为了回避回答而将充分证据判为不足；不要根据模型自身知识补全缺失证据。\n"
        + "四个字段全部必填且不能有额外字段：status为状态字符串；answer为字符串；"
        "citations为整数数组；missing_information为字符串数组。"
    )
    rule += (
        "\n注意：上面是字段约束，不是要复述的内容。输出一个实际回答实例，"
        "只包含status、answer、citations、missing_information四个字段，禁止输出properties、required或Schema定义。"
        "status有三种：answered、needs_clarification、insufficient_evidence。"
        "不要把模型、代码、报错、环境等字段当作回答前必须填齐的表单。"
        "缺少具体故障信息时，只要证据支持初步排查或一般解释，就选择answered，"
        "先回答并明确尚不能确定具体根因，再按需提出最多2个影响判断最大的追问。"
        "只有问题含义或指代不清、关键条件缺失导致无法给出有意义的回答时，才选择needs_clarification；"
        "answer=''、citations=[]，missing_information中直接向用户提1至3个具体必要问题，"
        "不能用‘缺少相关文档’替代追问。用户已经提供的信息不要重复询问。"
        "若问题含义与条件清楚，但所选资料不能支持关键结论、具体修复版本或API行为，"
        "选择insufficient_evidence并列缺少的知识资料。"
        "概念问题不因用户版本未知就强行追问；只按所给文档版本解释。"
        "区分有证据支持的解释或排查方法与已确认的根因；不能把通用建议说成针对用户故障的确定诊断。"
        "每条关键结论必须由所引正文直接支持；不要利用模型记忆补充其他API、层行为或修复建议。"
        "不要讨论未使用或不适用的证据编号；citations必须列出answer里实际出现的全部[n]编号。"
    )

    prepared = [message.copy() for message in messages]
    if prepared and prepared[0]["role"] == "system":
        prepared[0]["content"] += rule
    else:
        prepared.insert(0, {"role": "system", "content": rule})
    return prepared


def parse_decision(raw_output, document_count):
    """JSON 字符串 → 经过类型、分支与编号检查的 dict。"""
    decision = AnswerDecision.model_validate_json(raw_output)
    if any(not 1 <= number <= document_count for number in decision.citations):
        raise ValueError("引用编号超出本次证据范围。")
    # 约定正文使用 [1][2] 格式，避免仅有列表而正文无引用。
    inline = {int(number) for number in re.findall(r"\[(\d+)\]", decision.answer)}
    if inline != set(decision.citations):
        raise ValueError("正文引用与 citations 列表不一致。")
    return decision.model_dump()
