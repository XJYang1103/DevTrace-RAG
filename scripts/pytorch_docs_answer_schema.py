"""回答状态与字段校验；格式通过不代表证据判断正确。"""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnswerDecision(BaseModel):

    # 规定每个字段的格式
    model_config = ConfigDict(strict=True, extra="forbid")

    status: Literal["answered", "insufficient_evidence"] # 两种模式

    answer: str = Field(description="证据足够时的回答，关键结论附 [n]；证据不足时必须为空字符串")
    citations: list[int] = Field(description="回答实际引用的证据编号；证据不足时必须为空列表")
    missing_information: list[str] = Field(description="证据不足时，只列缺失资料的主题，不写出该主题的答案或定义")


    # 检查字段之间是否矛盾，比如说证据不足，还继续在 answer 中作答。
    @model_validator(mode="after") 
    def check_branch(self):
        if self.status == "insufficient_evidence":
            if self.answer != "" or self.citations or not self.missing_information:
                raise ValueError("证据不足时要求 answer=''、citations=[]，且列出缺失资料。")
        elif not self.answer.strip() or not self.citations or self.missing_information:
            raise ValueError("可以回答时要求非空 answer 和 citations，missing_information=[]。")
        if any(not item.strip() for item in self.missing_information):
            raise ValueError("缺失资料描述不能为空。")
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
        "证据足够时 answer 包含 [n] 引用，citations 列出实际使用的编号，missing_information=[]。"
        "不要为了回避回答而将充分证据判为不足；不要根据模型自身知识补全缺失证据。\n"
        + json.dumps(AnswerDecision.model_json_schema(), ensure_ascii=False)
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
