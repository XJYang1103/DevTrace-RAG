"""读取检索上下文，通过用户配置的 Chat Completions API 生成回答。"""

import argparse
import json
import os
from pathlib import Path

from Final_answer_schema import prepare_messages 

"""
1.无结构化，启动：
python -B -X utf8 scripts/Final_generate.py 
--context results/pytorch_docs_query_v1/memory_difference_context.json 
--output results/pytorch_docs_query_v1/memory_difference_answer_v2.json

从context里面取出来Final_query.py生成的message和检索出来的文档。把llm的回答放到output里面

2.结构化，且用完整[1][2][3]条证据，启动LangSmith追踪
python -B -X utf8 scripts/Final_generate.py 
--context results/pytorch_docs_query_v1/memory_difference_context.json 
--output results/pytorch_docs_structured_v1/complete_answer_traced.json 
--structured 
--trace



命令行参数
    ↓
读取 memory_difference_context.json
    ↓
取出 messages：回答规则 + 问题 + 检索证据
    ↓
读取 .env 中的 API 配置
    ↓
generate_answer()
    ├─ 创建 Prompt
    ├─ 创建 ChatOpenAI 客户端
    ├─ 调用模型，得到 AIMessage
    └─ 提取回答和用量，返回 dict
    ↓
answer + 原始 context + message
    ↓
保存 memory_difference_answer_v2.json

"""




def generate_answer(messages, settings, max_tokens=1024, trace=False, structured=False, document_count=None, json_mode=False,
                    input_byte_budget=None):
    """list[dict] → dict；只发送问题、提示词和已选证据，不发送整个语料库。"""
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        from langchain_openai import ChatOpenAI
        from langsmith import tracing_context
        import openai
    except ImportError:
        raise RuntimeError("缺少 LangChain 生成依赖，请在 devtrace-rag_312 中执行 python -m pip install -r Final_requirements.txt。") from None

    effective_messages = messages
    # 结构化输出
    if structured:
        from Final_answer_schema import prepare_messages
        if not isinstance(document_count, int) or document_count < 0:
            raise ValueError("结构化模式需要本次证据条数 document_count。")
# 返回三种状态
        effective_messages = prepare_messages(messages)

    if input_byte_budget is not None:
        from devtrace.context_history import measure
        if measure(effective_messages) > input_byte_budget:
            raise ValueError("追加结构化输出规则后超过managed输入预算；未调用生成API。")


    # 消息作为变量传入，证据里的代码花括号不会被误当作 Prompt 模板变量。
    prompt = ChatPromptTemplate.from_messages([MessagesPlaceholder("evidence_messages")])  
    # MessagesPlaceholder 的意思是：在这个位置放入一组完整的消息，而不是只填入一个字符串。
    llm = ChatOpenAI(
        model=settings["PARATERA_CHAT_MODEL"],
        api_key=settings["PARATERA_API_KEY"], base_url=settings["PARATERA_BASE_URL"].rstrip("/"),
        temperature=0, timeout=90, max_retries=0, max_tokens=max_tokens,
        use_responses_api=False, extra_body={"enable_thinking": False},
        model_kwargs={"response_format": {"type": "json_object"}} if structured or json_mode else {},
    )
    chain = prompt | llm

    """为什么不直接写 prompt | llm | StrOutputParser()？
    因为可以先用response接住chain = prompt | llm，不止保存了answer，还保存了一些调用信息（比如来源等）。response是一个完整的 AIMessage
    """
    try:
        # 默认强制关闭追踪，即使其他项目的环境变量打开了 LangSmith。
        with tracing_context(enabled=trace):

            response = chain.invoke({"evidence_messages": effective_messages})
            
            answer = StrOutputParser().invoke(response)


    except openai.APIStatusError as error:
        raise RuntimeError(f"生成 API 返回 HTTP {error.status_code}；请检查密钥、模型名与接口参数。") from None
    except openai.APIConnectionError:
        raise RuntimeError("生成 API 连接失败或超时，请检查网络和 BASE_URL。") from None
    if not answer.strip():
        raise RuntimeError("生成 API 返回空回答，请检查模型兼容性或生成长度。")
    metadata = response.response_metadata
    result = {"model": metadata.get("model_name", settings["PARATERA_CHAT_MODEL"]),
            "answer": answer, "finish_reason": metadata.get("finish_reason"),
            "usage": response.usage_metadata or metadata.get("token_usage"),
            "request_id": response.id, "backend": "langchain_openai.ChatOpenAI",
            "langsmith_tracing": trace}

# 不加 --structured，就沿用普通消息；加了才追加结构化要求   
    if structured:
        from Final_answer_schema import parse_decision
        result["output_contract"] = "three_states_v4_answer_with_optional_followup"
        result.update({"raw_output": answer, "effective_messages": effective_messages})
        try:
            if metadata.get("finish_reason") == "length":
                raise ValueError("生成达到长度上限，不能将截断结果标记为通过。")
            decision = parse_decision(answer, document_count)
            result.update({"structured_output": decision, "schema_valid": True, "answer": decision["answer"]})
        except ValueError as error:
            # 保留原始输出用于排错，但不把格式错误或矛盾状态当作有效回答。
            result.update({"schema_valid": False, "answer": "", "validation_error": str(error)})
    return result




def load_api_settings(root):
    # 只读取这三个配置；支持 KEY=value 和外层引号，不展开变量或执行命令。
    names = ("PARATERA_API_KEY", "PARATERA_BASE_URL", "PARATERA_CHAT_MODEL")
    values = {}
    path = root / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.strip().partition("=")
            if separator and name.strip() in names:
                values[name.strip()] = value.strip().strip("\"'")
    for name in names:
        if name in os.environ:
            values[name] = os.environ[name]
    if any(not values.get(name, "").strip() for name in names):
        raise ValueError("请在项目 .env 或环境变量中填写 PARATERA_API_KEY、PARATERA_BASE_URL、PARATERA_CHAT_MODEL。")
    if set(values["PARATERA_API_KEY"]) <= {"*"}:
        raise ValueError("API Key 仍为占位符，请在本机填写真实值。")
    return values

# 组织生成和检查
# 被 Final_query.py调用
def complete_context(context, root, max_tokens=1024, trace=False, structured=True):
    """检索记录 dict → 包含生成结果与编号检查的 dict，供统一入口复用。"""
    messages = context.get("messages")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict) or not isinstance(message.get("content"), str)
        or message.get("role") not in {"system", "user", "assistant"} for message in messages
    ):
        raise ValueError("上下文缺少有效的 messages。")
    settings = load_api_settings(root)
    if trace:
        # 可选追踪配置独立加载；普通运行不会读取或启用 LangSmith 密钥。
        path = root / ".env"
        allowed = {"LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT", "LANGSMITH_PROJECT",
                    "LANGCHAIN_API_KEY", "LANGCHAIN_ENDPOINT", "LANGCHAIN_PROJECT"}
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, separator, value = line.strip().partition("=")
                if separator and name.strip() in allowed:
                    os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
        if not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
            raise ValueError("--trace 需要在本机配置新生成的 LangSmith 密钥。")
        os.environ.setdefault("LANGSMITH_PROJECT", "DevTrace-RAG")
    documents = context.get("documents")
    if structured and not isinstance(documents, list):
        raise ValueError("结构化模式需要上下文中的 documents 列表。")



# 调用生成组件
    generated = generate_answer(messages, settings, max_tokens, trace=trace,
                                structured=structured, document_count=len(documents) if isinstance(documents, list) else None,
                                input_byte_budget=context.get("context_input_byte_budget"))
# 把检索出来的结果，合并进入返回值
# 传递给query文件
    payload = {**context, "status": "generated_not_citation_or_factuality_verified", "generation": generated}
# 检查
    from Final_check_citations import check_citations
    checks = check_citations(payload)
    payload["citation_check"] = checks
    if checks["schema_failed"]:
        payload["status"] = "schema_validation_failed"
    elif checks["invalid_numbers"] or (checks["numeric_citation_required"] and not checks["has_numeric_citations"]):
        payload["status"] = "citation_validation_failed"
    else:
        payload["status"] = "generated_numbering_checked_not_semantically_verified"
    return payload


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help="Final_query.py 保存的 JSON")
    parser.add_argument("--output", required=True, help="保存回答和证据的新 JSON 路径")
    parser.add_argument("--max-tokens", type=int, default=1024, help="生成长度上限，不是 Embedding 长度")
    parser.add_argument("--trace", action="store_true", help="仅在学习数据流或排错时显式启用 LangSmith")
    parser.add_argument("--structured", action="store_true", help="输出回答状态、正文、引用与缺失资料，并校验字段")
    args = parser.parse_args()

    output = root / args.output
    if output.exists() or args.max_tokens < 1:
        parser.error("输出必须是新文件，max-tokens 必须大于 0。")
    context = json.loads((root / args.context).read_text(encoding="utf-8"))
    messages = context.get("messages")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict) or not isinstance(message.get("content"), str)
        or message.get("role") not in {"system", "user", "assistant"} for message in messages
    ):
        parser.error("上下文缺少有效的 messages。")


    payload = complete_context(context, root, args.max_tokens, trace=args.trace, structured=args.structured)


    generated = payload["generation"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    print(generated["answer"])
    if args.structured:
        print("字段校验通过：", generated["schema_valid"])
        if generated["schema_valid"]:


            decision = generated["structured_output"]

            
            print("回答状态：", decision["status"])
            if decision["missing_information"]:
                print("需要补充：", "; ".join(decision["missing_information"]))
    print("\n生成结束原因：", generated["finish_reason"])
    print("回答与证据已保存：", output)
    print("引用编号和结论是否得到证据支持，仍需核验。")
    if args.structured and not generated["schema_valid"]:
        raise SystemExit("结构化输出校验失败；原始返回和错误已保存在输出文件中。")
    if payload["status"] == "citation_validation_failed":
        raise SystemExit("引用编号校验失败；结果已保存。")


if __name__ == "__main__":
    main()
