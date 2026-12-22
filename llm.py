import json

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.messages import HumanMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek

from config import LLM_MODEL, MAX_TOOL_CALLS


def make_llm():
    return ChatDeepSeek(
        model=LLM_MODEL,
        temperature=0.1,
        max_tokens=4000,
        timeout=120,
        max_retries=2,
        extra_body={"thinking": {"type": "disabled"}},
    )


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    return text[start:end + 1]


@wrap_model_call
def limit_tool_calls(request, handler):
    used = sum(isinstance(m, ToolMessage) for m in request.messages)
    if request.tools and used >= MAX_TOOL_CALLS:
        stop = HumanMessage("Tool limit reached. Do not call tools. "
                            "Give your final JSON answer now, based on what you have seen.")
        request = request.override(tool_choice="none", messages=[*request.messages, stop])
    return handler(request)


def run_agent(system_prompt, message, schema, tools=None):
    llm = make_llm()
    schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    full_prompt = (
        f"{system_prompt}\n"
        f"Your final answer must be a single JSON object matching this JSON schema:\n{schema_text}"
    )

    agent = create_agent(llm, tools=tools or [], system_prompt=full_prompt,
                         middleware=[limit_tool_calls])
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        {"recursion_limit": 60},
    )
    answer = result["messages"][-1].content

    try:
        return schema.model_validate_json(extract_json(answer))
    except ValueError:
        fixer = llm.with_structured_output(schema, method="json_mode")
        return fixer.invoke(
            f"Rewrite this answer as a JSON object matching the schema {schema_text}. "
            f"Do not add new facts.\n\nAnswer:\n{answer}"
        )