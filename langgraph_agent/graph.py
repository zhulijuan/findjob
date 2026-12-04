from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field, create_model

from agent.loop import MAX_ITERATIONS_SENTINEL, AgentResult, AgentStep
from agent.registry import ToolContext, ToolRegistry

RULES_YAML = "config/rules.yaml"
TOOLS_YAML = "config/tools.yaml"


def _annotation_for(param: dict):
    if param.get("enum"):
        values = tuple(param["enum"])
        return Literal[values]
    return {"string": str, "integer": int}.get(param.get("type"), str)


def build_args_schema(tool_name: str, function: dict) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    required = set(function["parameters"].get("required", []))
    for pname, param in function["parameters"]["properties"].items():
        field = Field(description=param.get("description", ""))
        if pname in required:
            fields[pname] = (_annotation_for(param), field)
        else:
            fields[pname] = (_annotation_for(param) | None, Field(default=None, description=param.get("description", "")))
    return create_model(f"{tool_name}_args", **fields)


def _make_call(registry: ToolRegistry, ctx: ToolContext, name: str):
    def call(**kwargs):
        return registry.execute(name, kwargs, ctx)

    return call


def build_langchain_tools(registry: ToolRegistry, ctx: ToolContext) -> list[StructuredTool]:
    """同一 tools.yaml + 同一 registry 分发：LangGraph 只换框架，不换工具实现。"""
    tools = []
    for function in registry.to_openai_tools():
        name = function["function"]["name"]
        tools.append(
            StructuredTool(
                name=name,
                description=function["function"]["description"],
                func=_make_call(registry, ctx, name),
                args_schema=build_args_schema(name, function["function"]),
            )
        )
    return tools


class UsageLogHandler(BaseCallbackHandler):
    """LangGraph 路线的 LLM 调用同样记入 usage.jsonl，格式对齐 LLMClient。"""

    def __init__(self, usage_log: str | None, base_url: str, model: str):
        self.usage_log = usage_log
        self.base_url = base_url
        self.model = model
        self._start: float | None = None

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        self._start = time.monotonic()

    def on_llm_end(self, response, **kwargs) -> None:
        if not self.usage_log:
            return
        usage = (response.llm_output or {}).get("token_usage") or {}
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "base_url": self.base_url,
            "model": self.model,
            "thinking": False,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "duration_ms": round((time.monotonic() - self._start) * 1000) if self._start else None,
            "meta": {"task": "agent", "route": "langgraph"},
        }
        path = Path(self.usage_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_langgraph_agent(
    config,
    question: str,
    *,
    ctx: ToolContext | None = None,
) -> AgentResult:
    """LangGraph 对照路线：create_react_agent 托管同样的多轮工具循环。"""
    if config.agent is None:
        raise ValueError("配置缺少 agent 段，请检查 config.yaml")
    registry = ToolRegistry.load(TOOLS_YAML, RULES_YAML)
    ctx = ctx or ToolContext(config=config, rules_path=RULES_YAML)

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=config.llm.model,
        base_url=config.llm.base_url,
        api_key=os.environ.get(config.llm.api_key_env),
        temperature=config.llm.temperature,
        timeout=config.llm.timeout,
        callbacks=[UsageLogHandler(config.llm.usage_log, config.llm.base_url, config.llm.model)],
    )
    agent = create_react_agent(llm, build_langchain_tools(registry, ctx), prompt=config.agent.system_prompt)

    messages: list = []
    hit_max = False
    try:
        for state in agent.stream(
            {"messages": [("user", question)]},
            config={"recursion_limit": 2 * config.agent.max_iterations + 2},
            stream_mode="values",
        ):
            messages = state["messages"]
    except GraphRecursionError:
        hit_max = True

    return _to_agent_result(question, messages, hit_max, config.agent.max_iterations)


def _to_agent_result(question: str, messages: list, hit_max: bool, max_iterations: int) -> AgentResult:
    tool_results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    steps: list[AgentStep] = []
    iterations = 0
    final_text = ""
    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        iterations += 1
        if m.tool_calls:
            for tc in m.tool_calls:
                steps.append(
                    AgentStep(
                        iteration=iterations,
                        tool_name=tc["name"],
                        arguments=dict(tc["args"]),
                        result=tool_results.get(tc["id"], ""),
                    )
                )
        elif m.content:
            final_text = m.content

    if hit_max and not final_text:
        final_text = MAX_ITERATIONS_SENTINEL
        iterations = max(iterations, max_iterations)
    return AgentResult(final_text=final_text, steps=steps, iterations=iterations, question=question, hit_max=hit_max)
