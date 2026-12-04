from __future__ import annotations

import json
from dataclasses import dataclass, field

from harness.config import AppConfig
from harness.llm import LLMClient

from .registry import ToolContext, ToolRegistry

TOOLS_YAML = "config/tools.yaml"
RULES_YAML = "config/rules.yaml"
MAX_ITERATIONS_SENTINEL = "已达到工具调用上限"


@dataclass
class AgentStep:
    iteration: int
    tool_name: str
    arguments: dict
    result: str


@dataclass
class AgentResult:
    final_text: str
    steps: list[AgentStep] = field(default_factory=list)
    iterations: int = 0
    question: str = ""
    hit_max: bool = False


def run_agent(
    config: AppConfig,
    question: str,
    *,
    registry: ToolRegistry | None = None,
    ctx: ToolContext | None = None,
    client: LLMClient | None = None,
) -> AgentResult:
    """自研 function calling 循环：模型出结构化调用 → registry 执行 → role=tool 回填 → 再问。"""
    if config.agent is None:
        raise ValueError("配置缺少 agent 段，请检查 config.yaml")
    registry = registry or ToolRegistry.load(TOOLS_YAML, RULES_YAML)
    ctx = ctx or ToolContext(config=config, rules_path=RULES_YAML)
    client = client or LLMClient(config.llm)
    agent_cfg = config.agent
    tools = registry.to_openai_tools()

    messages: list[dict] = [
        {"role": "system", "content": agent_cfg.system_prompt},
        {"role": "user", "content": question},
    ]
    steps: list[AgentStep] = []

    for iteration in range(1, agent_cfg.max_iterations + 1):
        response = client.chat(
            messages,
            tools=tools,
            meta={"task": "agent", "question": question, "iteration": iteration},
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return AgentResult(final_text=msg.content, steps=steps, iterations=iteration, question=question)

        messages.append(_assistant_message(msg))
        for tool_call in msg.tool_calls:
            result = _execute_tool_call(registry, ctx, tool_call)
            steps.append(
                AgentStep(
                    iteration=iteration,
                    tool_name=tool_call.function.name,
                    arguments=result.arguments,
                    result=result.content,
                )
            )
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result.content}
            )

    return AgentResult(
        final_text=MAX_ITERATIONS_SENTINEL, steps=steps, iterations=agent_cfg.max_iterations, question=question, hit_max=True
    )


@dataclass
class _ToolExecution:
    arguments: dict
    content: str


def _execute_tool_call(registry: ToolRegistry, ctx: ToolContext, tool_call) -> _ToolExecution:
    raw = tool_call.function.arguments
    try:
        arguments = json.loads(raw or "{}")
        if not isinstance(arguments, dict):
            raise ValueError("工具参数应为 JSON 对象")
        content = registry.execute(tool_call.function.name, arguments, ctx)
    except (json.JSONDecodeError, ValueError) as exc:
        arguments = {}
        content = json.dumps({"error": f"工具参数解析失败: {exc}"}, ensure_ascii=False)
    return _ToolExecution(arguments=arguments, content=content)


def _assistant_message(msg) -> dict:
    return {
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ],
    }
