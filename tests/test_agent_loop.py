import json
from types import SimpleNamespace

import pytest

from agent.loop import run_agent
from agent.registry import ToolContext, ToolRegistry
from harness.config import load_config


def make_config():
    config = load_config("config/config.yaml")
    assert config.agent is not None
    return config


def make_fake_client(responses):
    calls = []

    def chat(messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        return responses[len(calls) - 1]

    return SimpleNamespace(chat=chat), calls


def tool_call_response(call_id, name, arguments_json):
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments_json),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def text_response(text):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_registry():
    return ToolRegistry.load("config/tools.yaml", "config/rules.yaml")


def test_tool_call_then_final_answer():
    config = make_config()
    client, calls = make_fake_client(
        [
            tool_call_response("call_1", "lookup_rule", '{"rule_name": "fpd30_threshold"}'),
            text_response("FPD30 超过 0.8% 需上报风险管理委员会。"),
        ]
    )
    result = run_agent(config, "FPD30 超过多少要上报？", registry=make_registry(), client=client)

    assert result.final_text == "FPD30 超过 0.8% 需上报风险管理委员会。"
    assert len(result.steps) == 1
    assert result.steps[0].tool_name == "lookup_rule"
    assert result.steps[0].arguments == {"rule_name": "fpd30_threshold"}
    assert json.loads(result.steps[0].result)["rule_name"] == "fpd30_threshold"
    assert result.iterations == 2
    assert len(calls) == 2


def test_tool_result_backfilled_as_tool_message():
    config = make_config()
    client, calls = make_fake_client(
        [
            tool_call_response("call_9", "lookup_rule", '{"rule_name": "fpd30_threshold"}'),
            text_response("答案"),
        ]
    )
    run_agent(config, "FPD30 阈值？", registry=make_registry(), client=client)

    second_call_messages = calls[1]["messages"]
    assistant_msgs = [m for m in second_call_messages if m["role"] == "assistant"]
    tool_msgs = [m for m in second_call_messages if m["role"] == "tool"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["tool_calls"][0]["id"] == "call_9"
    assert assistant_msgs[0]["tool_calls"][0]["function"]["name"] == "lookup_rule"
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_9"
    assert "fpd30_threshold" in tool_msgs[0]["content"]


def test_direct_answer_without_tool():
    config = make_config()
    client, calls = make_fake_client([text_response("抱歉，我只能回答信贷政策相关问题。")])
    result = run_agent(config, "今天天气怎么样？", registry=make_registry(), client=client)

    assert result.final_text == "抱歉，我只能回答信贷政策相关问题。"
    assert result.steps == []
    assert result.iterations == 1


def test_max_iterations_guard():
    config = make_config()
    config.agent.max_iterations = 2
    endless = [tool_call_response(f"call_{i}", "lookup_rule", '{"rule_name": "fpd30_threshold"}') for i in range(10)]
    client, calls = make_fake_client(endless)
    result = run_agent(config, "FPD30 阈值？", registry=make_registry(), client=client)

    assert result.final_text == "已达到工具调用上限"
    assert result.iterations == 2
    assert result.hit_max is True
    assert len(calls) == 2


def test_normal_completion_not_hit_max():
    config = make_config()
    client, _ = make_fake_client([text_response("答案")])
    result = run_agent(config, "问题", registry=make_registry(), client=client)
    assert result.hit_max is False


def test_tools_and_meta_passed_to_llm():
    config = make_config()
    registry = make_registry()
    client, calls = make_fake_client([text_response("答案")])
    run_agent(config, "利率区间是多少？", registry=registry, client=client)

    first = calls[0]
    assert first["tools"] == registry.to_openai_tools()
    assert first["meta"]["task"] == "agent"
    assert first["meta"]["question"] == "利率区间是多少？"
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1] == {"role": "user", "content": "利率区间是多少？"}


def test_invalid_json_arguments_reports_error_to_model():
    config = make_config()
    client, calls = make_fake_client(
        [
            tool_call_response("call_1", "lookup_rule", "{rule_name 不是合法json"),
            tool_call_response("call_2", "lookup_rule", '{"rule_name": "fpd30_threshold"}'),
            text_response("答案"),
        ]
    )
    result = run_agent(config, "FPD30 阈值？", registry=make_registry(), client=client)

    tool_msgs = [m for m in calls[1]["messages"] if m["role"] == "tool"]
    assert "error" in json.loads(tool_msgs[0]["content"])
    assert result.final_text == "答案"


def test_search_policy_step_with_fake_retriever():
    config = make_config()
    client, _ = make_fake_client(
        [
            tool_call_response("call_1", "search_policy", '{"query": "贷款期限"}'),
            text_response("期限有 3/6/12/24/36 个月五档。"),
        ]
    )
    ctx = ToolContext(config=config, rules_path="config/rules.yaml")

    class FakeRetriever:
        def search_with_query(self, query, top_k=None):
            return [(0.9, {"source_file": "产品说明书.md", "heading": "产品要素", "text": "期限五档"})], query

    ctx.retriever = FakeRetriever()
    result = run_agent(config, "惠享贷有哪些期限？", registry=make_registry(), ctx=ctx, client=client)

    assert result.final_text.startswith("期限有")
    assert result.steps[0].tool_name == "search_policy"
    assert json.loads(result.steps[0].result)["hits"][0]["text"] == "期限五档"
