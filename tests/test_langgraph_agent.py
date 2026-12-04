import json
from types import SimpleNamespace

from agent.registry import ToolContext, ToolRegistry
from langgraph_agent.graph import UsageLogHandler, build_langchain_tools


def make_registry():
    return ToolRegistry.load("config/tools.yaml", "config/rules.yaml")


class FakeRetriever:
    def search_with_query(self, query, top_k=None):
        return [(0.9, {"source_file": "产品说明书.md", "heading": "产品要素", "text": "期限五档"})], query


def test_build_langchain_tools_same_registry_dispatch():
    registry = make_registry()
    ctx = ToolContext(config=None, rules_path="config/rules.yaml")
    ctx.retriever = FakeRetriever()
    tools = build_langchain_tools(registry, ctx)

    assert {t.name for t in tools} == {"search_policy", "lookup_rule", "list_rules"}
    by_name = {t.name: t for t in tools}
    assert by_name["search_policy"].description == registry.to_openai_tools()[0]["function"]["description"]

    rule_json = by_name["lookup_rule"].invoke({"rule_name": "fpd30_threshold"})
    assert json.loads(rule_json)["rule_name"] == "fpd30_threshold"

    search_json = by_name["search_policy"].invoke({"query": "期限", "top_k": 3})
    assert json.loads(search_json)["hits"][0]["text"] == "期限五档"


def test_langchain_args_schema_mirrors_yaml_enum():
    registry = make_registry()
    ctx = ToolContext(config=None, rules_path="config/rules.yaml")
    by_name = {t.name: t for t in build_langchain_tools(registry, ctx)}

    schema = by_name["lookup_rule"].args_schema.model_json_schema()
    enum_values = schema["properties"]["rule_name"].get("enum", [])
    assert "fpd30_threshold" in enum_values and len(enum_values) >= 8
    assert "query" in by_name["search_policy"].args_schema.model_json_schema()["properties"]


def test_usage_handler_writes_record_like_llm_client():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "usage.jsonl"
        handler = UsageLogHandler(str(log_path), base_url="https://api.deepseek.com", model="deepseek-flash")
        response = SimpleNamespace(
            llm_output={"token_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
        )
        handler.on_llm_end(response)

        record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        assert record["model"] == "deepseek-flash"
        assert record["prompt_tokens"] == 100
        assert record["meta"]["task"] == "agent"
        assert record["meta"]["route"] == "langgraph"
