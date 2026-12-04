import json
from pathlib import Path

import pytest

from agent.registry import ToolContext, ToolRegistry

TOOLS_YAML = "config/tools.yaml"
RULES_YAML = "config/rules.yaml"


def make_ctx() -> ToolContext:
    return ToolContext(rules_path=RULES_YAML)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search_with_query(self, query, top_k=None):
        self.calls.append({"query": query, "top_k": top_k})
        hits = [
            (0.91, {"source_file": "惠享贷说明书.md", "heading": "产品要素", "text": "年化利率 3.65% 至 18.00%"}),
            (0.42, {"source_file": "监管办法.md", "heading": None, "text": "单户不超过人民币20万元"}),
        ]
        return hits, f"{query} 改写后"


def load_registry() -> ToolRegistry:
    return ToolRegistry.load(TOOLS_YAML, RULES_YAML)


def test_load_yaml_and_convert_openai_schema():
    registry = load_registry()
    tools = registry.to_openai_tools()

    names = {t["function"]["name"] for t in tools}
    assert names == {"search_policy", "lookup_rule", "list_rules"}
    for t in tools:
        fn = t["function"]
        assert t["type"] == "function"
        assert fn["description"].strip()
        params = fn["parameters"]
        assert params["type"] == "object"
        assert isinstance(params["properties"], dict)


def test_openai_schema_required_and_types():
    registry = load_registry()
    fn = {t["function"]["name"]: t["function"] for t in registry.to_openai_tools()}

    sp = fn["search_policy"]["parameters"]
    assert sp["required"] == ["query"]
    assert sp["properties"]["query"]["type"] == "string"
    assert sp["properties"]["top_k"]["type"] == "integer"

    lr = fn["lookup_rule"]["parameters"]
    assert lr["required"] == ["rule_name"]
    enum = lr["properties"]["rule_name"].get("enum")
    assert isinstance(enum, list) and enum


def test_tool_enum_matches_rules_keys():
    """tools.yaml 里的 rule_name 枚举必须与 rules.yaml 的规则键一致，防两文件失同步。"""
    registry = load_registry()
    rules = registry.list_rule_names()
    fn = {t["function"]["name"]: t["function"] for t in registry.to_openai_tools()}
    enum = set(fn["lookup_rule"]["parameters"]["properties"]["rule_name"]["enum"])
    assert enum == set(rules) and len(rules) >= 8


def test_execute_lookup_rule_returns_rule_as_json():
    registry = load_registry()
    raw = registry.execute("lookup_rule", {"rule_name": "fpd30_threshold"}, make_ctx())
    result = json.loads(raw)
    assert result["rule_name"] == "fpd30_threshold"
    assert "0.8%" in json.dumps(result, ensure_ascii=False)
    assert result.get("source")


def test_execute_lookup_rule_unknown_name_returns_error_with_options():
    registry = load_registry()
    raw = registry.execute("lookup_rule", {"rule_name": "不存在的规则"}, make_ctx())
    result = json.loads(raw)
    assert "error" in result
    assert "fpd30_threshold" in result.get("available_rules", [])


def test_execute_missing_required_returns_error():
    registry = load_registry()
    raw = registry.execute("search_policy", {}, make_ctx())
    result = json.loads(raw)
    assert "error" in result and "query" in result["error"]


def test_execute_wrong_type_returns_error():
    registry = load_registry()
    raw = registry.execute("search_policy", {"query": 123}, make_ctx())
    result = json.loads(raw)
    assert "error" in result


def test_execute_unknown_tool_returns_error():
    registry = load_registry()
    raw = registry.execute("no_such_tool", {}, make_ctx())
    assert "error" in json.loads(raw)


def test_execute_search_policy_with_fake_retriever():
    registry = load_registry()
    ctx = make_ctx()
    fake = FakeRetriever()
    ctx.retriever = fake
    raw = registry.execute("search_policy", {"query": "惠享贷 利率"}, ctx)
    result = json.loads(raw)
    assert len(result["hits"]) == 2
    assert result["hits"][0]["rank"] == 1
    assert result["hits"][0]["source_file"] == "惠享贷说明书.md"
    assert result["hits"][1]["heading"] == "正文"
    assert fake.calls[0]["query"] == "惠享贷 利率"
    assert fake.calls[0]["top_k"] == 3
    assert "rewritten_query" in result


def test_execute_search_policy_top_k_override():
    registry = load_registry()
    ctx = make_ctx()
    fake = FakeRetriever()
    ctx.retriever = fake
    registry.execute("search_policy", {"query": "额度", "top_k": 5}, ctx)
    assert fake.calls[0]["top_k"] == 5


def test_list_rules_returns_rule_catalog_without_params():
    registry = load_registry()
    raw = registry.execute("list_rules", {}, make_ctx())
    result = json.loads(raw)
    assert set(result["rules"]) == set(registry.list_rule_names())
