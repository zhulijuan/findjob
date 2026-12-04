import pytest

from scripts.eval_agent import load_testset, score_item, summarize


def test_score_item_first_tool_only_requires_first_match():
    item = {"id": "a01", "question": "测试问题", "expected_tools": ["search_policy"]}
    ok = score_item(item, ["search_policy"])
    bad_seq = score_item(item, ["search_policy", "lookup_rule"])
    wrong = score_item(item, ["lookup_rule"])

    assert ok["first_tool_match"] and ok["seq_match"]
    assert bad_seq["first_tool_match"] and not bad_seq["seq_match"]
    assert not wrong["first_tool_match"] and not wrong["seq_match"]
    assert ok["actual_tools"] == ["search_policy"]


def test_score_item_refusal_case():
    item = {"id": "d01", "question": "无关问题", "expected_tools": []}
    refuse = score_item(item, [])
    called = score_item(item, ["search_policy"])

    assert refuse["first_tool_match"] and refuse["seq_match"]
    assert not called["first_tool_match"] and not called["seq_match"]


def test_score_item_combo_sequence_order_matters():
    item = {"id": "c01", "question": "组合题", "expected_tools": ["lookup_rule", "search_policy"]}
    exact = score_item(item, ["lookup_rule", "search_policy"])
    swapped = score_item(item, ["search_policy", "lookup_rule"])
    missing = score_item(item, ["lookup_rule"])

    assert exact["seq_match"]
    assert not swapped["seq_match"]
    assert swapped["first_tool_match"] is False
    assert missing["first_tool_match"] and not missing["seq_match"]


def test_summarize_accuracy_counts():
    records = [
        {"route": "native", "first_tool_match": True, "seq_match": True},
        {"route": "native", "first_tool_match": True, "seq_match": False},
        {"route": "native", "first_tool_match": False, "seq_match": False},
        {"route": "langgraph", "first_tool_match": True, "seq_match": True},
        {"route": "langgraph", "first_tool_match": True, "seq_match": True},
    ]
    summary = summarize(records)

    assert summary["native"]["first_tool_acc"] == pytest.approx(2 / 3)
    assert summary["native"]["seq_acc"] == pytest.approx(1 / 3)
    assert summary["native"]["n"] == 3
    assert summary["langgraph"]["first_tool_acc"] == 1.0
    assert summary["langgraph"]["seq_acc"] == 1.0
    assert summary["langgraph"]["n"] == 2


def test_load_testset_filters_meta_lines(tmp_path):
    p = tmp_path / "testset.jsonl"
    p.write_text(
        '{"_comment": "第一行是说明，没有 question 字段"}\n'
        '{"id": "a01", "question": "测试问题", "expected_tools": ["search_policy"]}\n'
        "\n",
        encoding="utf-8",
    )
    items = load_testset(str(p))
    assert len(items) == 1 and items[0]["id"] == "a01"
