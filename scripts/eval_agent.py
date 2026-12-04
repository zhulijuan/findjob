#!/usr/bin/env python
"""Agent 工具选择评测：双路线（native/langgraph）跑同一标注集，输出首工具准确率与序列准确率。

用法：
    .venv/bin/python scripts/eval_agent.py                      # 双路线全跑
    .venv/bin/python scripts/eval_agent.py --route native       # 只跑自研 loop
    .venv/bin/python scripts/eval_agent.py --note "描述迭代 v2"  # 备注写进报告
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.config import AppConfig, load_config

TESTSET_DEFAULT = "data/eval/agent_testset.jsonl"
TOOLS_YAML = "config/tools.yaml"
RULES_YAML = "config/rules.yaml"


def load_testset(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"测试集不存在: {p}")
    items = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if "question" not in item:  # 兼容首行 meta 说明
            continue
        if "expected_tools" not in item:
            raise ValueError(f"标注缺 expected_tools: {item.get('id')}")
        items.append(item)
    if not items:
        raise ValueError(f"测试集为空: {p}")
    return items


def score_item(item: dict, actual_tools: list[str]) -> dict:
    expected = item["expected_tools"]
    first_tool_match = bool(expected) == bool(actual_tools) and (
        not expected or actual_tools[0] == expected[0]
    )
    return {
        "id": item["id"],
        "type": item.get("type", ""),
        "question": item["question"],
        "expected_tools": expected,
        "actual_tools": actual_tools,
        "first_tool_match": first_tool_match,
        "seq_match": expected == actual_tools,
        "note": item.get("note", ""),
    }


def summarize(records: list[dict]) -> dict:
    routes: dict[str, list[dict]] = {}
    for r in records:
        routes.setdefault(r["route"], []).append(r)
    return {
        route: {
            "first_tool_acc": sum(x["first_tool_match"] for x in rs) / len(rs),
            "seq_acc": sum(x["seq_match"] for x in rs) / len(rs),
            "n": len(rs),
        }
        for route, rs in routes.items()
    }


def _sha12(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def snapshot(config: AppConfig, testset_path: str) -> dict:
    retrieval = config.retrieval
    return {
        "testset_sha": _sha12(testset_path),
        "tools_sha": _sha12(TOOLS_YAML),
        "rules_sha": _sha12(RULES_YAML),
        "model": config.llm.model,
        "retrieval": {
            "mode": retrieval.mode if retrieval else None,
            "rerank": retrieval.rerank.enabled if retrieval else None,
            "rewrite": retrieval.rewrite.enabled if retrieval else None,
        },
    }


def run_native(config: AppConfig, items: list[dict], records: list[dict]) -> None:
    from agent.loop import run_agent
    from agent.registry import ToolContext, ToolRegistry

    registry = ToolRegistry.load(TOOLS_YAML, RULES_YAML)
    ctx = ToolContext(config=config, rules_path=RULES_YAML)  # retriever 首次调用后跨题复用
    for item in items:
        result = run_agent(config, item["question"], registry=registry, ctx=ctx)
        record = score_item(item, [s.tool_name for s in result.steps])
        record.update(
            route="native",
            iterations=result.iterations,
            hit_max=result.hit_max,
            steps=[{"tool": s.tool_name, "arguments": s.arguments} for s in result.steps],
        )
        records.append(record)


def run_langgraph(config: AppConfig, items: list[dict], records: list[dict]) -> None:
    from langgraph_agent.graph import run_langgraph_agent

    for item in items:
        result = run_langgraph_agent(config, item["question"])
        record = score_item(item, [s.tool_name for s in result.steps])
        record.update(
            route="langgraph",
            iterations=result.iterations,
            hit_max=result.hit_max,
            steps=[{"tool": s.tool_name, "arguments": s.arguments} for s in result.steps],
        )
        records.append(record)


ROUTE_RUNNERS = {"native": run_native, "langgraph": run_langgraph}

METRIC_DOC = """## 指标口径说明

| 指标 | 含义 | 风控类比 |
|---|---|---|
| 首工具准确率 | 第一跳选的工具是否正确（拒答题=全程不调工具） | 首 Call 准确率：第一刀切对没有 |
| 序列准确率 | 完整工具调用序列与标注一致（顺序敏感） | 决策路径完整复现率 |

拒答题（expected_tools=[]）调用任何工具即双指标均判错。工具描述即提示词——本评测的迭代抓手是改写 tools.yaml 的 description，而不是改模型。"""


def render_markdown(summary: dict, ts: str, testset_path: str, records: list[dict], note: str | None) -> str:
    lines = [
        f"# Agent 工具选择评测（{ts}）",
        "",
        f"- 测试集：{testset_path}",
    ]
    if note:
        lines.append(f"> 备注：{note}")
    lines += [
        "",
        "| 路由 | 首工具准确率 | 序列准确率 | n |",
        "|---|---|---|---|",
    ]
    for route, m in summary.items():
        lines.append(f"| {route} | {m['first_tool_acc']:.1%} | {m['seq_acc']:.1%} | {m['n']} |")

    misses = [r for r in records if not r["seq_match"]]
    if misses:
        lines += ["", "## 失分明细", "", "| 路由 | id | 题目 | 期望序列 | 实际序列 |", "|---|---|---|---|---|"]
        for r in misses:
            q = r["question"][:24] + ("…" if len(r["question"]) > 24 else "")
            exp = " → ".join(r["expected_tools"]) or "（不调工具）"
            act = " → ".join(r["actual_tools"]) or "（不调工具）"
            lines.append(f"| {r['route']} | {r['id']} | {q} | {exp} | {act} |")
    else:
        lines += ["", "## 失分明细", "", "全部通过。"]

    lines += ["", METRIC_DOC, ""]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Agent 工具选择准确率评测（双路线）")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--testset", default=TESTSET_DEFAULT)
    parser.add_argument("--route", choices=["native", "langgraph", "both"], default="both")
    parser.add_argument("--note", help="本次评测备注（写进报告）")
    args = parser.parse_args()

    config = load_config(args.config)
    items = load_testset(args.testset)
    routes = ["native", "langgraph"] if args.route == "both" else [args.route]

    records: list[dict] = []
    for route in routes:
        ROUTE_RUNNERS[route](config, items, records)

    if not records:
        print("无评测记录")
        return
    summary = summarize(records)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("logs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"agent_eval_{ts}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        meta_line = {"_meta": {"ts": ts, "routes": routes, **snapshot(config, args.testset), "note": args.note}}
        f.write(json.dumps(meta_line, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md_path = out_dir / f"agent_eval_{ts}.md"
    md_path.write_text(render_markdown(summary, ts, args.testset, records, args.note), encoding="utf-8")

    print(md_path.read_text(encoding="utf-8"))
    print(f"明细: {jsonl_path}")


if __name__ == "__main__":
    main()
