from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .registry import ToolContext


def search_policy(ctx: ToolContext, query: str, top_k: int = 3) -> dict:
    """检索信贷政策语料原文（复用 harness Retriever，检索配置走 config.yaml）。"""
    hits, rewritten_query = ctx.get_retriever().search_with_query(query, top_k=top_k)
    return {
        "rewritten_query": rewritten_query,
        "hits": [
            {
                "rank": rank,
                "score": round(score, 4),
                "source_file": chunk["source_file"],
                "heading": chunk["heading"] or "正文",
                "text": chunk["text"],
            }
            for rank, (score, chunk) in enumerate(hits, 1)
        ],
    }


def lookup_rule(ctx: ToolContext, rule_name: str) -> dict:
    """查询结构化规则速查表；规则名不存在时返回可选值提示，让 Agent 自纠。"""
    rules = yaml_rules(ctx.rules_path)
    if rule_name not in rules:
        return {"error": f"未知规则: {rule_name}", "available_rules": list(rules)}
    return {"rule_name": rule_name, **rules[rule_name]}


def list_rules(ctx: ToolContext) -> dict:
    """列出全部可用规则名，供 Agent 在不确定规则名时先查清单。"""
    return {"rules": list(yaml_rules(ctx.rules_path))}


def yaml_rules(rules_path: str) -> dict[str, Any]:
    return (yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or {}).get("rules", {})
