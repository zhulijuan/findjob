from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from harness.config import AppConfig
from harness.retriever import Retriever


@dataclass
class ToolContext:
    """工具实现运行上下文：配置、规则文件路径，retriever 可注入测试替身。"""

    config: AppConfig | None = None
    rules_path: str = "config/rules.yaml"
    retriever: Retriever | None = None

    def get_retriever(self) -> Retriever:
        if self.retriever is None:
            self.retriever = Retriever(self.config)
        return self.retriever


class ToolRegistry:
    """YAML 工具注册：schema 校验 → OpenAI tools 转换 → 按名分发执行，返回 JSON 字符串。"""

    def __init__(self, tools: dict, rules: dict, rules_path: str):
        self._tools = tools
        self._rules = rules
        self._rules_path = rules_path
        self._fns: dict[str, Callable] = {}

    @classmethod
    def load(cls, tools_path: str | Path, rules_path: str | Path = "config/rules.yaml") -> "ToolRegistry":
        tools = yaml.safe_load(Path(tools_path).read_text(encoding="utf-8")) or {}
        rules = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8")) or {}
        if not tools.get("tools"):
            raise ValueError(f"工具定义为空: {tools_path}")
        return cls(tools["tools"], rules.get("rules", {}), str(rules_path))

    def list_rule_names(self) -> list[str]:
        return list(self._rules)

    def to_openai_tools(self) -> list[dict]:
        out = []
        for name, spec in self._tools.items():
            properties = {}
            for pname, p in spec.get("parameters", {}).items():
                properties[pname] = {k: v for k, v in p.items() if k != "default"}
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": spec["description"],
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": spec.get("required", []),
                        },
                    },
                }
            )
        return out

    def execute(self, name: str, arguments: dict, ctx: ToolContext) -> str:
        result = self._dispatch(name, arguments or {}, ctx)
        return json.dumps(result, ensure_ascii=False)

    def _dispatch(self, name: str, arguments: dict, ctx: ToolContext) -> dict:
        spec = self._tools.get(name)
        if spec is None:
            return {"error": f"未知工具: {name}", "available_tools": list(self._tools)}

        properties = spec.get("parameters", {})
        missing = [r for r in spec.get("required", []) if r not in arguments]
        if missing:
            return {"error": f"缺少必填参数: {', '.join(missing)}", "expected_params": list(properties)}

        kwargs: dict[str, Any] = {}
        for pname, p in properties.items():
            if pname not in arguments:
                if "default" in p:
                    kwargs[pname] = p["default"]
                continue
            type_error = self._check_type(pname, p, arguments[pname])
            if type_error:
                return type_error
            kwargs[pname] = arguments[pname]

        fn = self._resolve(spec["function"])
        try:
            return fn(ctx, **kwargs)
        except Exception as exc:
            return {"error": f"工具执行失败: {exc}"}

    @staticmethod
    def _check_type(pname: str, p: dict, value: Any) -> dict | None:
        ptype = p.get("type")
        if ptype == "string" and not isinstance(value, str):
            return {"error": f"参数 {pname} 应为 string，收到 {type(value).__name__}"}
        if ptype == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
            return {"error": f"参数 {pname} 应为 integer，收到 {type(value).__name__}"}
        return None

    def _resolve(self, dotted_path: str) -> Callable:
        if dotted_path not in self._fns:
            module_name, _, attr = dotted_path.rpartition(".")
            module = importlib.import_module(module_name)
            self._fns[dotted_path] = getattr(module, attr)
        return self._fns[dotted_path]
