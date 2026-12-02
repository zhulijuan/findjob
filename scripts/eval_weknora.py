"""WeKnora 检索评测：同一份 crossroute 测试集跑 5 种配置，与自研 harness 对比。

用法：
    export WEKNORA_API_KEY=<你在 WeKnora 设置→API 集成生成的 key>
    .venv/bin/python scripts/eval_weknora.py --kb-id <你的知识库 ID>

指标口径与 harness/eval.py 完全一致：recall@1/3/5/10、MRR@10；
命中判定 = 检索块文本包含任一逐字 gold_phrase（路线无关锚点）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from dotenv import load_dotenv

from harness.config import load_config
from harness.rewrite import maybe_rewrite_query

CONFIGS = ["vector", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank+rewrite"]
KS = (1, 3, 5, 10)
MRR_K = 10


def load_crossroute(path: str) -> list[dict]:
    return [
        item for item in (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip())
        if "question" in item
    ]


def search(client: httpx.Client, base_url: str, kb_id: str, query: str, mode: str) -> list[dict]:
    params: dict = {"query_text": query, "match_count": MRR_K, "skip_context_enrichment": True}
    if mode == "vector":
        params["disable_keywords_match"] = True
    elif mode == "bm25":
        params["disable_vector_match"] = True
    elif mode in ("hybrid+rerank", "hybrid+rerank+rewrite"):
        params["rerank"] = {"enabled": True}
    resp = client.post(f"{base_url}/api/v1/knowledge-bases/{kb_id}/hybrid-search", json=params)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("data", data)
    if isinstance(results, dict):
        results = results.get("results") or results.get("items") or []
    return results or []


def hit_gold(results: list[dict], gold_phrases: list[str]) -> int | None:
    for rank, r in enumerate(results, 1):
        content = r.get("content") or ""
        if any(p in content for p in gold_phrases):
            return rank
    return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="WeKnora 5 配置检索评测")
    parser.add_argument("--kb-id", required=True, help="知识库 ID")
    parser.add_argument("--base-url", default=os.environ.get("WEKNORA_BASE_URL", "http://localhost:8080"))
    parser.add_argument("--testset", default="data/eval/crossroute_testset.jsonl")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    api_key = os.environ.get("WEKNORA_API_KEY")
    if not api_key:
        raise SystemExit("缺少 WEKNORA_API_KEY（在 WeKnora 设置→API 集成里生成后 export）")

    items = load_crossroute(args.testset)
    harness_config = load_config()  # 改写复用 config.yaml tasks.rewrite（同一提示词）

    all_records: list[dict] = []
    summary: dict[str, dict] = {}
    with httpx.Client(
        base_url=args.base_url,
        headers={"X-API-Key": api_key},
        timeout=120,
    ) as client:
        for mode in CONFIGS:
            recall_hits = {k: 0 for k in KS}
            rr_sum = 0.0
            n_scored = 0
            for item in items:
                question = item["question"]
                used_query = maybe_rewrite_query(harness_config, question) if mode == "hybrid+rerank+rewrite" else question
                try:
                    results = search(client, args.base_url, args.kb_id, used_query, mode)
                except httpx.HTTPStatusError as e:
                    raise SystemExit(f"检索失败（题{item['id']}）: HTTP {e.response.status_code} {e.response.text[:200]}")
                first_rank = hit_gold(results, item["gold_phrases"]) if item["gold_phrases"] else None
                record = {
                    "config": mode,
                    "id": item["id"],
                    "type": item["type"],
                    "question": question,
                    "rewritten_query": used_query,
                    "first_gold_rank": first_rank,
                    "n_hits": len(results),
                }
                all_records.append(record)
                if item["gold_phrases"]:
                    n_scored += 1
                    for k in KS:
                        if first_rank is not None and first_rank <= k:
                            recall_hits[k] += 1
                    if first_rank is not None:
                        rr_sum += 1.0 / first_rank

            summary[mode] = {
                **{f"recall@{k}": recall_hits[k] / n_scored for k in KS},
                "mrr@10": rr_sum / n_scored,
                "n_scored": n_scored,
            }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("logs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"weknora_{ts}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    md_path = out_dir / f"weknora_{ts}.md"
    md_path.write_text(render_markdown(summary, ts, args.kb_id, args.testset, args.note), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))
    print(f"明细: {jsonl_path}")


def render_markdown(summary: dict, ts: str, kb_id: str, testset: str, note: str) -> str:
    lines = [
        f"# WeKnora 检索评测（{ts}）",
        "",
        f"- 知识库：{kb_id}",
        f"- 测试集：{testset}（同一份逐字锚点 gold，与自研 harness 同标准）",
        "- 配置映射：vector=disable_keywords_match；bm25=disable_vector_match；hybrid=默认；rerank=rerank.enabled；rewrite=先 LLM 改写（harness 同一提示词）",
    ]
    if note:
        lines += ["", f"> 备注：{note}"]
    lines += ["", "| 配置 | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |", "|---|---|---|---|---|---|"]
    for name, m in summary.items():
        lines.append(
            f"| {name} | {m['recall@1']:.1%} | {m['recall@3']:.1%} | {m['recall@5']:.1%} | {m['recall@10']:.1%} | {m['mrr@10']:.3f} |"
        )

    baseline = Path("logs/eval/last_state.json")
    if baseline.exists():
        last = json.loads(baseline.read_text(encoding="utf-8"))
        last_summary = last.get("summary", {})
        if last_summary:
            lines += ["", "## 双路线对比（WeKnora vs 自研 harness 同题）", "", "| 配置 | 自研 recall@1 | WeKnora recall@1 | 自研 MRR | WeKnora MRR |", "|---|---|---|---|---|"]
            for name in CONFIGS:
                h = last_summary.get(name, {})
                w = summary[name]
                lines.append(f"| {name} | {h.get('recall@1', 0):.1%} | {w['recall@1']:.1%} | {h.get('mrr@10', 0):.3f} | {w['mrr@10']:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
