# 双路线横评记录：自研 harness vs WeKnora（W4R）

> 2026-12-02 ｜ 测试集：`data/eval/crossroute_testset.jsonl`（25 题，22 条带 gold，逐字锚点判定）
> WeKnora 侧：Lite 单机版，知识库"信贷知识库v1"，BGE-M3(1024 维) + bge-reranker-v2-m3 + DeepSeek
> 自研侧：harness hybrid 检索（400/50 条款感知分块 + FAISS + rank-bm25）
> 明细：`logs/eval/weknora_20261202_125837.jsonl`；复现：`scripts/eval_weknora.py`

## WeKnora 五配置对照（同一知识库）

| 配置 | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| vector | 90.9% | 90.9% | 90.9% | 100.0% | 0.920 |
| bm25 | 81.8% | 86.4% | 95.5% | 95.5% | 0.859 |
| hybrid | 86.4% | 90.9% | 95.5% | 95.5% | 0.895 |
| hybrid+rerank | 77.3% | 77.3% | 77.3% | 77.3% | 0.773 |
| hybrid+rerank+rewrite | 81.8% | 81.8% | 81.8% | 81.8% | 0.818 |

## 双路线同题对比

| 配置 | 自研 recall@1 | WeKnora recall@1 | 自研 MRR | WeKnora MRR |
|---|---|---|---|---|
| vector | 81.8% | **90.9%** | 0.861 | **0.920** |
| bm25 | 72.7% | **81.8%** | 0.826 | **0.859** |
| hybrid | 81.8% | **86.4%** | 0.886 | **0.895** |
| hybrid+rerank | **90.9%** | 77.3% | **0.932** | 0.773 |
| hybrid+rerank+rewrite | **90.9%** | 81.8% | **0.920** | 0.818 |

## 关键发现

1. **基础检索：WeKnora 三项全部领先**（vector/bm25/hybrid 的 recall@1 分别 +9.1/+9.1/+4.5pp）。主要红利大概率来自其分块策略（父子分块/自适应分块 vs 自研单层条款分块）——分块差异使这不是纯算法对比，但结论依然是"WeKnora 的默认工程配置更优"。
2. **WeKnora 的 rerank 反而重伤召回**：hybrid+rerank 比它自己的 hybrid 掉了 9.1pp，且 recall@1=@3=@5=@10 完全持平——这是**结果被截断**的典型特征，高度怀疑其 rerank 阶段带了分数阈值（tenant 级 RetrievalConfig 的 Threshold），低于阈值的块被整段丢弃。对照：自研 rerank（无阈值过滤）在同一批题上 +9.1pp。
3. **rewrite 在 WeKnora 侧起正向作用**（77.3%→81.8%），与自研侧改写中性偏负的结论一致：改写对大跨度改述题有效，对已能命中的题是噪音。
4. **公平性说明**：两路线分块策略不同（条款单层 vs 父子/自适应）、embedding 调用参数不同（自研带维度提示、WeKnora 不带），对比结论是"整体方案级"而非"检索算法级"。

## 待办

- [ ] 查 WeKnora tenant 级检索配置的 rerank Threshold 默认值，关闭或调低后重测（预期恢复到 ≥hybrid 水平）
- [ ] WeKnora 开启父子分块（默认已开）的情况下用自研测试集 gold 块级定位，量化分块红利
- [ ] 改写+rerank 叠加实验扩展到更多改述题样本
