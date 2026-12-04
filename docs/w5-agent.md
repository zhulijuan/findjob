# W5 记录：Agent 工具调用（自研 loop + LangGraph 双路线）

> 依据 [w5-plan.md](w5-plan.md) 实施，2026-12-04 完成任务 1→5。
> 技术选型（12-02 拍板）：自研 function calling loop + LangGraph 双路线 / 2+1 工具 / YAML 注册 / 10 条标注集评测。

## 一、交付概览

| 组件 | 文件 | 说明 |
|---|---|---|
| 工具注册 | `agent/registry.py`（116 行） | YAML→OpenAI schema 转换、required/type 校验、按名分发；错误 JSON 化供 Agent 自纠 |
| 工具实现 | `agent/tools_impl.py`（44 行） | search_policy（复用 harness Retriever，零新检索代码）/ lookup_rule（规则速查）/ list_rules |
| 规则数据 | `config/rules.yaml` | 8 条结构化规则（额度/利率/公式/阈值/红线），来源标注到文档+条款 |
| 自研路线 | `agent/loop.py`（117 行） | function calling 多轮循环，max_iterations 兜底，hit_max 诊断标志 |
| LangGraph 路线 | `langgraph_agent/graph.py`（163 行） | create_react_agent 托管同一循环；同一 tools.yaml、同一 registry 分发 |
| 评测 | `scripts/eval_agent.py`（211 行） | 10 条标注集 × 双路线，首工具/序列双指标，明细含 hit_max 与参数 |
| 标注集 | `data/eval/agent_testset.jsonl` | 单工具直答 4 / 参数化规则 3 / 组合调用 2 / 拒答 1 |

数据流：`问题 → LLM(工具描述+Schema) → tool_calls → registry 校验执行 → role=tool 回填 → LLM → …/最终答案`，两条路线只在"谁驱动循环"上不同。

## 二、评测迭代实录：工具描述即提示词（核心叙事）

首轮基线暴露的**不是选型错**（首工具全程 100%），而是**终止纪律差**：模型拿到足够依据后继续对冲性调用（a02 禁入情形连调 10 次 search_policy 并撞满 max_iterations 上限）。两轮单变量迭代，全部只改配置、零代码：

| 迭代 | 唯一变量 | 首工具 | 序列 | 失分变化 |
|---|---|---|---|---|
| v1 基线 | — | 100% | 40% | a01-a04/b01/b02 超调 |
| v2 | tools.yaml 两工具描述加终止纪律 | 100% | 50% | a01 修复；a02 仍撞上限 |
| v3 | agent.system_prompt 加调用纪律（保留组合题双依据豁免） | 100% | 80% | 仅剩 a02/b02 |

- **为什么有效**：工具 description 与 system prompt 就是选型行为的"评分卡入参定义"——写得含糊模型就乱用（类比：字段口径不清则评分卡乱取数）
- **hit_max 诊断**：v1 的 a02 跑满 6 轮，从明细无法区分"第 6 轮收尾"还是"撞兜底"，为此给 AgentResult 补 hit_max 标志（异常指标必须可下钻）
- **残留失分**：a02（禁入情形分散在产品说明书与准入条件两处，模型反复凑料）、b02（规则命中后仍检索原文复核，对冲验证习惯）
- **过拟合警示**：10 条标注集，本轮迭代方向（终止纪律）是通用问题而非题目特解，但继续迭代前应先扩测试集

报告链：`logs/eval/agent_eval_20261204_{141110,141719,145209}.md`（v1→v3）。

## 三、双路线横评（旗舰跑批，v3 配置）

| 路由 | 首工具准确率 | 序列准确率 |
|---|---|---|
| native（自研 loop） | 100% | 90% |
| langgraph | 100% | 60% |

**运行间波动必须先看**（temperature=1.0，未固定采样参数）：

| 跑批 | 条件 | native 序列 | langgraph 序列 |
|---|---|---|---|
| 旗舰 151805 | 2 工具 | 90% | 60%（a01/a02/a03/a04 失分） |
| 复测 152003 | 3 工具 | （见第四节） | 60%（a01/a02/a04 失分，a02 从 5 步降到 2 步） |
| 迭代链 145209 | 2 工具 | 80% | — |

- 同配置 native 两次跑批 80%↔90%，langgraph 失分题换了一批但总分持平 → **单次跑批的序列准确率波动 ±10pp，大于路线间差异**
- 稳健结论：**首工具选择两路线都稳定 100%**（4 次跑批无一失手）；序列纪律是两条路线的共同短板，native 略优但在波动范围内
- 改进项（W6）：AgentConfig 支持 temperature 覆盖，正式对比固定低温采样
- 报告：`logs/eval/agent_eval_20261204_151805.md`（旗舰）

## 四、可扩展性验证：新增第 3 个工具零代码改动

验收 checklist 项。新增 `list_rules`（列出可用规则名，供模型不确定 rule_name 时先查清单）：

- 改动面：tools.yaml +5 行、tools_impl.py +3 行、测试 +2 处断言；**loop.py / graph.py 零改动**
- LangGraph 侧经 schema→pydantic 自动转换同步生效，34 项测试全绿
- 3 工具 native 跑批（`agent_eval_20261204_152244`）：首工具 100%、序列 80%——与 2 工具旗舰（90%）同在 ±10pp 波动带内，**无结构性劣化**；全程零误调 list_rules（a02 的中间调用是合理的相关规则 overdue_admission，不是清单工具）

## 五、双路线对比维度（面试可讲）

| 维度 | 自研 loop | LangGraph |
|---|---|---|
| 循环本体 | loop.py 全部 117 行 | 框架托管；graph.py 163 行里循环本体约 0 行 |
| 但总代码没省 | — | schema→pydantic 转换 ~40 行 + 用量日志回调 ~35 行（胶水） |
| 工具实现复用 | registry.execute 直调 | StructuredTool 包装**同一 registry**（同一分发、同一校验、同一 JSON 错误协议） |
| 参数校验层级 | registry 层（错误 JSON 回填自纠） | 双层：pydantic Literal(enum) 绑定层 + registry 层兜底 |
| 可观测/可控 | 每轮消息显式构建、可中途干预 | stream_mode="values" 可观测，干预点在框架内 |
| 用量日志 | LLMClient 原生（meta.task=agent） | 需 BaseCallbackHandler 对齐格式（胶水） |
| 迭代上限语义 | max_iterations = LLM 轮数 | recursion_limit = 节点数（按 2n+2 换算），GraphRecursionError → hit_max 映射 |
| 本周实测 | 首工具 100%、序列 90% | 首工具 100%、序列 60%（波动内略逊） |

**心智模型**：function calling 本质是"模型输出结构化 JSON、执行权在系统侧"——类比风控决策引擎：模型只给决策建议，规则执行在系统侧。LangGraph 买的是状态管理与中断恢复，不是智能；本轮它省掉 ~40 行循环本体，又用 ~75 行胶水还了回去——抽象的收益要看项目规模（多节点/人审/断点续跑时才兑现）。

## 六、踩坑记录

1. **`**kwargs` 后不能跟具名默认参数**（SyntaxError）→ 工厂函数做闭包绑定（`_make_call(registry, ctx, name)`）
2. **后台跑批期间改配置文件**：评测逐题重载 YAML，跑批中途的 tools.yaml 变更会造成混合条件跑批。本次靠文件 mtime + steps 明细（无 list_rules 调用）+ 报告 ts 三方比对排除污染；跑批窗口内不动配置才是纪律
3. **temperature=1.0 的评测波动**：同配置 ±10pp，正式横评必须固定采样参数（W6 补配置项）
4. PyCharm 预暂存文件混入提交 → `git reset --soft` 后按文件精确重排

## 七、用量与成本

- 全部 Agent LLM 调用记入 `logs/usage.jsonl`（meta.task=agent，langgraph 附 route）；W5 当日约 150+ 次 agent 调用，单次 700~2300 tokens
- 评测跑批 ~30 次调用/路线/轮；迭代迭代成本可控，这正是标注集评测的价值

## 八、遗留与 W6 建议

- [ ] a02 语料分散问题（禁入情形跨两文档）→ 语料治理或分块策略，属检索层
- [ ] AgentConfig 增加 temperature（正式对比固定低温）
- [ ] 标注集扩到 25+ 条后再继续描述迭代（防过拟合）
- [ ] WeKnora rerank 阈值实验（W4 横评遗留，独立于 W5）
