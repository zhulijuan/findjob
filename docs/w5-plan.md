# W5 计划：Agent 基础——function calling 工具调用（双路线）

> 依据《AI转型三个月行动计划》W5 与 [harness-plan.md](harness-plan.md) 制定
> 技术选型（2026-12-02 拍板）：**自研 function calling loop + LangGraph 双路线 / 2 工具 / YAML 注册 / 10 条标注集评测**
> 产出定位：把项目 1 的知识库挂上工具，变成"能调工具的风控问答助手"

## 目标与验收标准

- 自研 Agent loop：OpenAI function calling 多轮工具调用，max_iterations 可配，全部参数外置
- LangGraph 对照：同一 tools.yaml、同一工具实现、同一标注集（双路线方法论第三次落地）
- 工具调用准确率评测：10 条标注集自动跑批（期望工具序列 vs 实际序列）
- 用量日志延续：Agent 的每次 LLM 调用记入 usage.jsonl（meta.task=agent）
- README 更新 + 连续 commit

## 架构与数据流

```
自研路线：
问题 ──> Agent loop（OpenAI function calling）
          ├── 第 1 轮：LLM 看问题+工具描述 → 决定调用哪个工具、传什么参数
          ├── 执行工具（registry 分发到实现函数）→ 结果以 role=tool 消息回填
          ├── 第 2 轮：LLM 看工具结果 → 继续调工具或输出最终答案
          └── max_iterations 兜底（防死循环）
LangGraph 路线：
问题 ──> create_react_agent(同模型, 同工具) ──> 同样的多轮循环（框架托管）

工具实现：
  search_policy ──> harness Retriever（复用 W3 hybrid 检索，零新代码）
  lookup_rule   ──> config/rules.yaml 结构化规则查询
```

## 工具定义（config/tools.yaml 草案）

```yaml
tools:
  search_policy:
    description: 检索信贷政策条款原文。适用于查监管规定、政策条款原文、产品说明细节。
    function: harness.tools.search_policy
    parameters:
      query: {type: string, description: 检索关键词或问题}
      top_k: {type: integer, description: 返回条数, default: 3}
    required: [query]
  lookup_rule:
    description: 查询结构化的信贷规则速查表（额度上限、利率区间、测算公式、监控阈值）。适用于要具体数值和规则口径时。
    function: harness.tools.lookup_rule
    parameters:
      rule_name: {type: string, description: 规则名，可选值见下方枚举, enum: [consumer_credit_limit, interest_rate_range, sme_loan_quota_formula, fpd30_threshold, ...]}
    required: [rule_name]
```

- registry 职责：读 YAML → 校验参数 schema → 转 OpenAI tools 格式（name/description/parameters）→ 按名分发执行 → 返回 JSON 字符串
- 新增工具 = 加一段 YAML + 一个实现函数，Agent 循环零改动

## 规则数据（config/rules.yaml 草案）

从语料中结构化提取（来源标注到文档+条款，数据红线：只含公开+合成数据）：

```yaml
rules:
  consumer_credit_limit:
    regulator: 单户不超过人民币 20 万元，到期一次性还本期限不超 1 年
    product: 惠享贷 1,000 ~ 200,000 元
    source: 监管第六条 / 惠享贷产品要素
  interest_rate_range:
    value: 年化 3.65% ~ 18.00%（按风险等级分档）
    source: 惠享贷产品要素
  sme_loan_quota_formula:
    value: min(年开票额 × 15%, 年纳税额 × 40%)，单户 10 万 ~ 100 万
    source: 微企贷额度与定价
  fpd30_threshold:
    value: 月度 FPD30 > 0.8% 上报风险管理委员会
    source: 微企贷贷后监控要求
  # ...语料中再提取 3~5 条
```

## 标注集（data/eval/agent_testset.jsonl，10 条）

格式：`{"id", "question", "expected_tools": ["search_policy"], "expected_params": {"query": "..."}, "note"}`

覆盖四类：单工具直答（4）、参数化规则查询（3）、组合调用（2：先 lookup_rule 再 search_policy 交叉验证）、无需工具拒答类（1）。评测口径：**首工具准确率**（第一跳工具是否选对）与**序列准确率**（完整序列匹配）双指标。

## 目录结构（新增）

```
agent/
├── __init__.py
├── registry.py        # YAML 工具注册 + schema 转换 + 执行分发
├── tools_impl.py      # search_policy / lookup_rule 实现
└── loop.py            # 自研 function calling Agent 循环
config/tools.yaml      # 工具定义
config/rules.yaml      # 规则数据
data/eval/agent_testset.jsonl
scripts/eval_agent.py  # 工具选择准确率评测（自研 + LangGraph 都跑）
langgraph_agent/       # LangGraph 对照（依赖 langgraph + langchain-openai）
main.py                # 新增 --agent "问题"（--route native|langgraph）
requirements.txt       # + langgraph langchain-openai pytest 已有
```

## 双路线对比维度（W5 产出核心）

| 维度 | 自研 loop | LangGraph |
|---|---|---|
| 代码量 | loop.py 预计 ~100 行 | 框架托管（对比声明式差异） |
| 工具选择准确率 | 同标注集实测 | 同标注集实测 |
| 可控性 | 每轮消息可见、可干预 | 抽象层级更高 |
| 面试话题 | function calling 协议细节 | 框架选型与抽象代价 |

## 任务拆解（预算 ~13h）

| # | 任务 | 预估 | 产出 |
|---|---|---|---|
| 1 | tools.yaml + rules.yaml + registry + tools_impl | 3h | 工具层 |
| 2 | 自研 Agent loop + main.py --agent | 3h | agent/loop.py |
| 3 | 10 条标注集 + eval_agent.py | 2h | 评测层 |
| 4 | LangGraph 对照实现 | 3h | langgraph_agent/ |
| 5 | 双路线横评 + README + commit | 1.5h | 对比记录 |

裁剪顺序：LangGraph 对照 → 组合题标注（保单工具题）→ 不裁自研 loop 和评测。

## 风险与应对

| 风险 | 应对 |
|---|---|
| deepseek-flash function calling 参数幻觉（乱填 rule_name） | 工具实现内校验 enum + 返回可选值提示，让 Agent 自纠 |
| LangGraph API 变动快 | requirements 锁版本；对照实现保持最小 |
| 工具描述差导致选错 | 描述即提示词——用标注集驱动描述迭代（评测的价值场景） |
| Agent 死循环 | max_iterations 硬上限 + 超限输出"已达到工具调用上限" |

## 学习清单（面试可讲）

1. **function calling 协议**：tools 声明 → assistant.tool_calls → role=tool 回填 → 再问，本质是"模型输出结构化 JSON、执行权在你"——类比风控决策引擎：模型只给决策建议，规则执行在系统侧
2. **ReAct 范式**：Reason(想) + Act(调工具) + Observe(看结果) 循环；function calling 是 ReAct 的结构化实现
3. **工具描述 = 提示词**：模型选工具全靠 description，写得含糊就选错——用标注集驱动描述迭代（类比：评分卡入参定义不清则模型乱用字段）
4. **LangGraph 心智模型**：StateGraph 节点+边 vs 裸 while 循环——框架买的是状态管理和中断恢复，不是智能

## 验收 checklist

- [ ] `--agent` 双路由可跑，工具调用序列完整
- [ ] tools.yaml 新增工具不改 Agent 代码（加第 3 个工具验证）
- [ ] eval_agent.py 双路线各出工具选择准确率
- [ ] usage.jsonl 记录 agent 的 LLM 调用
- [ ] README + commit

## W6 预告

结构化输出（JSON Schema + pydantic 校验 + 失败重试）→ 审批材料字段抽取管线（项目 2 前置）。
