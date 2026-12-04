# findjob-llm-harness

配置驱动的 LLM 任务执行框架（Python）。所有模型参数、Prompt 模板、任务定义均外置于配置文件，代码零业务参数——新增任务只改 YAML，不改代码。

> 当前进度：W1 ✅ → W2 RAG 知识库 v1 ✅ → W3 混合检索 + 评测体系 ✅ → W4 双路线 ✅（代码化：Streamlit/FastAPI/容器编排 ✅ ｜ 平台化：WeKnora Lite 部署完成 ✅）——**里程碑 1：项目 1 可演示** → W5 Agent 工具调用 ✅（自研 loop + LangGraph 双路线）→ W6 结构化输出（[docs/harness-plan.md](docs/harness-plan.md)）。

## 功能特性

- **配置驱动**：任务、Prompt 模板、模型参数全部在 `config/config.yaml`，pydantic 严格校验（配错早报错）
- **多 Provider**：兼容 OpenAI 格式的 API 均可接入（DeepSeek、Qwen/DashScope、SiliconFlow 等），改配置即可切换
- **Prompt 模板**：jinja2 渲染，缺失变量立即报错（StrictUndefined）
- **任务级覆盖**：单个任务可覆盖模型、温度、max_tokens、thinking 模式
- **流式输出**：`--stream` 增量打印
- **用量记录**：每次调用自动落盘 token 用量 / 耗时 / 任务名（`logs/usage.jsonl`），LLM 与 embedding 调用均记录
- **环境变量覆盖**：`DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL` 等环境变量优先于配置文件，便于临时切换
- **RAG 知识库**（W2）：中文条款感知分块 → BGE-M3 向量化 → FAISS 检索 → 带引用来源的问答
- **混合检索 + 评测**（W3）：BM25+向量双路召回、RRF 融合、可选 reranker/查询改写；25 条标注测试集一键评测（recall@k / MRR），对比报告落盘
- **服务化 + 界面**（W4）：FastAPI（/health /ask /rag，Pydantic 校验 + 错误映射）+ Streamlit 聊天界面（双模式 + 引用折叠面板）+ docker-compose 双容器
- **双路线**（W4）：同一语料、同一模型、同一测试集，跑「自研 harness」与「腾讯 WeKnora Lite」两条路线，横评对比见 [docs/eval-w3-retrieval.md](docs/eval-w3-retrieval.md) 与 [docs/weknora-deploy.md](docs/weknora-deploy.md)
- **Agent 工具调用**（W5）：function calling 多轮循环 + 工具注册（`config/tools.yaml` 声明即注册，新增工具不改 Agent 代码）；自研 loop 与 LangGraph 双路线共用同一工具实现与标注集，工具选择准确率自动评测；工具选择迭代实录（纯配置迭代 40%→80%）见 [docs/w5-agent.md](docs/w5-agent.md)

## 目录结构

```
findjob/
├── config/config.yaml      # 全部可配置项：provider、模型参数、任务与 Prompt 模板、RAG/Agent 参数
├── config/tools.yaml       # Agent 工具注册（W5）：声明 + JSON Schema 参数，新增工具零代码改动
├── config/rules.yaml       # 结构化规则速查表（W5）：额度/利率/阈值等口径，来源标注到文档+条款
├── harness/
│   ├── config.py           # 配置加载（YAML + 环境变量覆盖）+ pydantic 校验
│   ├── llm.py              # LLM 客户端（含用量日志，普通/流式均记录）
│   ├── embedding.py        # Embedding 客户端（批量，BGE-M3）
│   ├── chunker.py          # 中文条款感知分块（章/条/标题行切分 + 句级 overlap）
│   ├── vectorstore.py      # 向量库抽象 + FAISS 实现（归一化内积 ≡ 余弦）
│   ├── bm25.py             # BM25 稀疏检索索引（jieba 分词 + 自定义词典）
│   ├── fusion.py           # RRF 倒数排名融合
│   ├── reranker.py         # Cross-encoder 精排客户端（bge-reranker-v2-m3）
│   ├── rewrite.py          # LLM 查询改写（开关默认关）
│   ├── retriever.py        # 检索编排：改写 → 双路召回 → 融合 → 精排
│   ├── rag.py              # 建索引 + context 拼装 + RAG 问答
│   ├── eval.py             # 检索评测 runner（recall@k / MRR 多配置对比）
│   └── runner.py           # 任务运行器（模板渲染 + 消息构建）
├── agent/                  # W5 Agent（自研路线）
│   ├── registry.py         # 工具注册：YAML→OpenAI schema 转换、参数校验、按名分发，错误 JSON 化供 Agent 自纠
│   ├── tools_impl.py       # 工具实现：search_policy（复用 Retriever）/ lookup_rule（规则速查）
│   └── loop.py             # function calling 多轮循环（max_iterations 兜底 + hit_max 诊断）
├── langgraph_agent/        # W5 Agent（LangGraph 对照）：同一 tools.yaml、同一 registry 分发
├── main.py                 # 命令行入口
├── scripts/eval_agent.py   # Agent 工具选择准确率评测（首工具/序列双指标，双路线）
├── api/                    # FastAPI 服务层（端点/校验/错误映射）
├── ui/                     # Streamlit 界面（聊天 + 引用展示，零业务逻辑）
├── tests/                  # pytest（TestClient + mock，不烧 token）
├── data/corpus/            # 语料：公开监管文件 + 合成文档（入库）
├── docs/                   # 路线图、周计划、评测对比记录
├── docker-compose.yml      # api + ui 双容器编排
└── .env                    # 密钥（不入库，见 .env.example）
```

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env：DEEPSEEK_API_KEY（platform.deepseek.com/api_keys）
#           SILICONFLOW_API_KEY（siliconflow.cn，RAG 需要）

# 3. LLM 任务
.venv/bin/python main.py --list                              # 查看任务列表
.venv/bin/python main.py --ask "什么是信贷风控中的 FPD30？"    # 即问即答
.venv/bin/python main.py --task intro --var topic=DeepSeek   # 运行配置中的任务

# 4. RAG 知识库问答
.venv/bin/python main.py --build-index                       # 语料 → 分块 → 向量化 → FAISS+BM25 双索引
.venv/bin/python main.py --rag "互联网贷款单户授信额度上限是多少？"  # 带引用来源的问答（hybrid 模式）
.venv/bin/python main.py --rag "FPD30 怎么定义" --stream     # 流式输出

# 5. 检索效果评测（5 配置受控对比，产出 recall/MRR 报告）
.venv/bin/python main.py --eval                              # 默认测试集 data/eval/retrieval_testset.jsonl
.venv/bin/python main.py --eval --note "本次改了什么"          # 变更备注写进报告，自动对比上次指标

# 6. Agent 工具调用问答（W5）
.venv/bin/python main.py --agent "微企贷的授信额度怎么测算？"                # 自研 loop（默认）
.venv/bin/python main.py --agent "同一问题" --route langgraph              # LangGraph 对照路线
.venv/bin/python scripts/eval_agent.py                                    # 工具选择准确率：双路线 × 10 条标注集
```

Agent 数据流：

```
问题 ──> Agent loop（function calling）
          ├── LLM 看问题+工具描述 → 决定调用 search_policy / lookup_rule 及参数
          ├── registry 校验参数 → 分发执行 → 结果 role=tool 回填
          └── LLM 看工具结果 → 继续调工具或输出最终答案（max_iterations 兜底）
```

工具描述即提示词：模型选工具全靠 description，写含糊就选错/超调——用标注集驱动描述迭代（实录见 [docs/w5-agent.md](docs/w5-agent.md)）。

## 界面与服务（W4）

```
浏览器 ──> Streamlit UI (ui/) ──HTTP──> FastAPI (api/) ──函数调用──> harness 纯库
```

- **全分层**：UI 只做展示，业务逻辑在 API 层，harness 保持纯库——各层可独立替换
- **界面**：聊天式问答，双模式切换（自由问答 / 知识库问答），RAG 回答附可展开的引用来源列表
- **容器化**：`.env` 经 env_file 注入不进镜像，data/config/logs volume 挂载；UI 容器不装 faiss/jieba（分层红利）

启动方式二选一（先完成快速开始的第 1、2 步和 `--build-index`）：

```bash
# 方式一：本地直接启动
.venv/bin/python -m uvicorn api.main:app --port 8000
.venv/bin/python -m streamlit run ui/app.py        # 浏览器打开 http://localhost:8501

# 方式二：docker compose 双容器（api 8000 / ui 8501）
docker compose up --build
# 国内加速构建：docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

API 端点：`GET /health`、`POST /ask`（自由问答）、`POST /rag`（知识库问答，响应含 citations 引用列表）。

## RAG 工作原理

```
建索引：data/corpus/*.md ──分块(章/条/标题感知, size+overlap可配)──> BGE-M3 向量化 ──> FAISS 持久化
问答：  问题 ──> 向量化 ──> FAISS top_k 检索 ──> 拼装带来源标注的 context ──> LLM 生成答案 + 引用列表
```

分块策略按中文条款结构（第X章/第X条/标题行）优先切分，超长块按句切分并携带 overlap；语料只用公开监管文件与自写合成文档（数据红线见 [docs/harness-plan.md](docs/harness-plan.md)）。

## 配置说明

三层优先级：**命令行参数 > 环境变量 > config.yaml**。

```yaml
llm:
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY     # 从哪个环境变量读密钥
  model: deepseek-flash
  temperature: 1.0
  max_tokens: 2048
  timeout: 60
  usage_log: logs/usage.jsonl       # 用量日志路径，置 null 关闭

embedding:
  base_url: https://api.siliconflow.cn/v1
  api_key_env: SILICONFLOW_API_KEY
  model: BAAI/bge-m3
  batch_size: 16

vectorstore:
  type: faiss
  index_path: data/index/credit_policy

rag:
  corpus_dir: data/corpus
  chunk_size: 400                   # 块最大字符数
  chunk_overlap: 50                 # 块间重叠
  top_k: 5

tasks:
  intro:
    system_prompt: 你是一个简洁的助手
    user_prompt: 用一句话介绍 {{ topic }}。
    # model: deepseek-v4-pro        # 任务级模型覆盖
    # thinking: true                # 开启思考模式

  rag:
    temperature: 0.1
    system_prompt: 你是信贷政策助手。仅依据提供的资料回答问题……
    user_prompt: |
      资料：
      {{ context }}

      问题：{{ question }}
```

新增任务只需在 `tasks` 下加一段配置，无需改代码。

## Roadmap

见 [docs/harness-plan.md](docs/harness-plan.md)：

- ✅ W2：RAG 信贷政策知识库 v1（分块 / BGE-M3 / FAISS / 带引用问答）
- ✅ W3：混合检索（BM25+向量 RRF 融合）、bge-reranker 精排、查询改写、标注测试集评测（recall@k / MRR 对比记录）
- ✅ W4：FastAPI + Streamlit + docker-compose 产品化封装；双路线（自研 + WeKnora Lite 平台化）——**里程碑 1：项目 1 可演示**
- ✅ W5：Agent 工具调用（自研 function calling loop + LangGraph 对照，tools.yaml 声明式注册，10 条标注集双指标评测）
- W6–W7：结构化输出、规则+模型双引擎
- W9–W11：指标异常归因 Agent + 评测体系（批量跑批 / LLM-as-judge / 结果落盘）
