# W4 计划：项目 1 完整版——Streamlit + FastAPI + Docker（里程碑 1）

> 依据《AI转型三个月行动计划》W4 与 [harness-plan.md](harness-plan.md) 能力地图制定
> 技术选型（2026-11-25 拍板）：**Streamlit / 全分层 / compose 双容器 / 本地+README**

## ⚠️ 变更记录（2026-11-29）：平台化路线改道 WeKnora

- **代码化路线（本计划）状态：代码全部完成，仅剩容器化烟测**
  - api/：FastAPI 三端点（/health /ask /rag）+ Pydantic 校验 + 错误映射 ✅
  - ui/：Streamlit 聊天界面，浏览器端到端实测通过 ✅
  - tests/：pytest 7 例全绿（mock harness，不烧 token）✅
  - Dockerfile×2 + docker-compose.yml + .dockerignore + PIP_INDEX_URL 镜像加速参数 ✅
- **受阻**：Docker 运行时安装连环卡死——brew 编译 colima 2h15m 仅完成 go 工具链（Intel Mac 无预编译 bottle，docker CLI/colima/lima 全要 Go 源码构建）；预编译二进制装好后，colima start 又卡在从 GitHub 拉取 VM 基础镜像（colima-core，国内直连龟速，镜像代理被安全策略拦截）
- **决策**：按"绝不停滞"裁剪哲学止损，平台化路线改用腾讯开源 **WeKnora**（github.com/Tencent/WeKnora，29K star，MIT）——其混合检索架构（BM25+向量+RRF+rerank+改写）与 W3 自研管线完全同构，选择 **Lite 单机版**（单进程 + SQLite FTS5/sqlite-vec，零 Docker 依赖，绕开 colima 死锁）
- **新任务结构**：W4R-1 部署可行性验证（✅）→ W4R-2 编译部署 + 语料导入 + 模型配置（DeepSeek/SiliconFlow key 复用）→ W4R-3 验收 + 双路线对比叙事（用 25 条标注测试集横评自研 vs WeKnora，替代原 W8 Dify 对比素材）
- **下方原计划保留**：作为代码化路线的交付物清单与设计文档

## 目标与验收标准

- ✅ **里程碑 1：项目 1 可演示**——浏览器提问，答案带块级引用来源
- 三层架构：Streamlit UI → FastAPI API → harness 纯库，UI 层零业务逻辑
- pytest 覆盖 API 端点正常/异常路径（mock harness，不烧 token）
- docker-compose 一键起 api + ui 双容器；`.env` 不进镜像（数据红线延续）
- **评测闸门**：W4 不改检索逻辑，收尾全量 `--eval` 与基线持平，不持平即回查
- README 更新：mermaid 架构图、效果数据、启动命令

## 架构与数据流

```
浏览器 ──> Streamlit UI (ui/app.py) ──HTTP──> FastAPI (api/main.py) ──函数调用──> harness 纯库
```

| 层 | 职责 | 不做什么 |
|---|---|---|
| ui/ | 聊天界面、模式切换、引用展示、错误提示 | 不 import harness，不碰模型/索引 |
| api/ | 端点、Pydantic 校验、错误→HTTP 码映射、配置加载一次 | 不做界面逻辑 |
| harness | 全部业务能力（任务/检索/用量日志） | 不感知 HTTP/UI 存在 |

## API 端点定义

| 端点 | 方法 | 请求 | 响应 | 错误映射 |
|---|---|---|---|---|
| `/health` | GET | — | `{"status": "ok"}` | — |
| `/ask` | POST | `{"question": str}` | `{"answer", "model"}` | ValueError→400，FileNotFoundError→400，其他→500 |
| `/rag` | POST | `{"question": str}` | `{"answer", "citations": [{rank, source_file, heading, score, chunk_id}], "model"}` | 同上；索引缺失→400 带中文提示 |

- 配置在 FastAPI lifespan 中加载一次，存 `app.state`
- v1 不做流式（YAGNI）；question 长度 1~2000 由 Pydantic 校验

## 目录结构（新增）

```
api/
├── __init__.py
├── main.py            # FastAPI app + 端点
├── schemas.py         # Pydantic 请求/响应模型
├── requirements.txt   # api 容器依赖（不含 streamlit）
└── Dockerfile
ui/
├── app.py             # Streamlit 界面
├── requirements.txt   # 仅 streamlit + httpx（全分层的红利：UI 容器不装 faiss/jieba）
└── Dockerfile
tests/
└── api/test_api.py    # TestClient + monkeypatch mock harness 调用
docker-compose.yml
```

根 requirements.txt 增加 fastapi / uvicorn / streamlit / pytest（本地开发全集）。

## 关键实现点

- **配置路径**：API 以仓库根为工作目录（本地 `uvicorn api.main:app`，容器 WORKDIR /app + volume 挂载），`config/config.yaml` 相对路径一致
- **密钥红线**：Dockerfile 不 COPY `.env`；compose `env_file: .env` 注入环境变量（harness 的 load_dotenv 对已存在环境变量不覆盖）
- **数据挂载**：`data/`、`config/`、`logs/` volume 挂载，索引宿主生成后容器直接用；容器内索引缺失→400 提示"先运行 --build-index"
- **UI 会话**：st.session_state 存历史（role/content/citations），模式切换清空历史
- **API_BASE**：UI 通过环境变量 `API_BASE` 指向 API（本地默认 `http://localhost:8000`，容器内 compose 置 `http://api:8000`）
- **用量日志延续**：API 走同一 LLMClient，logs/usage.jsonl 记录全部调用

## 测试与验收

- tests/api/test_api.py：health 200 / ask 正常（mock）/ question 超长 422 / rag 引用结构（mock）/ ValueError→400
- ui 烟测：浏览器实测（提问→带引用回答→切换模式→断连提示）
- compose 烟测：`docker compose up --build` 两容器健康，UI 经容器网络调通 API
- 评测闸门：全量 `--eval` 与基线持平
- 验收 checklist：
  - [ ] 本地 `uvicorn` + `streamlit` 起服务，浏览器问答带引用
  - [ ] pytest 全绿
  - [ ] `docker compose up --build` 可用，UI→api 容器间调用通
  - [ ] `--eval` 持平
  - [ ] README：mermaid 架构图 + 快速开始（本地/compose 两种启动）+ 效果数据链接

## 任务拆解（预算 ~12h）

| # | 任务 | 预估 | 产出 |
|---|---|---|---|
| 1 | FastAPI 层（schemas + 端点 + 错误映射） | 2h | api/ |
| 2 | pytest API 测试 | 1.5h | tests/api/ |
| 3 | Streamlit UI | 3h | ui/app.py |
| 4 | Docker 双容器 + compose | 2.5h | 两个 Dockerfile + compose |
| 5 | README（架构图/启动/效果数据） | 1.5h | README.md |
| 6 | 评测闸门复测 + commit | 0.5h | eval 持平报告 |

裁剪顺序：Docker → FastAPI（保 Streamlit 演示）→ 不裁评测闸门。

## 风险与应对

| 风险 | 应对 |
|---|---|
| Docker 基础镜像拉取慢（国内网络） | 提前拉 python:3.11-slim；或 pip 走清华镜像层 |
| 容器内路径/权限问题 | WORKDIR /app 统一 + volume 只挂数据不改代码 |
| Streamlit session_state 与模式切换状态串扰 | 切模式即清历史；烟测清单覆盖 |
| 时间不够 | 按裁剪顺序砍；UI 和 eval 闸门不动 |

## W5 预告

Agent 基础：function calling、给知识库挂工具（查额度规则/查政策条款）→"能调工具的风控问答助手"。
