# WeKnora 平台化部署记录（W4 双路线之二）

> 2026-11-29~30 部署 ｜ 本文档不含任何密钥 ｜ 自研路线见 [harness-plan.md](harness-plan.md)

## 为什么有两条路线

| | 自研 harness（代码化） | WeKnora（平台化） |
|---|---|---|
| 定位 | 证明底层能力：分块/混合检索/评测体系全部手写 | 证明交付能力：开箱即用的企业级知识库 |
| 技术栈 | Python + FAISS + rank-bm25 | Go + Vue + SQLite(FTS5+sqlite-vec) |
| 检索架构 | BM25+向量 RRF 融合、rerank、查询改写 | **完全同构**：混合检索+RRF+Rerank+改写 |
| 评测 | 自建 25 条标注集 + recall/MRR 多配置对比 | 内置召回率评测（另可用同一测试集横评） |
| 面试话题 | 检索原理、评测方法论 | 平台化 vs 代码化选型、私有化交付 |

两路线共用：同一份语料（`data/corpus/`）、同一套模型服务（DeepSeek 对话 + SiliconFlow BGE-M3/bge-reranker）、同一份 25 条标注测试集（`data/eval/crossroute_testset.jsonl`，gold 用路线无关锚点表达）。

## 部署过程（Lite 单机版，零 Docker 依赖）

1. **源码获取**：GitHub 直连不稳定，用 gitee 官方镜像 `gitee.com/mirrors/weknora`（每日同步）
2. **编译**：`make build-lite` = 前端 npm build（npmmirror 加速）→ Go CGO 构建（goproxy.cn 加速，sqlite_fts5 标签）
3. **踩坑记录**（面试素材）：
   - vite less 预处理器 `timed-out`：Node 堆内存加到 4G + 空闲时段构建解决；首次失败根因是 IDE 占用 45% CPU
   - 链接器 `-Wl,-no_warn_duplicate_libraries` 不被老版 CLT ld 识别：去掉该参数手动执行 go build
   - lima 二进制树需用户前缀安装（`~/.local/opt`，`/usr/local` 非 bin 子目录不可写）
4. **启动**：`./WeKnora-lite`（加载 `.env.lite`，SQLite 本地存储，550 个路由，监听 :8080）

## 模型与知识库配置（Web UI 完成）

- 模型管理添加 3 个：DeepSeek（对话，base_url api.deepseek.com）、SiliconFlow BAAI/bge-m3（Embedding，**向量维度 1024**）、SiliconFlow BAAI/bge-reranker-v2-m3（ReRank）
- 知识库「信贷知识库v1」：导入 4 份语料（1 份监管文件 + 3 份合成文档），全部索引完成
- 账户：本地实例账户两名（admin + 个人账号），凭据本地保管不入库

## 验收

- Web 界面问答带引用溯源（点击引用可溯源到原文档）
- 双路线横评：`data/eval/crossroute_testset.jsonl` 25 题、gold 用「源文档+条款+逐字短语」锚点表达，适配任意分块方案
