# 🚀 RAG 对话系统

<div align="center">

[![Stars](https://img.shields.io/github/stars/krccc11/LangChain-RAG-FastAPI-Service?style=flat-square&label=Stars&color=orange)](https://github.com/krccc11/LangChain-RAG-FastAPI-Service/stargazers)
[![Forks](https://img.shields.io/github/forks/krccc11/LangChain-RAG-FastAPI-Service?style=flat-square&label=Forks&color=green)](https://github.com/krccc11/LangChain-RAG-FastAPI-Service/network/members)
[![Python](https://img.shields.io/badge/python-v3.12-blue.svg)](https://www.python.org/downloads/)

**基于 FastAPI + LangChain 的企业级 RAG 智能问答系统**

</div>

## 📋 目录

- [项目简介](#项目简介)
- [系统架构](#系统架构)
- [核心特性](#核心特性)
- [消融实验](#消融实验)
- [快速开始](#快速开始)
- [技术栈](#技术栈)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [评测指南](#评测指南)
- [开发指南](#开发指南)
- [故障排除](#故障排除)

---

## 项目简介

这是一个基于 **FastAPI + LangChain** 构建的企业级智能对话系统，集成了先进的 **RAG（检索增强生成）** 技术。系统围绕"检索准确性"做了大量工程优化，能够基于本地知识库文档提供高精度的智能问答服务。

**核心设计理念**：让检索系统在用户换一种问法时，仍然返回一致、准确的结果。

---

## 系统架构

```mermaid
flowchart TD
    subgraph 前端层["前端层"]
        A["Vue 3 用户界面"] -->|"Axios 请求"| B["API Gateway"]
        C["状态管理 Pinia"] -->|"会话/主题"| B
    end

    subgraph API层["API 路由层"]
        B -->|"REST"| E["Chat Router"]
        E -->|"JWT 认证"| F["认证中间件"]
        E -->|"限流 100/min"| G["RateLimit MW"]
    end

    subgraph 业务层["业务服务层"]
        E -->|"智能分流"| H["RagService"]
        H -->|"检索"| J["VectorStoreService"]
        H -->|"重排序"| M["ReorderService"]
        H -->|"缓存"| CACHE["查询缓存"]
    end

    subgraph 检索策略["检索策略"]
        J -->|"语义检索"| VEC["Vector Retriever<br/>(ChromaDB)"]
        J -->|"关键词检索"| BM25["BM25 Retriever<br/>(模块级缓存)"]
        VEC --> ENS["EnsembleRetriever<br/>(动态权重)"]
        BM25 --> ENS
    end

    subgraph AI模型["AI 模型服务"]
        H -->|"LLM 问答"| LLM["qwen3-max<br/>(DashScope API)"]
        J -->|"文本嵌入"| EMB["qwen3-embedding:0.6b<br/>(Ollama 本地)"]
        M -->|"精排"| RERANK["Qwen3-Reranker-0.6B<br/>(Sentence-Transformers)"]
    end

    subgraph 缓存层["缓存层"]
        CACHE -->|"L1 LRU<br/>MD5 精确 + 语义余弦"| L1["进程内存"]
        CACHE -->|"L2 精确匹配"| L2["Redis"]
    end

    subgraph 记忆层["记忆层"]
        E --> AGENT["Agent 路径"]
        AGENT --> CM["ContextManager<br/>TokenCounter + Budget<br/>+ HistoryCompressor"]
        CM --> UM["UserMemory<br/>跨 session 长期记忆"]
        CM --> SESS["MySQL 会话历史"]
    end

    subgraph 存储层["数据存储层"]
        J --> DB_VEC["ChromaDB 向量库"]
        J --> DB_FS["文件系统 (data/)"]
        F --> DB_MYSQL["MySQL (用户/会话/记忆)"]
        UM --> DB_MYSQL
        SESS --> DB_MYSQL
    end
```

### 检索流水线

```
用户提问
  │
  ├─ 查询缓存（L1 MD5 → L1 语义余弦 ≥0.95 → L2 Redis）
  │   └─ 命中 → 直接返回（零 LLM 调用）
  │
  ├─ 智能分流（classify_query）
  │   │
  │   ├─ [Fast 路径] 简单事实查询（~80% 请求）
  │   │   ├─ 短语（<15字）→ HyDE 假设生成 → 向量检索
  │   │   ├─ 中等短语 → 直接混合检索
  │   │   ├─ 短语跳过重排序（检索排序已够准）
  │   │   └─ 1 次 LLM 调用 → 回答
  │   │
  │   └─ [Thorough 路径] 复杂/对比/分析类查询
  │       ├─ 路1: HyDE + 原始查询混合检索
  │       ├─ 路2: 原始查询直接检索（补充 BM25 关键词）
  │       ├─ 双路合并去重
  │       ├─ CrossEncoder 重排序
  │       ├─ 逐文档并发摘要（asyncio.gather）
  │       └─ 合并总结（最多 6 次 LLM 调用）
  │
  └─ 结果写入缓存（含 query embedding）
```

---

## 核心特性

### 检索增强
- **HyDE 假设生成** 📝：用 LLM 先"脑补"答案，再拿假设答案去检索，消除问法差异（"什么是X" ↔ "X是什么"）
- **混合检索** 🔀：BM25 关键词匹配 + 向量语义检索，EnsembleRetriever 动态权重分配
- **CrossEncoder 重排序** 🎯：检索后由 Qwen3-Reranker-0.6B 对文档精排，提升首位命中率
- **智能分流** ⚡：简单查询走 fast path（1 次 LLM 调用），复杂查询走 thorough path（完整流水线）

### 缓存系统
- **两级缓存** 💾：L1 进程内存 LRU（200 条）+ L2 Redis（可选，多进程共享）
- **语义缓存** 🧠：基于 query embedding 余弦相似度（≥0.95），"什么是Django" 和 "Django是什么" 命中同一缓存
- **智能 TTL** ⏱️：时效性查询 5 分钟过期，知识类 30 分钟过期

### 工程品质
- **模块化架构** 🏗️：检索、重排序、缓存、路由各层解耦
- **懒加载设计** ⚡：模型、Redis 全部懒加载 + double-check locking
- **BM25 模块级缓存** 📦：倒排索引进程生命周期只建一次（首次 ~30s，后续 ~5s）
- **文档去重** 🔒：MD5 校验避免重复入库

### 记忆架构 🧠

系统设计了**四层记忆**，各司其职：

```
┌──────────────────────────────────────────────────┐
│ 第一层：知识记忆 (Knowledge Memory)   ChromaDB    │
│ "知识库里有什么"                    持久化到磁盘   │
│ 文档 → 切块 → 向量 → 永久存储                    │
└──────────────────────────────────────────────────┘
            ↓ 检索
┌──────────────────────────────────────────────────┐
│ 第二层：会话记忆 (Session Memory)     MySQL       │
│ "这个 session 聊过什么"             ChatSession   │
│ 每轮对话 user+assistant 全量落库   +ChatMessage   │
└──────────────────────────────────────────────────┘
            ↓ 加载 + 压缩
┌──────────────────────────────────────────────────┐
│ 第三层：工作记忆 (Working Memory)   上下文管理器   │
│ "这一轮 LLM 能看到什么"             TokenCounter  │
│ 全量历史 → 摘要压缩 → 预算控制      +Budget       │
│ 旧对话摘要 + 最近 3 轮原文          +Compressor   │
└──────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│ 第四层：长期记忆 (Long-term Memory)   MySQL       │
│ "这个用户是谁"  跨 session 共享     user_memories │
│ 后台两阶段提取：旧对话→摘要→关键事实→合并写回      │
│ 新 session 自动注入 SystemMessage                 │
└──────────────────────────────────────────────────┘
```

| 层次 | 存哪里 | 生命周期 | 干什么 |
|------|--------|----------|------|
| 知识记忆 | ChromaDB | 永久 | 记住知识库文档内容 |
| 会话记忆 | MySQL `chat_messages` | 永久 | 记住每轮对话原文 |
| 工作记忆 | 不存（每次重算） | 一次 LLM 调用 | 控制 prompt 不超 token 预算 |
| 长期记忆 | MySQL `user_memories` | 永久 | **跨 session** 记住用户偏好/背景 |

**工作记忆的摘要策略**：

```
50 轮对话历史
  ├── 第 1-47 轮 → LLM 压缩成 200 字摘要 → SystemMessage
  └── 第 48-50 轮 → 保留原文
```

**长期记忆的两阶段提取**：

```
当前 session 历史（比如 50 轮）
  │
  ├── 阶段一：HistoryCompressor 压缩
  │     旧对话 → LLM 摘要（滤除临时问答噪声）
  │
  └── 阶段二：LLM 提取关键事实
        摘要 + 已有 user_memory → 合并去重 → 写回 user_memories
```

**上下文预算模型**：

| 参数 | 值 | 说明 |
|------|:--:|------|
| 模型窗口 | 32768 | qwen3-max 上下文上限 |
| system prompt | ~500 tokens | 固定开销 |
| 预留回答 | 1024 tokens | 保证 LLM 能输出完整回答 |
| 安全系数 | ×0.90 | tiktoken 对中文高估 10%，留余量 |
| **实际可用** | **~28000 tokens** | 由对话历史和检索文档瓜分 |

---

## 消融实验

> **运行方式**：`cd backend && .venv/Scripts/python.exe -m eval.run_eval`
>
> 详细说明见 [backend/eval/README.md](backend/eval/README.md)

### 实验设计

20 道测试题（16 正样本 + 4 负样本），按难度分层 L1～L5，4 组检索配置对比，**LLM-as-Judge（qwen3-max）** 评估 top-1 文档相关性。

| 组别 | 检索策略 | LLM 调用数 |
|------|----------|-----------|
| **A** | 纯向量检索（ChromaDB） | 1 |
| **B** | + HyDE 假设文档生成 | 2 |
| **C** | + HyDE + CrossEncoder 重排序 | 2 |
| **D** | + HyDE + 重排序 + BM25 混合检索 | 2 |

### 总体结果

| 指标 | A (纯向量) | B (+HyDE) | C (+Rerank) | D (完整) |
|------|:---------:|:---------:|:-----------:|:--------:|
| **Hit@1（正样本 16 题）** | 62.5% | **81.2%** | **87.5%** | 87.5% |
| **Rejection（负样本 4 题）** | 75.0% | 75.0% | 75.0% | 75.0% |
| **平均耗时** | 2.6s | 13.6s | 16.7s | 62.6s |

### 按难度分层 Hit@1

| 难度 | 题数 | A (纯向量) | B (+HyDE) | C (+Rerank) | D (完整) |
|------|:---:|:---------:|:---------:|:-----------:|:--------:|
| L1 基础定义 | 5 | 80.0% | 100% | 100% | 100% |
| L2 实操应用 | 5 | 60.0% | 100% | 100% | 80.0% |
| L3 跨文档对比 | 4 | 75.0% | 50.0% | 75.0% | 75.0% |
| L5 模糊边界 | 2 | 0.0% | 0.0% | 0.0% | 50.0% |

### 关键结论

| 发现 | 分析 |
|------|------|
| **HyDE 贡献最大（+18.7%）** | 用假设文档替代原始 query 检索，消除问法差异。简单问题（L1/L2）全部命中 |
| **Reranker 锦上添花（+6.3%）** | 对检索结果精排，L3 对比题从 50% 恢复到 75% |
| **混合检索在 Top-1 无增量** | C 和 D 总体持平（87.5%），但在 **L5 模糊题**上 D 是唯一命中的（Q16 Suspense/Teleport） |
| **D 组耗时是硬伤** | 62.6s ≈ C 的 3.8 倍，主要因为 CPU 重排序 20 篇文档。GPU 可降至 ~5-8s |
| **负样本 75% 一致** | 4 题中 3 题正确拒答，Q19（React useEffect）4 组全误判——知识库中包含 React 内容 |
| **L3 下 HyDE 可能过拟合** | B 组在复杂对比题上反而低于 A（50% vs 75%），假设答案的偏差可能误导语义检索 |

> **面试要点**：HyDE 是性价比最高的模块，Reranker 在复杂查询上弥补 HyDE 的不足。混合检索的战略价值在极端查询（L5）而非平均情况。

---

## 快速开始

### 环境要求

| 组件 | 版本要求 |
|------|---------|
| Python | 3.12+ |
| Node.js | 16+ |
| MySQL | 8.0+ |
| Redis | 7.0+ |
| Ollama | latest（本地 embedding 模型） |

### 1. 克隆项目

```bash
git clone https://github.com/krccc11/LangChain-RAG-FastAPI-Service.git
cd LangChain-RAG-FastAPI-Service
```

### 2. 安装依赖

**后端**
```bash
cd backend
uv sync
```

**前端**
```bash
cd front
npm install
```

**用户服务（Django）**
```bash
cd DjangoUserService
uv sync
```

### 3. 环境配置

在 `backend/` 目录下创建 `.env` 文件：

```env
# DashScope API Key（必填）
DASHSCOPE_API_KEY=your_dashscope_api_key
ALIYUN_ACCESS_KEY_SECRET=your_aliyun_key

# 重排序模型路径（可选，自动下载）
RERANKER_MODEL_PATH=D:\Hugging_Face\models\Qwen3-Reranker-0.6B

# 数据库
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_password
DB_NAME=chatbot

# Redis（可选，无 Redis 时自动降级为内存缓存）
REDIS_HOST=localhost
REDIS_PORT=6379

# LangSmith 可观测（可选）
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=rag-service
```

### 4. 拉取本地模型

```bash
# 启动 Ollama
ollama serve

# 拉取 embedding 模型（1024 维）
ollama pull qwen3-embedding:0.6b
```

### 5. 准备知识库

将文档放入 `backend/data/` 目录，支持格式：`.txt` `.pdf` `.md` `.pptx` `.docx`。启动时自动扫描入库。

### 6. 启动服务

#### 方式一：本地开发（推荐）

```bash
# 终端1: 启动 MySQL
net start mysql

# 终端2: 启动 Redis
redis-server

# 终端3: 启动后端
cd backend
uv run uvicorn main:app --reload          # http://localhost:8000

# 终端4: 启动前端
cd front
npm run dev                               # http://localhost:3000

# 终端5: 启动用户服务
cd DjangoUserService
uv run python manage.py runserver 8001    # http://localhost:8001
```

#### 方式二：Docker（仅后端）

```bash
cd backend

# 构建镜像
docker build -t rag-service .

# 启动容器（Ollama/MySQL/Redis 仍需在宿主机运行）
docker run -d \
  --name rag-api \
  -p 8000:8000 \
  --env-file .env \
  -v ./data:/app/data \
  --add-host=host.docker.internal:host-gateway \
  rag-service
```

> **注意**：Docker 镜像仅包含 FastAPI 后端。Ollama（embedding）、MySQL、Redis 等外部服务仍需在宿主机运行。如需 GPU 加速，将基础镜像替换为 `nvidia/cuda:12.8-runtime-ubuntu22.04`。

---

## 技术栈

### 后端核心
| 组件 | 用途 | 说明 |
|------|------|------|
| **FastAPI** | Web 框架 | 异步高性能，自动生成 API 文档 |
| **LangChain** | LLM 编排 | RAG 流水线、Chain、工具调用 |
| **ChromaDB** | 向量数据库 | 轻量级，本地持久化 |
| **Sentence-Transformers** | 重排序 | CrossEncoder Qwen3-Reranker-0.6B |
| **Ollama** | 本地嵌入 | qwen3-embedding:0.6b，1024 维 |
| **DashScope** | 云端 LLM | qwen3-max（通义千问） |
| **MySQL** | 关系数据库 | 会话历史、用户数据 |
| **Redis** | 缓存 | L2 查询缓存 |

### 前端
| 组件 | 用途 |
|------|------|
| **Vue 3** + **Vite** | 前端框架 |
| **Pinia** | 状态管理 |
| **Vue Router** | 路由 |
| **Vue i18n** | 中英文切换 |

---

## 项目结构

```
├── backend/                         # FastAPI 后端
│   ├── app/
│   │   ├── agent/                   # 智能代理模块（ReAct Agent）
│   │   │   ├── agent.py
│   │   │   └── agent_middleware.py
│   │   ├── cache/
│   │   │   └── query_cache.py       # 两级缓存（L1 语义 + L2 Redis）
│   │   ├── config/                  # YAML 配置文件
│   │   │   ├── rag.yaml             # 模型配置
│   │   │   ├── chroma.yaml          # 向量库 + 切分配置
│   │   │   └── agent.yaml           # Agent 工具配置
│   │   ├── core/                    # 基础设施
│   │   │   ├── context_manager.py   # ★ 上下文预算管理 + 记忆压缩
│   │   │   ├── logger_handler.py
│   │   │   ├── rate_limit.py        # 限流中间件
│   │   │   └── failed_response_register.py
│   │   ├── db/                      # 数据库连接
│   │   │   ├── db_config.py         # MySQL
│   │   │   └── redis_config.py      # Redis
│   │   ├── models/                  # ORM 模型
│   │   │   └── chat_history.py
│   │   ├── prompt/                  # 提示词模板
│   │   │   └── rag_summarize.txt
│   │   ├── rag/                     # ★ RAG 核心
│   │   │   ├── rag_service.py       # 检索流水线 + 智能分流
│   │   │   ├── vector_store.py      # 向量库 + BM25 + 混合检索
│   │   │   ├── reorder_service.py   # CrossEncoder 重排序
│   │   │   └── text_spliter.py      # 文档切分
│   │   ├── router/                  # API 路由
│   │   │   ├── chat.py              # 对话接口
│   │   │   ├── chat_service.py      # 会话管理
│   │   │   └── health.py
│   │   ├── schemas/                 # Pydantic 请求模型
│   │   ├── services/                # 业务服务
│   │   └── utils/                   # 工具函数
│   │       ├── factory.py           # 模型工厂（懒加载）
│   │       ├── config.py            # YAML 配置读取
│   │       ├── file_handler.py      # 多格式文件加载
│   │       └── prompt_loader.py
│   ├── data/                        # 知识库文档
│   ├── eval/                        # ★ 消融实验 + 交叉验证
│   │   ├── run_eval.py              # 消融实验脚本
│   │   ├── test_questions.py        # 20 道测试题
│   │   ├── llama_eval.py            # LlamaIndex 交叉验证
│   │   └── README.md                # 评测说明
│   ├── tests/                       # 单元测试
│   ├── main.py                      # 应用入口
│   └── pyproject.toml
├── front/                           # Vue 3 前端
│   └── src/
│       ├── views/                   # 页面组件
│       ├── components/              # 通用组件
│       ├── store/                   # 状态管理
│       └── i18n/                    # 国际化
├── DjangoUserService/               # Django 用户认证服务
└── README.md
```

---

## 配置说明

### 模型配置 (`backend/app/config/rag.yaml`)

```yaml
chat_model_name: qwen3-max               # LLM（DashScope API）
text_embedding_model_name: qwen3-embedding:0.6b  # 本地 Ollama embedding
```

### 向量库 & 切分配置 (`backend/app/config/chroma.yaml`)

```yaml
collection_name: rag_collection_v4
persist_directory: data/chromadb
k: 3                                    # 检索返回 top-K

chunk_size: 500                         # 文档切分大小
chunk_overlap: 50                       # 重叠窗口
separators: ["\n\n", "\n", "。", "！", "？", "!", "?", " ", ""]

data_path: data                         # 知识库目录
allow_knowledge_file_types: ["txt", "pdf", "md", "pptx", "docx"]
```

### 重排序配置

```env
# 本地模型路径（不存在则自动从 HuggingFace 下载）
RERANKER_MODEL_PATH=D:\Hugging_Face\models\Qwen3-Reranker-0.6B
```

---

## 评测指南

### 消融实验

```bash
cd backend
.venv/Scripts/python.exe -m eval.run_eval
```

4 组检索配置（A/B/C/D）× 20 道题，评估 top-1 文档命中率。LLM-as-Judge 使用 qwen3-max 评判相关性。

详见 [backend/eval/README.md](backend/eval/README.md)。

### LlamaIndex 交叉验证

```bash
cd backend
.venv/Scripts/python.exe -m eval.llama_eval
```

评估 **Faithfulness**（回答忠实度）和 **Relevancy**（检索相关性），与消融实验互补。

### 单元测试

```bash
cd backend
.venv/Scripts/python.exe -m pytest tests/ -v
```

---

## 开发指南

### 关键设计决策

| 决策 | 原因 |
|------|------|
| **embedding 用 Ollama 本地部署** | 避免 API 调用延迟，qwen3-embedding:0.6b 仅 ~600MB |
| **Reranker 用 CPU 推理** | Qwen3-Reranker-0.6B 轻量，batch_size=8 后 CPU 可接受；GPU 可进一步加速 |
| **BM25 模块级缓存** | 倒排索引构建 ~30s，模块级单例避免每次请求重建 |
| **语义缓存用纯 Python cosine** | 零依赖，200 条遍历 < 1ms |
| **HyDE 对简单查询单独使用** | 短语（<15 字）直接走 HyDE 检索，保证"X是什么"和"什么是X"一致 |

### 添加新功能

1. RAG 核心逻辑 → `backend/app/rag/`
2. API 路由 → `backend/app/router/`
3. 配置项 → `backend/app/config/*.yaml`
4. 提示词 → `backend/app/prompt/`
5. 评测用例 → `backend/eval/test_questions.py`

---

## 故障排除

| 问题 | 解决方案 |
|------|---------|
| Ollama 连接失败 | 确保 `ollama serve` 运行，检查 base_url 端口为 11434 |
| 重排序模型下载慢 | 手动下载到 `RERANKER_MODEL_PATH` 目录 |
| embedding 维度不匹配 | 切换模型后需删除 `data/chromadb/` 重建向量库 |
| Redis 连接超时 | 无 Redis 时系统自动降级为纯内存缓存，不影响功能 |
| 首次查询慢（~30s） | BM25 首次构建索引的正常开销，后续查询命中缓存 |
| 缓存未命中 | 确认 query 完全一致（MD5）或语义相似（cosine≥0.95） |

---

## Star History

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=krccc11/LangChain-RAG-FastAPI-Service&type=date&theme=dark&legend=top-left" />
  <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=krccc11/LangChain-RAG-FastAPI-Service&type=date&legend=top-left" />
  <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=krccc11/LangChain-RAG-FastAPI-Service&type=date&legend=top-left" />
</picture>
