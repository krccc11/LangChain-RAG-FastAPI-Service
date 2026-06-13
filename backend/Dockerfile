# ============================================================
# RAG 对话系统 — FastAPI 后端
#
# 构建:  docker build -t rag-service .
# 启动:  docker run -p 8000:8000 --env-file .env rag-service
#
# 外部依赖（不在容器内）:
#   - Ollama (embedding 模型 qwen3-embedding:0.6b)
#   - MySQL (会话存储，可选)
#   - Redis (缓存 L2，可选)
# ============================================================

FROM python:3.12-slim

WORKDIR /app

# 系统依赖：libmagic 用于 python-magic 文件类型检测
RUN apt-get update && \
    apt-get install -y --no-install-recommends libmagic1 && \
    rm -rf /var/lib/apt/lists/*

# uv 包管理器（比 pip 快 10x）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 先复制依赖文件，利用 Docker 缓存层
COPY pyproject.toml uv.lock ./

# 安装依赖（虚拟环境在 .venv/）
RUN uv sync --frozen --no-dev

# 复制源代码
COPY . .

# 创建知识库目录（挂载点）
RUN mkdir -p data chromadb

EXPOSE 8000

# 启动命令
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
