"""
pytest conftest —— 为所有测试提供 mock 后的 FastAPI TestClient。

策略：在 app 的 import 链触及任何重依赖（Redis、ChromaDB、LLM、DashScope、
cryptography）之前，先把它们全部替换成 sys.modules 里的 MagicMock。
这样 TestClient 只测 HTTP 层（路由、请求解析、响应格式），不触碰真实外部服务。
"""

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

# ============================================================
# 重依赖名单 —— 这些模块在 import 链中会被触及，但测试不需要它们
# ============================================================
HEAVY_MODULES = [
    # Redis
    "redis",
    "redis.asyncio",
    # LLM SDK (DashScope)
    "dashscope",
    "dashscope.aigc",
    "dashscope.aigc.conversation",
    "dashscope.client",
    "dashscope.client.base_api",
    "dashscope.api_entities",
    "dashscope.api_entities.api_request_factory",
    "dashscope.api_entities.http_request",
    "dashscope.api_entities.encryption",
    # cryptography (dashscope 依赖)
    "cryptography",
    "cryptography.hazmat",
    "cryptography.hazmat.primitives",
    "cryptography.hazmat.primitives.ciphers",
    "cryptography.hazmat.bindings",
    "_cffi_backend",
    # chromadb + 向量存储
    "chromadb",
    "chromadb.api",
    "chromadb.api.client",
    "chromadb.api.types",
    "chromadb.config",
    # Ollama embedding
    "langchain_ollama",
    "langchain_chroma",
    # python-magic (文件类型检测)
    "magic",
    # PyTorch (DLL 加载失败)
    "torch",
    # 项目内部重模块 —— 它们会在模块级连接外部服务
    "app.utils.factory",
    "app.rag.vector_store",
    "app.rag.rag_service",
    "app.rag.reorder_service",
    "app.agent.agent",
    "app.agent.agent_tools",
    "app.services.database_session_manager",
]

for mod_name in HEAVY_MODULES:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()


@pytest.fixture
def client():
    """
    FastAPI TestClient —— 三个关键 mock：

    1. Redis 连接函数 → 返回 fake AsyncMock
    2. 用户认证依赖 → 固定 "test-user-id"
    3. ChatService → 固定回答，不调 LLM
    """
    # ---- mock Redis 连接函数 ----
    fake_redis = AsyncMock()
    fake_redis.get.return_value = None
    fake_redis.setex = AsyncMock()
    fake_redis.incr = AsyncMock()

    async def fake_connect_redis():
        return fake_redis

    import app.db.redis_config as rcfg

    rcfg.connect_redis = fake_connect_redis  # type: ignore[attr-defined]

    # ---- 导入 app ----
    from main import app

    # ---- mock 用户认证 ----
    from app.utils.auth_utils import get_current_user_id

    async def fake_auth():
        return "test-user-id"

    app.dependency_overrides[get_current_user_id] = fake_auth

    # ---- mock ChatService ----
    from app.router.chat_service import get_router_service, ChatService

    async def fake_service():
        svc = MagicMock(spec=ChatService)
        svc.handle_rag_query = AsyncMock(
            return_value="RAG（检索增强生成）是一种结合信息检索与文本生成的技术架构……"
        )
        return svc

    app.dependency_overrides[get_router_service] = fake_service

    yield TestClient(app)
