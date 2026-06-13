"""
核心接口冒烟测试（Smoke Test）

3 个测试覆盖系统最关键的 3 条链路：
- 应用存活
- 健康检查
- RAG 核心接口
"""


def test_root(client):
    """验证应用能正常启动并响应根路径"""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Hello World"


def test_health_live(client):
    """验证健康检查端点返回正常（不需要 DB/Redis）"""
    response = client.get("/health/live")

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 200
    assert data["data"]["status"] == "ok"


def test_rag_query(client):
    """验证 RAG 核心检索接口：发查询 → 返回回答"""
    response = client.post("/api/rag/query", json={"query": "什么是RAG？"})

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 200
    # 核心断言：回答不为空
    assert len(data["data"]["response"]) > 0
