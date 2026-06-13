"""DuckDuckGo 联网搜索 —— RAG 知识库的兜底方案"""
from duckduckgo_search import DDGS


async def web_search(query: str, num_results: int = 5) -> str:
    """
    联网搜索，返回格式化的搜索结果。

    返回格式：
        1. [标题]
           摘要: ...
           链接: https://...
        2. [标题]
           ...

    无结果时返回：
        【联网搜索】未找到与「xxx」相关的结果
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))

        if not results:
            return f"【联网搜索】未找到与「{query}」相关的结果"

        lines = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            body = r.get("body", "无摘要")
            href = r.get("href", "")
            lines.append(f"{i}. {title}\n   摘要: {body}\n   链接: {href}")

        return "\n\n".join(lines)

    except Exception as e:
        return f"联网搜索失败：{str(e)}"
