from typing import List

from langchain_core.tools import tool

from app.core.logger_handler import logger
from app.rag.rag_service import RagService
from app.rag.reorder_service import reorder_service
from app.utils.auth_utils import decode_django_jwt
from app.utils.get_weather import get_weather
from app.utils.web_search import web_search
import datetime

@tool(description="用于从向量数据库里检索文档并生成摘要。如果知识库中有相关内容，返回摘要和文档列表；如果知识库中没有找到相关内容，会返回'【RAG未找到】'信号，此时应使用 web_search_tool 进行联网搜索。")
async def rag_summary_tools(query: str) -> str:
    """RAG 摘要工具"""
    result = await RagService().get_documents_and_summary(query)
    documents = result.get("documents", [])
    summary = result.get("summary", "")

    # ---- RAG 未找到相关文档 → 返回明确信号，让 Agent 知道该联网搜 ----
    if not documents:
        return f"【RAG未找到】知识库中暂无与「{query}」相关的内容。请使用 web_search_tool 进行联网搜索。"

    # 格式化返回结果
    formatted_result = f"摘要: {summary}\n\n"
    formatted_result += "检索到的文档列表（已重排序）:\n"
    for i, doc in enumerate(documents, 1):
        formatted_result += f"{i}. {doc}\n"

    return formatted_result

@tool(description="用于对文档列表进行重排序，传入查询语句query和文档列表documents，返回重排序后的文档列表，包含文档内容和相似度。注意：rag_summary_tools已内置重排序功能，通常不需要单独调用此工具")
async def reorder_documents_tools(query: str, documents: List[str]) -> str:
    """重排序文档工具"""
    result = await reorder_service.reorder_documents(query, documents)
    if result["success"]:
        # 格式化返回结果
        formatted_result = await reorder_service.format_reorder_result(result["documents"])
        # 记录日志
        logger.info(formatted_result)
        return formatted_result
    else:
        return f"重排序失败: {result['error']}"

@tool(description="当用户明确问自己的ID和用户名时，从JWT中获取当前用户ID和用户名，参数为完整的JWT token字符串")
async def get_user_info_tools(token: str) -> str:
    """获取用户信息工具"""
    payload = decode_django_jwt(token)
    if payload:
        user_id = payload.get("user_id", "未知")
        user_name = payload.get("user_name", "未知")
        return f"用户信息：\n- 用户ID: {user_id}\n- 用户名: {user_name}"
    else:
        return "无法解析JWT token，无法获取用户信息"


@tool(description="联网搜索工具，当知识库中找不到相关内容时使用。输入搜索关键词，返回前5条结果的标题、摘要和链接。")
async def web_search_tool(query: str) -> str:
    """联网搜索工具 —— RAG 兜底"""
    result = await web_search(query)
    return result


@tool(description="用于获取天气信息，需要提供城市名称作为参数，你需要从用户输入中提取城市名称，是str类型")
async def get_weather_tools(city: str = None) -> str:
    """获取天气工具"""
    if not city:
        return "请提供城市名称"
    return get_weather(city)


@tool(description="用于获取当前年月日时分的工具")
async def what_time_is_now() -> str:
    """获取当前年月日时分的工具"""
    return f"当前时间是：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"