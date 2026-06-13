import os
import json
import asyncio
from langsmith import traceable
from typing import List, Optional, AsyncGenerator

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool

from app.agent.agent_middleware import get_middleware
from app.agent.agent_tools import rag_summary_tools, get_weather_tools, what_time_is_now, get_user_info_tools, \
    reorder_documents_tools, web_search_tool
from app.core.logger_handler import logger
from app.core.context_manager import ContextBudget, HistoryCompressor, get_token_counter
from app.services import session_manager as sm
from app.utils.prompt_loader import load_prompt


class AgentFactory:
    """
    生产 Agent 工厂类
    支持：
    - 每次调用创建全新的 AgentExecutor 实例
    - 动态注入工具、提示词、模型配置
    - 支持异步流式调用
    """

    def __init__(
            self,
            model: str = "qwen3-max",
            api_key: Optional[str] = None,
            default_tools: Optional[List[BaseTool]] = None,
            default_middleware: Optional[List] = None,
            default_system_prompt: Optional[str] = None,
    ):
        """
        初始化工厂配置（仅配置，不创建实例）
        :param model: 默认模型名称
        :param api_key: 默认 API Key（不传则从env读取）
        :param default_tools: 默认工具列表
        :param default_system_prompt: 默认系统提示词
        """
        self.model = model
        self.api_key = api_key or os.getenv("CHAT_API_KEY")
        self.default_tools = default_tools or self._get_default_tools()
        self.default_middleware = default_middleware or self._get_default_middleware()
        self.default_system_prompt = default_system_prompt or self._get_default_system_prompt()

    @staticmethod
    def _get_default_tools() -> List[BaseTool]:
        """获取默认工具列表"""
        return [
            rag_summary_tools,
            web_search_tool,
            get_weather_tools,
            what_time_is_now,
            get_user_info_tools,
            reorder_documents_tools,
        ]

    def _get_default_middleware(self) -> List:
        """获取默认中间件列表"""
        return get_middleware()

    @staticmethod
    def _get_default_system_prompt() -> str:
        """获取默认系统提示词"""
        return load_prompt('main_prompt')

    def _create_chat_model(self, custom_model: Optional[str] = None):
        """内部方法：创建聊天模型实例"""
        # 使用阿里云DashScope
        api_key = os.getenv("ALIYUN_ACCESS_KEY_SECRET")
        base_url = os.getenv("ALIYUN_BASE_URL")
        
        return ChatTongyi(
            model=custom_model or self.model,
            api_key=api_key,
            streaming=True,
            top_p=0.7,
        )

    def _create_prompt(self, custom_system_prompt: Optional[str] = None) -> ChatPromptTemplate:
        """内部方法：创建提示词模板"""
        return ChatPromptTemplate.from_messages([
            ("system", "{system_prompt}"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])

    def create_agent_executor(
            self,
            custom_tools: Optional[List[BaseTool]] = None,
            custom_model: Optional[str] = None,
            custom_system_prompt: Optional[str] = None,
            verbose: bool = True,
            return_intermediate_steps: bool = True,
            **kwargs
    ) -> AgentExecutor:
        """
        核心工厂方法：创建全新的 AgentExecutor 实例
        每次调用都会生成新的实例，彻底避免全局状态污染

        :param custom_tools: 自定义工具列表（覆盖默认）
        :param custom_model: 自定义模型（覆盖默认）
        :param custom_system_prompt: 自定义系统提示词（覆盖默认）
        :param verbose: 是否打印详细日志
        :param return_intermediate_steps: 是否返回中间步骤
        :param kwargs: 其他 AgentExecutor 参数
        :return: 全新的 AgentExecutor 实例
        """
        # 1. 创建组件（每次都重新创建，避免全局状态污染）
        chat_model = self._create_chat_model(custom_model)
        prompt = self._create_prompt()
        tools = custom_tools or self.default_tools
        system_prompt = custom_system_prompt or self.default_system_prompt

        # 2. 创建 Agent
        agent = create_tool_calling_agent(chat_model, tools, prompt)

        # 3. 创建 Executor
        return AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=verbose,
            return_intermediate_steps=return_intermediate_steps,
            **kwargs
        )


# 初始化全局工厂配置
agent_factory = AgentFactory()


def get_agent_executor():
    """
    获取AgentExecutor实例，用于LangGraph
    :return: AgentExecutor实例
    """
    return agent_factory.create_agent_executor()


async def _extract_and_update_user_memory(user_id: str, session_history: List[tuple]):
    """
    后台异步任务：两阶段提取用户长期记忆。
    阶段一：HistoryCompressor 将旧对话压缩成摘要（滤除临时问答噪声）
    阶段二：LLM 从摘要中提取关键事实，与已有记忆合并
    不阻塞主流程，静默失败。
    """
    try:
        if len(session_history) < 5:
            return  # 对话太短，不值得提取

        # 获取已有记忆
        existing = await sm.session_manager.get_user_memory(user_id)

        # ---- 阶段一：压缩旧对话 ----
        # 将 raw history 转为 LangChain 消息
        msgs: List[BaseMessage] = []
        for user_msg, ai_msg in session_history:
            msgs.append(HumanMessage(content=user_msg))
            msgs.append(AIMessage(content=ai_msg))

        # 用 HistoryCompressor 的 summarize 策略压缩
        counter = get_token_counter()
        compressor = HistoryCompressor(counter=counter)
        summary_llm = agent_factory._create_chat_model()
        # 给旧对话摘要 3000 token 的预算，足够生成一份结构化的摘要
        compressed = await compressor.summarize(msgs, available_budget=3000, llm=summary_llm)

        # 提取摘要文本（第一个 SystemMessage 就是旧对话的摘要）
        summary_text = ""
        for msg in compressed:
            if isinstance(msg, SystemMessage) and "[更早的对话摘要]" in (msg.content or ""):
                summary_text = msg.content.replace("[更早的对话摘要]\n", "")
                break

        if not summary_text:
            logger.info(f"【用户记忆提取】无需更新（对话太短，无摘要生成）")
            return

        # ---- 阶段二：从摘要中提取关键事实 ----
        extract_prompt = (
            "从以下对话摘要中提取用户的关键信息（偏好、背景、关注话题、使用习惯等）。"
            "只提取事实性的、跨会话有价值的信息，排除临时的问答噪声。"
            "用简洁的要点列出。\n\n"
        )
        if existing:
            extract_prompt += f"已有记忆：\n{existing}\n\n"
        extract_prompt += f"当前会话摘要：\n{summary_text}\n\n"
        extract_prompt += "请合并新旧信息，去重，输出更新后的完整记忆（不超过500字）："

        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        chain = PromptTemplate.from_template("{input}") | summary_llm | StrOutputParser()
        result = await chain.ainvoke({"input": extract_prompt})

        if result and len(result.strip()) > 10:
            await sm.session_manager.update_user_memory(user_id, result.strip())
            logger.info(f"【用户记忆提取】user={user_id}, 记忆长度={len(result.strip())}字符")

    except Exception as e:
        logger.warning(f"【用户记忆提取】失败: {e}")


async def get_agent_response(
        query: str,
        history: Optional[List[tuple]] = None,
        custom_tools: Optional[List[BaseTool]] = None,
        **kwargs
):
    """
    获取 Agent 响应（使用工厂创建实例）
    :param query: 用户查询
    :param history: 会话历史 [(user_msg, assistant_msg), ...]
    :param custom_tools: 自定义工具（可选，用于动态切换工具）
    :param kwargs: 其他工厂参数
    :return: 响应结果
    """
    try:
        # 1. 从工厂获取全新的 Executor 实例
        agent_executor = agent_factory.create_agent_executor(custom_tools=custom_tools, **kwargs)

        # 2. 构建聊天历史
        chat_history: List[BaseMessage] = []
        if history:
            for user_msg, assistant_msg in history:
                chat_history.append(HumanMessage(content=user_msg))
                chat_history.append(AIMessage(content=assistant_msg))

        # ---- 上下文预算管理 ----
        counter = get_token_counter()
        sys_prompt_tokens = counter.count(agent_factory.default_system_prompt)
        budget = ContextBudget(
            model_window=32768,
            system_prompt_tokens=sys_prompt_tokens,
            reserved_output=1024,
            safety_margin=0.90,
        )
        available = budget.available()
        compressor = HistoryCompressor(counter=counter)
        summary_llm = agent_factory._create_chat_model()
        chat_history = await compressor.compress(
            chat_history, available, strategy="summarize", llm=summary_llm,
        )

        # 3. 流式执行
        full_response = []
        steps = []
        async for chunk in agent_executor.astream({
            "input": query,
            "chat_history": chat_history,
            "system_prompt": agent_factory.default_system_prompt
        }):
            if "output" in chunk:
                full_response.append(chunk["output"])
            elif "intermediate_steps" in chunk:
                for action, observation in chunk["intermediate_steps"]:
                    # 记录日志
                    logger.info(f"\n\n🧠 [Agent 思考] {action.log}")
                    logger.info(f"🛠️ [调用工具] {action.tool}")
                    logger.info(f"📥 [工具输入] {action.tool_input}")
                    logger.info(f"📤 [工具结果] {observation}\n")
                    # 收集步骤
                    steps.append({
                        "thought": action.log,
                        "tool": action.tool,
                        "tool_input": action.tool_input,
                        "tool_output": observation
                    })

        return {
            "response": "".join(full_response) if full_response else "抱歉，我无法理解您的请求。",
            "steps": steps
        }

    except Exception as e:
        logger.error(f"Agent 执行错误: {str(e)}", exc_info=True)
        return {
            "response": f"抱歉，处理您的请求时出现了错误: {str(e)}",
            "steps": []
        }

@traceable
async def get_agent_stream_response(
        query: str,
        session_id: str,
        user_id: str,
        custom_tools: Optional[List[BaseTool]] = None,
        **kwargs
) -> AsyncGenerator[str, None]:
    """
    获取 Agent 流式响应
    :param query: 用户查询
    :param session_id: 会话 ID
    :param user_id: 用户 ID
    :param custom_tools: 自定义工具（可选）
    :param kwargs: 其他参数
    :return: 流式响应生成器
    """
    try:
        logger.info(f"【Agent流式响应】开始处理请求，用户ID: {user_id}, 会话ID: {session_id}, 查询: {query}")

        # 获取会话历史
        history = await sm.session_manager.get_history(session_id, user_id)
        logger.info(f"【Agent流式响应】获取会话历史成功，历史记录数: {len(history)}")

        # 构建聊天历史
        chat_history: List[BaseMessage] = []

        # ---- 跨 session 长期记忆 ----
        user_memory = await sm.session_manager.get_user_memory(user_id)
        if user_memory:
            chat_history.insert(0, SystemMessage(content=f"[用户历史记忆]\n{user_memory}"))
            logger.info(f"【Agent流式响应】加载用户长期记忆: {len(user_memory)}字符")

        if history:
            for user_msg, assistant_msg in history:
                chat_history.append(HumanMessage(content=user_msg))
                chat_history.append(AIMessage(content=assistant_msg))

        # ---- 上下文预算管理 ----
        counter = get_token_counter()
        sys_prompt_tokens = counter.count(agent_factory.default_system_prompt)
        budget = ContextBudget(
            model_window=32768,            # qwen3-max = 32K
            system_prompt_tokens=sys_prompt_tokens,
            reserved_output=1024,
            safety_margin=0.90,
        )
        available = budget.available()
        compressor = HistoryCompressor(counter=counter)
        # Agent 路径：超出预算的旧消息 → LLM 压缩成摘要保留
        summary_llm = agent_factory._create_chat_model()
        chat_history = await compressor.compress(
            chat_history, available, strategy="summarize", llm=summary_llm,
        )
        logger.info(
            f"【Agent流式响应】上下文管理: 原始={len(history)}轮, "
            f"压缩后={len(chat_history)//2}轮, 预算={available}tokens"
        )

        # 从工厂获取全新的 Executor 实例
        agent_executor = agent_factory.create_agent_executor(custom_tools=custom_tools, **kwargs)

        # 流式执行
        full_response = []
        steps = []

        # 先发送初始响应
        yield f"data: {json.dumps({'type': 'response', 'content': '', 'session_id': session_id}, ensure_ascii=False)}\n\n"

        # 使用agent_executor的astream方法获取流式响应
        async for chunk in agent_executor.astream({
            "input": query,
            "chat_history": chat_history,
            "system_prompt": agent_factory.default_system_prompt
        }):
            if "output" in chunk:
                chunk_content = chunk["output"]
                full_response.append(chunk_content)
                
                # 逐字发送输出，实现流式效果
                for char in chunk_content:
                    yield f"data: {json.dumps({'type': 'response', 'content': char}, ensure_ascii=False)}\n\n"
                    # logger.info(f"【debug】当前字符: {char}")
                    await asyncio.sleep(0.02)  # 控制输出速度，实现逐字打印效果
            elif "intermediate_steps" in chunk:
                for action, observation in chunk["intermediate_steps"]:
                    # 记录日志
                    logger.info(f"\n\n🧠 [Agent 思考] {action.log}")
                    logger.info(f"🛠️ [调用工具] {action.tool}")
                    logger.info(f"📥 [工具输入] {action.tool_input}")
                    logger.info(f"📤 [工具结果] {observation}\n")
                    # 收集步骤
                    steps.append({
                        "thought": action.log,
                        "tool": action.tool,
                        "tool_input": action.tool_input,
                        "tool_output": observation
                    })

        response = "".join(full_response) if full_response else "抱歉，我无法理解您的请求。"

        # 添加到会话历史
        await sm.session_manager.add_message(session_id, user_id, query, response)
        logger.info(f"【Agent流式响应】添加到会话历史成功")

        # 后台异步更新用户长期记忆（不阻塞响应）
        asyncio.create_task(_extract_and_update_user_memory(user_id, history))

        # 发送结束标记
        yield f"data: {json.dumps({'type': 'done', 'session_id': session_id}, ensure_ascii=False)}\n\n"
        logger.info(f"【Agent流式响应】处理完成，会话ID: {session_id}")
    except Exception as e:
        logger.error(f"【Agent流式响应】处理请求失败: {e}", exc_info=True)
        # 发送错误信息
        error_message = f"错误: {str(e)}"
        yield f"data: {json.dumps({'type': 'error', 'content': error_message, 'session_id': session_id}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"