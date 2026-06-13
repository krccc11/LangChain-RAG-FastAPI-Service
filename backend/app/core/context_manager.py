"""
上下文预算管理器 —— Agent & RAG 路径共用。

职责：
1. TokenCounter   — 估算文本 token 数（tiktoken 主方案，字符启发式降级）
2. ContextBudget  — 模型窗口 − system prompt − 预留回答 → 可用预算
3. HistoryCompressor — 对话历史超出预算时滑动窗口截断 / LLM 摘要压缩
4. fit_documents() — 根据剩余预算动态决定塞多少文档，替代硬编码数量

使用示例：
    >>> from app.core.context_manager import TokenCounter, ContextBudget, HistoryCompressor, fit_documents
    >>> counter = TokenCounter()
    >>> budget = ContextBudget(
    ...     model_window=32768,
    ...     system_prompt_tokens=counter.count(system_prompt),
    ... )
    >>> available = budget.available()
    >>> compressor = HistoryCompressor(counter=counter)
    >>> compressed = await compressor.compress(chat_history, available)
    >>> docs = fit_documents(reordered_docs, available, counter)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

logger = logging.getLogger(__name__)


# ============================================================
# TokenCounter
# ============================================================

class TokenCounter:
    """估算文本 token 数。

    主方案 tiktoken (cl100k_base) → 已随 langchain 安装。
    降级方案 字符启发式 → len(text) * 0.4。
    """

    def __init__(self, encoding_name: str = "cl100k_base", buffer: float = 0.10):
        """
        :param encoding_name: tiktoken 编码名
        :param buffer: 安全 buffer（10%），确保不超窗口
        """
        self._buffer = buffer
        self._encoder = None
        self._encoding_name = encoding_name
        self._init_encoder()

    def _init_encoder(self):
        try:
            import tiktoken
            self._encoder = tiktoken.get_encoding(self._encoding_name)
            logger.info(f"[TokenCounter] 使用 tiktoken/{self._encoding_name}")
        except Exception:
            self._encoder = None
            logger.warning("[TokenCounter] tiktoken 不可用，降级为字符启发式计数")

    def count(self, text: str) -> int:
        """返回文本的 token 估算数（含 buffer）。"""
        raw = self._raw_count(text)
        return int(raw * (1 + self._buffer))

    def _raw_count(self, text: str) -> int:
        if self._encoder is not None:
            try:
                return len(self._encoder.encode(text))
            except Exception:
                pass
        # 降级：中英文混合，中文 ~2 字符/token，英文 ~4 字符/token
        chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
        other_chars = len(text) - chinese_chars
        return int(chinese_chars * 0.55 + other_chars * 0.25)

    def count_messages(self, messages: Sequence[BaseMessage]) -> int:
        """计算 LangChain 消息列表的总 token 数。"""
        total = 0
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            total += self.count(content)
            total += 4  # 消息分隔符开销
        return total


# ============================================================
# ContextBudget
# ============================================================

@dataclass
class ContextBudget:
    """上下文预算分配器。

    模型窗口 − system prompt − 预留回答 → 可用于 history + documents 的 token 数。
    """

    model_window: int = 32768          # qwen3-max = 32K
    system_prompt_tokens: int = 0      # system prompt 固定消耗（外部传入）
    reserved_output: int = 1024         # 预留回答空间
    safety_margin: float = 0.90         # 窗口利用率（90% = 留 10% 余量）

    def available(self) -> int:
        """扣除固定开销后，可分配给 history + documents 的 token 预算。"""
        overhead = self.system_prompt_tokens + self.reserved_output
        return max(0, int((self.model_window - overhead) * self.safety_margin))


# ============================================================
# HistoryCompressor
# ============================================================

class HistoryCompressor:
    """对话历史压缩器。

    策略：
    - sliding_window: 从最新消息往前取，超出预算的旧消息直接丢弃
    - summarize: 对超出窗口的旧消息调用 LLM 生成摘要（~200 字），替换原始历史
    """

    # 摘要 prompt（轻量，不依赖外部 prompt 文件）
    SUMMARIZE_PROMPT = (
        "请用一段中文（不超过200字）总结以下对话的核心内容，"
        "保留关键事实、用户偏好和重要决策：\n\n"
    )

    def __init__(self, counter: TokenCounter):
        self._counter = counter

    # ---- sliding_window ----

    def sliding_window(
        self,
        chat_history: List[BaseMessage],
        available_budget: int,
    ) -> List[BaseMessage]:
        """
        滑动窗口截断：从最新消息往前取，直到 token 数 ≤ available_budget。
        始终保留成对的 (HumanMessage, AIMessage) —— 不会从中间截断。
        """
        if not chat_history:
            return []

        # 保留偶数条（成对保留）
        pairs: List[List[BaseMessage]] = []
        for i in range(0, len(chat_history) - 1, 2):
            if (isinstance(chat_history[i], HumanMessage) and
                    isinstance(chat_history[i + 1], AIMessage)):
                pairs.append([chat_history[i], chat_history[i + 1]])

        if not pairs:
            return []

        # 从最新（最后一对）往前累积
        kept_pairs: List[List[BaseMessage]] = []
        current_tokens = 0

        for pair in reversed(pairs):
            pair_tokens = self._counter.count_messages(pair)
            if current_tokens + pair_tokens <= available_budget:
                kept_pairs.insert(0, pair)  # 保持时间顺序
                current_tokens += pair_tokens
            else:
                break  # 预算用完，更早的消息丢弃

        if kept_pairs:
            logger.info(
                f"[HistoryCompressor] sliding_window: {len(pairs)} 轮 → {len(kept_pairs)} 轮 "
                f"({current_tokens}/{available_budget} tokens)"
            )
        else:
            # 最后一对单条就超预算，仍然保留（至少有一轮上下文）
            kept_pairs = [pairs[-1]]
            logger.warning(
                f"[HistoryCompressor] 最后一轮单条就超预算，强制保留 "
                f"({self._counter.count_messages(pairs[-1])}/{available_budget} tokens)"
            )

        return [msg for pair in kept_pairs for msg in pair]

    # ---- summarize ----

    async def summarize(
        self,
        chat_history: List[BaseMessage],
        available_budget: int,
        llm=None,
    ) -> List[BaseMessage]:
        """
        摘要压缩：先用 sliding_window 保留最近 N 轮，超出部分调用 LLM 生成摘要，
        将摘要作为 SystemMessage 插入到保留历史之前。

        :param chat_history: 完整对话历史
        :param available_budget: 可用 token 预算
        :param llm: LangChain chat model（可选，不传则回退到 sliding_window）
        """
        if not chat_history or llm is None:
            return self.sliding_window(chat_history, available_budget)

        pairs: List[List[BaseMessage]] = []
        for i in range(0, len(chat_history) - 1, 2):
            if (isinstance(chat_history[i], HumanMessage) and
                    isinstance(chat_history[i + 1], AIMessage)):
                pairs.append([chat_history[i], chat_history[i + 1]])

        if len(pairs) <= 3:
            # 3 轮以内不需要摘要
            return self.sliding_window(chat_history, available_budget)

        # 保留最近 3 轮 + 摘要取代更早的历史
        recent_pairs = pairs[-3:]
        old_pairs = pairs[:-3]

        # 计算摘要预留预算（最多占 available 的 30%）
        summary_budget = int(available_budget * 0.30)
        recent_tokens = self._counter.count_messages(
            [m for pair in recent_pairs for m in pair]
        )

        if recent_tokens >= available_budget:
            return self.sliding_window(chat_history, available_budget)

        # 构建旧对话文本
        old_text = ""
        for pair in old_pairs:
            user_msg = pair[0].content if isinstance(pair[0].content, str) else str(pair[0].content)
            ai_msg = pair[1].content if isinstance(pair[1].content, str) else str(pair[1].content)
            old_text += f"用户: {user_msg[:300]}\n助手: {ai_msg[:300]}\n"

        try:
            from langchain_core.prompts import PromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            prompt = PromptTemplate.from_template(
                self.SUMMARIZE_PROMPT + "{conversation}"
            )
            chain = prompt | llm | StrOutputParser()

            summary_text = await chain.ainvoke({"conversation": old_text})
            # 截断摘要到 summary_budget
            while self._counter.count(summary_text) > summary_budget:
                summary_text = summary_text[:int(len(summary_text) * 0.8)]

            logger.info(
                f"[HistoryCompressor] summarize: {len(pairs)} 轮 → "
                f"摘要({self._counter.count(summary_text)}tokens) + 最近3轮"
            )

            result = [SystemMessage(content=f"[更早的对话摘要]\n{summary_text}")]
            for pair in recent_pairs:
                result.extend(pair)
            return result

        except Exception as e:
            logger.warning(f"[HistoryCompressor] 摘要生成失败，回退 sliding_window: {e}")
            return self.sliding_window(chat_history, available_budget)

    # ---- 统一入口 ----

    async def compress(
        self,
        chat_history: List[BaseMessage],
        available_budget: int,
        strategy: str = "sliding_window",
        llm=None,
    ) -> List[BaseMessage]:
        """
        :param chat_history: LangChain 消息列表
        :param available_budget: 可用 token 预算
        :param strategy: "sliding_window" | "summarize"
        :param llm: 可选 LLM（summarize 策略需要）
        """
        if strategy == "summarize" and llm is not None:
            return await self.summarize(chat_history, available_budget, llm)
        return self.sliding_window(chat_history, available_budget)


# ============================================================
# fit_documents() — 文档自适应填充
# ============================================================

def fit_documents(
    documents: List[str],
    available_budget: int,
    counter: TokenCounter,
    max_chars_per_doc: int = 1500,
    min_docs: int = 1,
) -> List[str]:
    """
    根据 token 预算动态截取文档。

    策略：从高分文档（重排序后靠前）开始逐个填充，
    每篇文档预截断到 max_chars_per_doc 字符，
    累计 token 不超 available_budget。

    :param documents: 已排序的文档内容列表（从高到低相关性）
    :param available_budget: 可用 token 预算
    :param counter: TokenCounter 实例
    :param max_chars_per_doc: 单篇文档最大字符数（预截断）
    :param min_docs: 最少保留文档数（即使超预算也强制保留）
    :return: 适配后的文档列表
    """
    if not documents:
        return []

    fitted: List[str] = []
    current_tokens = 0
    separator_tokens = counter.count("\n\n---\n\n")  # 文档分隔符

    for i, doc in enumerate(documents):
        # 预截断
        truncated = doc[:max_chars_per_doc] if len(doc) > max_chars_per_doc else doc
        doc_tokens = counter.count(truncated)

        # 分隔符开销（第一篇前不加）
        overhead = separator_tokens if fitted else 0

        if i < min_docs:
            # 最少保留数，强制加入
            fitted.append(truncated)
            current_tokens += doc_tokens + overhead
        elif current_tokens + doc_tokens + overhead <= available_budget:
            fitted.append(truncated)
            current_tokens += doc_tokens + overhead
        else:
            logger.info(
                f"[fit_documents] 预算用尽: 已取 {len(fitted)}/{len(documents)} 篇 "
                f"({current_tokens}/{available_budget} tokens)"
            )
            break

    if fitted:
        logger.info(
            f"[fit_documents] 最终: {len(fitted)} 篇文档, "
            f"token={current_tokens}/{available_budget}"
        )

    return fitted


# ============================================================
# 便捷工厂 —— 为项目定制
# ============================================================

# 全局单例（线程安全）
_counter: Optional[TokenCounter] = None


def get_token_counter() -> TokenCounter:
    global _counter
    if _counter is None:
        _counter = TokenCounter()
    return _counter
