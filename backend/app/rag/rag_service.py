import asyncio
import time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langsmith import traceable

from app.rag.vector_store import VectorStoreService
from app.rag.reorder_service import reorder_service
from app.utils.factory import get_chat_model
from app.utils.prompt_loader import load_prompt
from app.core.logger_handler import logger
from app.cache.query_cache import cache_get, cache_set
from app.core.context_manager import fit_documents, get_token_counter






# HyDE 假设生成：用户提问后，先让大模型凭空“脑补”一份详细的假设性答案。
# 纯向量检索：拿这份“假设性答案”去向量数据库里捞取最相似的 Top-K 真实文档。
# 交叉编码重排序 (Rerank)：将捞回来的文档通过 reorder_service 进行精细打分和重新排序，剔除不相关内容。
# 两阶段并发总结：
# 取出重排后的前3篇文档，通过异步任务池并发生成各自的独立摘要。
# 将这些独立摘要合并，再次请求大模型，综合生成最终回复给用户。

# 用户提出问题后，系统先用 HyDE 技术生成一份假设性答案，接着根据问题的长短动态分配权重，
# 将这份假设性答案同时交给 BM25 关键词检索和向量语义检索去召回真实文档；
# 随后对捞回来的文档进行重排序并截取前三名，最后通过线程池并发地对这三份文档分别进行总结，并将结果合并输出。


class RagService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = None  # 延迟初始化
        self.prompt_text = load_prompt(prompt_type="rag_summary_prompt")
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.chat_model = get_chat_model()
        self.chain = self._init_chain()
        self.hyde_prompt_template = PromptTemplate.from_template("基于以下问题，生成一个详细的假设性回答，我会根据你的这个假设性回答在向量数据库里检索文档：\n\n问题：{query}\n\n假设性回答：")

    async def initialize_retriever(self, query: str = None):
        """
        初始化检索器
        :param query: 查询语句，用于动态调整权重
        """
        if self.retriever is None:
            self.retriever = await self.vector_store.get_retriever(query)


    def _init_chain(self):
        """初始化链"""
        chain = (
                self.prompt_template
                | self.chat_model
                | StrOutputParser()
        )
        return chain

    @traceable
    async def generate_hypothetical_document(self, query: str) -> str:
        """
        使用HyDE技术生成假设性文档
        :param query: 用户查询
        :return: 假设性文档内容
        """
        try:
            hyde_chain = (
                self.hyde_prompt_template
                | self.chat_model
                | StrOutputParser()
            )
            hypothetical_doc = await hyde_chain.ainvoke({"query": query})
            logger.info(f"【HyDE】生成的假设性文档:\n{hypothetical_doc}")
            return hypothetical_doc
        except Exception as e:
            logger.error(f"【HyDE】生成假设性文档失败: {e}")
            return query

    @traceable
    async def retrieve_document(self, query: str) -> list:
        """使用HyDE+原始查询混合检索 从向量数据库里检索文档"""
        try:
            # 确保检索器已初始化，传递query参数
            if self.retriever is None:
                await self.initialize_retriever(query)

            # 使用HyDE技术生成假设性文档
            logger.info(f"【HyDE】开始处理查询: {query}")
            hypothetical_doc = await self.generate_hypothetical_document(query)

            # 混合检索：原始查询 + HyDE 假设文档
            # 原始查询提供关键词给 BM25，HyDE 提供语义给向量检索
            combined_query = f"{query}\n{hypothetical_doc}"
            logger.info(f"【HyDE】使用混合查询进行检索（原始query+HyDE）")
            documents = await self.retriever.ainvoke(combined_query)
            logger.info(f"【HyDE】检索到 {len(documents)} 个相关文档")

            return documents
        except Exception as e:
            logger.error(f"【HyDE】检索文档失败: {e}")
            return []

    @traceable
    async def reorder_documents(self, query: str, documents: list) -> list:
        """
        对文档进行重排序
        :param query: 查询语句
        :param documents: 文档列表
        :return: 重排序后的文档列表
        """
        result = await reorder_service.reorder_documents(query, documents)
        if result["success"]:
            # 提取重排序后的文档内容
            reordered_documents = [doc.get("document", "") for doc in result["documents"]]
            logger.info(f"【RAG】文档重排序成功，返回 {len(reordered_documents)} 个文档")
            return reordered_documents
        else:
            logger.warning(f"【RAG】重排序失败: {result['error']}")
            return documents

    # ============================================================
    # 智能分流：判断查询复杂度，选择 fast / thorough 路径
    # ============================================================

    @staticmethod
    def _classify_query(query: str) -> str:
        """
        判断查询类型，返回 "fast" 或 "thorough"。
        - fast:   简单事实查询 → 检索 → 1 次 LLM 调用
        - thorough: 复杂/开放问题 → 完整 HyDE + 多文档摘要流水线
        """
        q = query.strip()
        qlen = len(q)

        # ---- 触发 thorough 的条件 ----
        thorough_signals = 0

        # 长查询（>30 字符）通常是复杂问题
        if qlen > 30:
            thorough_signals += 1
        # 多问句（包含 2 个以上问号）
        if q.count("？") + q.count("?") >= 2:
            thorough_signals += 2
        # 比较/对比/分析 类问题
        compare_keywords = ["比较", "对比", "区别", "不同", "优缺点", "vs", "VS",
                           "分析", "总结", "归纳", "综合", "概述", "评价",
                           "compare", "difference", "analyze", "summarize"]
        if any(kw in q for kw in compare_keywords):
            thorough_signals += 2
        # 开放性建议/方案类
        advice_keywords = ["建议", "推荐", "方案", "怎么做", "如何做", "怎么办",
                          "怎么处理", "如何选择", "哪个好", "哪种",
                          "recommend", "suggest", "how to", "which"]
        if any(kw in q for kw in advice_keywords):
            thorough_signals += 1

        if thorough_signals >= 2:
            logger.info(f"[智能分流] 复杂查询 → thorough path (信号={thorough_signals})")
            return "thorough"
        logger.info(f"[智能分流] 简单查询 → fast path (信号={thorough_signals})")
        return "fast"

    @traceable
    async def fast_path(self, query: str, history: list = None) -> dict:
        """
        快速路径：检索 → 重排序 → 1 次 LLM 回答。
        跳过 HyDE 和逐文档摘要，适合 80% 的事实类查询。
        LLM 调用数：1 次（比 thorough 少 4 次）
        """
        t0 = time.time()

        # 1. 简单查询用 HyDE 生成假设答案再检索，保证问法变化时结果一致
        if self.retriever is None:
            await self.initialize_retriever(query)
        simple_query = len(query.strip()) < 15 and not any(
            kw in query for kw in ["比较", "对比", "区别", "不同", "优缺点", "如何", "怎么", "方案"]
        )
        if simple_query:
            hypo_doc = await self.generate_hypothetical_document(query)
            documents = await self.retriever.ainvoke(hypo_doc)
            logger.info(f"[Fast] 简单查询-HyDE 检索到 {len(documents)} 个文档 ({time.time()-t0:.1f}s)")
        else:
            documents = await self.retriever.ainvoke(query)
            logger.info(f"[Fast] 检索到 {len(documents)} 个文档 ({time.time()-t0:.1f}s)")

        # 2. 提取内容；简单查询跳过重排序（检索排序已够准）
        document_contents = [doc.page_content for doc in documents]
        if simple_query:
            reordered = document_contents
            logger.info(f"[Fast] 简单查询跳过重排序 ({time.time()-t0:.1f}s)")
        else:
            reordered = await self.reorder_documents(query, document_contents)

        if not reordered:
            return {"documents": [], "summary": "抱歉，我没有找到相关的信息。"}

        # 3. 根据 token 预算动态截取文档（替代硬编码 top-7）
        # 计算可用于文档的 token 预算
        counter = get_token_counter()
        prompt_overhead = counter.count(self.prompt_text) + counter.count(query)
        doc_budget = 32768 - prompt_overhead - 1024  # 32K window - prompt - 预留回答
        doc_budget = max(512, int(doc_budget * 0.90))  # 安全系数 + 下限兜底
        top_docs = fit_documents(reordered, doc_budget, counter, max_chars_per_doc=1500)

        if not top_docs:
            return {"documents": [], "summary": "抱歉，我没有找到相关的信息。"}

        context = "\n\n---\n\n".join(
            f"[参考资料{i+1}]\n{doc}" for i, doc in enumerate(top_docs)
        )

        t1 = time.time()
        history_context = self._build_history_context(history)
        prompt_input = {"input": query, "context": context}
        if history_context:
            prompt_input["history"] = history_context
        summary = await asyncio.wait_for(
            self.chain.ainvoke(prompt_input),
            timeout=30.0,
        )
        logger.info(f"[Fast] LLM 回答完成 ({time.time()-t1:.1f}s), 总耗时 {time.time()-t0:.1f}s")
        return {"documents": reordered, "summary": summary}

    @traceable
    async def thorough_path(self, query: str, history: list = None) -> dict:
        """
        完整路径（优化版）：双路检索 → 合并去重 → 重排序 → 逐文档摘要 → 合并总结。
        - 路1: HyDE + 原始查询混合检索
        - 路2: 原始查询直接检索（捕捉 HyDE 遗漏的关键词匹配）
        LLM 调用数：最多 6 次（1 HyDE + 5 摘要总结）
        """
        try:
            # 路1: HyDE + 原始查询混合检索
            documents_hyde = await self.retrieve_document(query)
            doc_contents_hyde = [doc.page_content for doc in documents_hyde]

            # 路2: 原始查询直接检索（补充 BM25 关键词匹配）
            logger.info(f"[Thorough] 补充原始查询检索")
            docs_raw = await self.retriever.ainvoke(query)
            doc_contents_raw = [doc.page_content for doc in docs_raw]

            # 合并去重（按内容前 120 字符去重）
            seen = set()
            merged_contents = []
            for content in doc_contents_hyde + doc_contents_raw:
                key = content[:120].strip()
                if key not in seen:
                    seen.add(key)
                    merged_contents.append(content)

            logger.info(f"[Thorough] 双路检索合并: HyDE={len(doc_contents_hyde)} + Raw={len(doc_contents_raw)} -> {len(merged_contents)} 去重后")

            # 重排序
            reordered_documents = await self.reorder_documents(query, merged_contents)

            if not reordered_documents:
                return {"documents": [], "summary": "抱歉，我没有找到相关的信息。"}

            # 根据 token 预算动态截取文档（替代硬编码 top-5）
            # thorough_path 会对每篇文档单独摘要，需要兼顾并行调用数和最终合并上下文
            counter = get_token_counter()
            prompt_overhead = counter.count(self.prompt_text) + counter.count(query)
            doc_budget = 32768 - prompt_overhead - 1024
            doc_budget = max(512, int(doc_budget * 0.90))
            # thorough_path 最多并行 10 个摘要调用（兼顾延迟）
            selected_docs = fit_documents(reordered_documents, doc_budget, counter, max_chars_per_doc=1500)
            selected_docs = selected_docs[:10]

            async def summarize_document(i, doc):
                logger.info(f"[Thorough] 正在总结第{i}个文档")
                single_context = f"【参考资料{i}】:{doc}\n"
                t = time.time()
                hist_ctx = self._build_history_context(history)
                prompt_in = {"input": query, "context": single_context}
                if hist_ctx:
                    prompt_in["history"] = hist_ctx
                s = await asyncio.wait_for(
                    self.chain.ainvoke(prompt_in),
                    timeout=30.0,
                )
                logger.info(f"[Thorough] 第{i}个文档总结耗时: {time.time()-t:.1f}s")
                return s

            tasks = [summarize_document(i, doc)
                     for i, doc in enumerate(selected_docs, 1)]

            t0 = time.time()
            individual_summaries = await asyncio.gather(*tasks)
            logger.info(f"[Thorough] 所有摘要完成，耗时: {time.time()-t0:.1f}s")

            if len(individual_summaries) == 1:
                return {"documents": reordered_documents, "summary": individual_summaries[0]}

            combined_context = "以下是多个文档的摘要，请综合这些信息生成最终的回答：\n\n"
            for i, s in enumerate(individual_summaries, 1):
                combined_context += f"【文档{i}摘要】:{s}\n\n"

            hist_ctx = self._build_history_context(history)
            final_input = {"input": query, "context": combined_context}
            if hist_ctx:
                final_input["history"] = hist_ctx
            final_summary = await asyncio.wait_for(
                self.chain.ainvoke(final_input),
                timeout=30.0,
            )
            return {"documents": reordered_documents, "summary": final_summary}

        except asyncio.TimeoutError:
            logger.error("[Thorough] 生成摘要超时")
            return {"documents": [], "summary": "抱歉，生成摘要超时，请稍后再试。"}
        except Exception as e:
            logger.error(f"[Thorough] 失败: {e}", exc_info=True)
            return {"documents": [], "summary": "抱歉，处理您的请求时出现了错误。"}

    @traceable
    async def get_documents_and_summary(self, query: str, history: list = None) -> dict:
        """
        智能分流入口：根据查询复杂度自动选择 fast/thorough 路径。
        同时检查查询缓存，命中则直接返回。
        :param history: 可选，[(user_msg, ai_msg), ...] 格式的会话历史
        """
        # ---- 0. 查询缓存（有历史时不缓存，需要结合上下文的回答） ----
        if not history:
            cached = await cache_get(query)
            if cached is not None:
                logger.info("[RAG] 缓存命中，直接返回")
                return {"documents": [], "summary": cached}

        # ---- 1. 智能分流 ----
        route = self._classify_query(query)

        if route == "fast":
            result = await self.fast_path(query, history)
        else:
            result = await self.thorough_path(query, history)

        # ---- 2. 缓存结果（仅无历史的查询缓存） ----
        if not history and result.get("summary") and "抱歉" not in result["summary"]:
            await cache_set(query, result["summary"])

        return result

    @staticmethod
    def _build_history_context(history: list) -> str:
        """将历史对话转为上下文字符串（最近 5 轮，每轮截断 300 字符）"""
        if not history:
            return ""
        recent = history[-5:]
        lines = ["[对话历史]"]
        for i, (user_msg, ai_msg) in enumerate(recent, 1):
            user_short = user_msg[:300] if user_msg else ""
            ai_short = ai_msg[:300] if ai_msg else ""
            lines.append(f"第{i}轮 - 用户: {user_short}\n第{i}轮 - 助手: {ai_short}")
        return "\n".join(lines)

    @traceable
    async def rag_summary(self, query: str, history: list = None) -> str:
        """RAG 摘要（支持会话历史）"""
        result = await self.get_documents_and_summary(query, history)
        return result.get("summary", "抱歉，处理您的请求时出现了错误。")

if __name__ == '__main__':
    import asyncio
    
    async def main():
        service = RagService()
        await service.initialize_retriever()
        result = await service.rag_summary("小户型适合什么扫地机器人")
        print(result)
    
    asyncio.run(main())