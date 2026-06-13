"""RAG 消融实验评估脚本 v2。

4 组对比：
  A: 纯向量检索
  B: +HyDE（假设性文档生成）
  C: +HyDE + 重排序（CrossEncoder Rerank）
  D: +HyDE + 重排序 + 混合检索（BM25 + 向量）

指标：Hit@1（正样本）、Rejection Rate（负样本）、含难度分层
评分方式：LLM-as-Judge（qwen3-max），替代关键词匹配
"""

import asyncio
import sys
import os
import time
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.test_questions import TEST_QUESTIONS
from app.rag.vector_store import VectorStoreService
from app.rag.rag_service import RagService
from app.rag.reorder_service import reorder_service
from app.utils.factory import get_chat_model
from app.core.logger_handler import logger


JUDGE_PROMPT = """You are evaluating a RAG retrieval system. For the question below, 4 different retrieval configurations each returned the #1 top-ranked document chunk.

Question: {question}

=== Chunk A ===
{chunk_a}

=== Chunk B ===
{chunk_b}

=== Chunk C ===
{chunk_c}

=== Chunk D ===
{chunk_d}

For each chunk, determine if it contains information RELEVANT to answering the question (it doesn't need to fully answer it).
- YES: the chunk discusses the same topic/technology and provides related technical details, even if partial.
- NO: the chunk is about an entirely different topic or technology.

Reply with exactly 4 lines in this format (no extra text):
A: YES
B: NO
C: YES
D: NO"""


async def judge_chunks(question, chunk_a, chunk_b, chunk_c, chunk_d):
    """LLM-as-Judge: 一次调用评判4个chunk的相关性。返回 {A: bool, B: bool, C: bool, D: bool}"""
    prompt = JUDGE_PROMPT.format(
        question=question,
        chunk_a=chunk_a[:1200],
        chunk_b=chunk_b[:1200],
        chunk_c=chunk_c[:1200],
        chunk_d=chunk_d[:1200],
    )
    try:
        response = await asyncio.wait_for(
            get_chat_model().ainvoke(prompt),
            timeout=20.0,
        )
        text = response.content.strip() if hasattr(response, "content") else str(response).strip()

        result = {}
        for line in text.split("\n"):
            match = re.match(r"^\s*([A-D])\s*:\s*(YES|NO)\s*$", line.strip(), re.IGNORECASE)
            if match:
                result[match.group(1).upper()] = match.group(2).upper() == "YES"

        # 确保4个都有值
        for key in ["A", "B", "C", "D"]:
            if key not in result:
                result[key] = False

        return result
    except Exception as e:
        logger.warning(f"LLM Judge 调用失败: {e}")
        return {"A": False, "B": False, "C": False, "D": False}


def get_top_chunk(docs):
    """从检索结果取 top-1 chunk 文本。docs 可以是 Document 列表或字符串列表。"""
    if not docs:
        return "(no result)"
    doc = docs[0]
    return doc if isinstance(doc, str) else doc.page_content


async def run_ablation():
    vector_store = VectorStoreService()
    rag_service = RagService()
    rerank_available = True

    # 统计
    pos_results = {"A": [], "B": [], "C": [], "D": []}   # Hit@1 (0/1)
    neg_results = {"A": [], "B": [], "C": [], "D": []}   # Rejection (0/1)
    timings = {"A": [], "B": [], "C": [], "D": []}
    difficulty_results = {}  # {qid: {group: hit/rej}}

    for q in TEST_QUESTIONS:
        query = q["question"]
        qid = q["id"]
        is_negative = q["negative"]
        difficulty = q["difficulty"]
        print(f"\n{'='*60}")
        print(f"  Q{qid} [{q['domain']}] [{difficulty}] {'[负样本]' if is_negative else ''}")
        print(f"  {query}")
        print(f"{'='*60}")

        t_start = time.perf_counter()

        # ---- Group A: 纯向量检索 ----
        t0 = time.perf_counter()
        vector_retriever = vector_store.vectors_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 1}
        )
        docs_a = await vector_retriever.ainvoke(query)
        chunk_a = get_top_chunk(docs_a)
        t_a = time.perf_counter() - t0

        # ---- Group B: +HyDE ----
        t0 = time.perf_counter()
        hypo_doc = await rag_service.generate_hypothetical_document(query)
        docs_b = await vector_retriever.ainvoke(hypo_doc)
        chunk_b = get_top_chunk(docs_b)
        t_b = time.perf_counter() - t0

        # ---- Group C: +HyDE + 重排序 ----
        t0 = time.perf_counter()
        if rerank_available:
            try:
                reorder_result_c = await reorder_service.reorder_documents(
                    query, [d.page_content for d in docs_b]
                )
                if reorder_result_c["success"]:
                    docs_c = reorder_result_c["documents"]
                    chunk_c = docs_c[0]["document"] if docs_c else chunk_b
                else:
                    chunk_c = chunk_b
            except Exception as e:
                logger.warning(f"重排序失败: {e}")
                rerank_available = False
                chunk_c = chunk_b
        else:
            chunk_c = chunk_b
        t_c = time.perf_counter() - t0

        # ---- Group D: +HyDE + 混合检索 + 重排序 ----
        t0 = time.perf_counter()
        try:
            ensemble_retriever = await vector_store.get_retriever(query)
            docs_d_raw = await ensemble_retriever.ainvoke(hypo_doc)
        except Exception as e:
            logger.warning(f"BM25 失败，回退向量检索: {e}")
            docs_d_raw = docs_b
        if rerank_available:
            try:
                reorder_result_d = await reorder_service.reorder_documents(
                    query, [d.page_content for d in docs_d_raw]
                )
                if reorder_result_d["success"]:
                    docs_d = reorder_result_d["documents"]
                    chunk_d = docs_d[0]["document"] if docs_d else get_top_chunk(docs_d_raw)
                else:
                    chunk_d = get_top_chunk(docs_d_raw)
            except Exception:
                chunk_d = get_top_chunk(docs_d_raw)
        else:
            chunk_d = get_top_chunk(docs_d_raw)
        t_d = time.perf_counter() - t0

        # ---- LLM Judge 评分 ----
        judge_result = await judge_chunks(query, chunk_a, chunk_b, chunk_c, chunk_d)
        hit_a = judge_result["A"]
        hit_b = judge_result["B"]
        hit_c = judge_result["C"]
        hit_d = judge_result["D"]

        total_time = time.perf_counter() - t_start
        timings["A"].append(t_a)
        timings["B"].append(t_b)
        timings["C"].append(t_b + t_c)  # C 完整时间 = HyDE检索 + 重排序
        timings["D"].append(t_d)         # D 已包含 ensemble检索 + 重排序

        if is_negative:
            # 负样本：top-1 不相关 = 成功拒答
            neg_results["A"].append(0 if hit_a else 1)
            neg_results["B"].append(0 if hit_b else 1)
            neg_results["C"].append(0 if hit_c else 1)
            neg_results["D"].append(0 if hit_d else 1)
            pos_results["A"].append(None)
            pos_results["B"].append(None)
            pos_results["C"].append(None)
            pos_results["D"].append(None)
            print(f"  A: {'HIT(幻觉)' if hit_a else 'REJECT'}  [{t_a:.1f}s]")
            print(f"  B: {'HIT(幻觉)' if hit_b else 'REJECT'}  [{t_b:.1f}s]")
            print(f"  C: {'HIT(幻觉)' if hit_c else 'REJECT'}  [{t_b + t_c:.1f}s]")
            print(f"  D: {'HIT(幻觉)' if hit_d else 'REJECT'}  [{t_d:.1f}s]")
            difficulty_results[qid] = {
                "A": ("NEG_REJECT", 0 if hit_a else 1),
                "B": ("NEG_REJECT", 0 if hit_b else 1),
                "C": ("NEG_REJECT", 0 if hit_c else 1),
                "D": ("NEG_REJECT", 0 if hit_d else 1),
            }
        else:
            pos_results["A"].append(1 if hit_a else 0)
            pos_results["B"].append(1 if hit_b else 0)
            pos_results["C"].append(1 if hit_c else 0)
            pos_results["D"].append(1 if hit_d else 0)
            neg_results["A"].append(None)
            neg_results["B"].append(None)
            neg_results["C"].append(None)
            neg_results["D"].append(None)
            print(f"  A: {'HIT' if hit_a else 'MISS'}  [{t_a:.1f}s]")
            print(f"  B: {'HIT' if hit_b else 'MISS'}  [{t_b:.1f}s]")
            print(f"  C: {'HIT' if hit_c else 'MISS'}  [{t_b + t_c:.1f}s]")
            print(f"  D: {'HIT' if hit_d else 'MISS'}  [{t_d:.1f}s]")
            difficulty_results[qid] = {
                "A": (difficulty, 1 if hit_a else 0),
                "B": (difficulty, 1 if hit_b else 0),
                "C": (difficulty, 1 if hit_c else 0),
                "D": (difficulty, 1 if hit_d else 0),
            }

    # ======================= 汇总 =======================
    def safe_avg(lst):
        vals = [x for x in lst if x is not None]
        return sum(vals) / len(vals) if vals else 0.0

    def safe_count(lst):
        return len([x for x in lst if x is not None])

    p_total = safe_count(pos_results["A"])

    hit_a = safe_avg(pos_results["A"])
    hit_b = safe_avg(pos_results["B"])
    hit_c = safe_avg(pos_results["C"])
    hit_d = safe_avg(pos_results["D"])

    rej_a = safe_avg(neg_results["A"])
    rej_b = safe_avg(neg_results["B"])
    rej_c = safe_avg(neg_results["C"])
    rej_d = safe_avg(neg_results["D"])

    t_a_avg = safe_avg(timings["A"])
    t_b_avg = safe_avg(timings["B"])
    t_c_avg = safe_avg(timings["C"])
    t_d_avg = safe_avg(timings["D"])

    print(f"\n{'='*80}")
    print(f"  {'指标':<24} {'A(纯向量)':>10} {'B(+HyDE)':>10} {'C(+Rerank)':>10} {'D(完整)':>10}")
    print(f"  {'-'*64}")
    print(f"  {'Hit@1 (正样本)':<24} {hit_a:>9.1%} {hit_b:>9.1%} {hit_c:>9.1%} {hit_d:>9.1%}")
    print(f"  {'Rejection (负样本)':<24} {rej_a:>9.1%} {rej_b:>9.1%} {rej_c:>9.1%} {rej_d:>9.1%}")
    print(f"  {'平均耗时':<24} {t_a_avg:>9.2f}s {t_b_avg:>9.2f}s {t_c_avg:>9.2f}s {t_d_avg:>9.2f}s")

    # ---- 按难度分层 ----
    print(f"\n  --- 按难度分层 Hit@1 ---")
    for level in ["L1", "L2", "L3"]:
        level_results = {"A": [], "B": [], "C": [], "D": []}
        for qid, grp in difficulty_results.items():
            if grp["A"][0] == level:
                for g in ["A", "B", "C", "D"]:
                    level_results[g].append(grp[g][1])
        if level_results["A"]:
            print(f"  {level:<6} {len(level_results['A'])}题   {safe_avg(level_results['A']):>9.1%} {safe_avg(level_results['B']):>9.1%} {safe_avg(level_results['C']):>9.1%} {safe_avg(level_results['D']):>9.1%}")

    # ---- 逐题明细 ----
    print(f"\n  {'题号':<6} {'难度':<6} {'域':<12} {'A':>8} {'B':>8} {'C':>8} {'D':>8}")
    print(f"  {'-'*48}")
    for q in TEST_QUESTIONS:
        qid = q["id"]
        grp = difficulty_results[qid]
        is_neg = q["negative"]
        def label(neg, val):
            if neg:
                return "幻觉" if val == 0 else "REJECT"
            return "HIT" if val == 1 else "MISS"

        label_a = label(is_neg, grp["A"][1])
        label_b = label(is_neg, grp["B"][1])
        label_c = label(is_neg, grp["C"][1])
        label_d = label(is_neg, grp["D"][1])
        print(f"  {qid:<4} {q['difficulty']:<6} {q['domain']:<12} {label_a:>8} {label_b:>8} {label_c:>8} {label_d:>8}")

    print(f"{'='*80}")

    return {
        "hit_at_1": {"A": hit_a, "B": hit_b, "C": hit_c, "D": hit_d},
        "rejection": {"A": rej_a, "B": rej_b, "C": rej_c, "D": rej_d},
        "timings": {"A": t_a_avg, "B": t_b_avg, "C": t_c_avg, "D": t_d_avg},
    }


if __name__ == "__main__":
    asyncio.run(run_ablation())
