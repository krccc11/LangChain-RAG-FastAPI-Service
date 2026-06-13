"""快速评测 - 只跑 A 组（纯向量检索），跳过 HyDE"""
import asyncio
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval.test_questions import TEST_QUESTIONS
from app.rag.vector_store import VectorStoreService
from eval.run_eval import judge_chunks, get_top_chunk


async def run_quick_eval():
    store = VectorStoreService()
    retriever = store.vectors_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 3}
    )

    pos_hits = 0
    pos_total = 0
    neg_rejects = 0
    neg_total = 0
    timings = []
    difficulty_results = {}

    for q in TEST_QUESTIONS:
        query = q["question"]
        qid = q["id"]
        is_negative = q["negative"]
        difficulty = q["difficulty"]

        print(f"\n{'='*60}")
        print(f"  Q{qid} [{q['domain']}] [{difficulty}] {'[负样本]' if is_negative else ''}")
        print(f"  {query}")
        print('='*60)

        t0 = time.perf_counter()

        # 纯向量检索
        docs = await retriever.ainvoke(query)
        chunk = get_top_chunk(docs)

        # 用 HyDE 生成假设文档作为 judge 的参考
        from app.rag.rag_service import RagService
        rag = RagService()
        hypo = await rag.generate_hypothetical_document(query)

        # LLM Judge
        judge_result = await judge_chunks(query, chunk, hypo, hypo, hypo)
        hit = judge_result.get("A", False)

        elapsed = time.perf_counter() - t0
        timings.append(elapsed)

        if is_negative:
            neg_total += 1
            if not hit:
                neg_rejects += 1
                print(f"  A: REJECT  [{elapsed:.1f}s] OK")
            else:
                print(f"  A: HIT(幻觉)  [{elapsed:.1f}s] FAIL")
        else:
            pos_total += 1
            if hit:
                pos_hits += 1
                print(f"  A: HIT  [{elapsed:.1f}s] OK")
            else:
                print(f"  A: MISS  [{elapsed:.1f}s] FAIL")

        difficulty_results[qid] = (difficulty, hit, is_negative)

    # 汇总
    hit_rate = pos_hits / pos_total if pos_total else 0
    reject_rate = neg_rejects / neg_total if neg_total else 0
    avg_time = sum(timings) / len(timings) if timings else 0

    print(f"\n{'='*60}")
    print(f"  快速评测结果 (A组: 纯向量检索)")
    print(f"  {'='*50}")
    print(f"  Hit@1 (正样本, n={pos_total}):     {hit_rate:.1%}  ({pos_hits}/{pos_total})")
    print(f"  Rejection (负样本, n={neg_total}):  {reject_rate:.1%}  ({neg_rejects}/{neg_total})")
    print(f"  平均耗时:                        {avg_time:.2f}s")
    print(f"\n  按难度分层:")
    for level in ["L1", "L2", "L3"]:
        level_hits = sum(1 for qid, (d, h, neg) in difficulty_results.items() if d == level and h and not neg)
        level_total = sum(1 for qid, (d, h, neg) in difficulty_results.items() if d == level and not neg)
        if level_total:
            print(f"    {level}: {level_hits}/{level_total} = {level_hits/level_total:.1%}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(run_quick_eval())
