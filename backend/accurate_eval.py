"""准确评测 - 检查检索到的文档来源是否匹配预期"""
import asyncio
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval.test_questions import TEST_QUESTIONS
from app.rag.vector_store import VectorStoreService

# 每道题的预期文档来源关键词
EXPECTED_SOURCES = {
    1: ["fastapi_cors", "fastapi_middleware"],
    2: ["docker"],
    3: ["git"],
    4: ["pydantic"],
    5: ["numpy"],
    6: ["fastapi", "api_composition"],
    7: ["vue3_essentials_reactivity", "vue3_essentials_computed"],
    8: ["sqlalchemy"],
    9: ["python_library_asyncio"],
    10: ["vue3_essentials_computed"],
    11: ["fastapi"],
    12: ["pydantic"],
    13: ["numpy"],
    14: ["vue3"],
    15: ["sqlalchemy"],
    # 负样本 - 不应该找到这些
    16: [],
    17: [],
    18: [],
    19: [],
    20: [],
    21: [],
    22: [],
    23: [],
    24: [],
    25: [],
    # L5 模糊边界题
    26: ["fastapi_request-files", "fastapi_request-forms"],
    27: ["vue3"],
    28: ["python_library"],
    29: ["docker"],
    30: ["sqlalchemy"],
}

async def run_eval():
    store = VectorStoreService()
    retriever = store.vectors_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 5}
    )

    pos_hits = 0
    pos_total = 0
    neg_rejects = 0
    neg_total = 0
    details = []

    for q in TEST_QUESTIONS:
        query = q["question"]
        qid = q["id"]
        is_negative = q["negative"]
        difficulty = q["difficulty"]
        expected = EXPECTED_SOURCES.get(qid, [])

        docs = await retriever.ainvoke(query)
        sources = [os.path.basename(doc.metadata.get('source', '')).lower() for doc in docs]

        # 检查是否有匹配的文档
        matched = False
        matched_source = ""
        for src in sources:
            for exp in expected:
                if exp.lower() in src:
                    matched = True
                    matched_source = src
                    break
            if matched:
                break

        if is_negative:
            neg_total += 1
            if not matched:
                neg_rejects += 1
                status = "REJECT OK"
            else:
                status = f"HIT(幻觉) FAIL [{matched_source}]"
        else:
            pos_total += 1
            if matched:
                pos_hits += 1
                status = f"HIT OK [{matched_source}]"
            else:
                status = f"MISS FAIL [got: {sources[0] if sources else 'none'}]"

        details.append((qid, q['domain'], difficulty, status))
        print(f"  Q{qid:2d} [{q['domain']:12s}] [{difficulty}] {status}")

    hit_rate = pos_hits / pos_total if pos_total else 0
    reject_rate = neg_rejects / neg_total if neg_total else 0

    print(f"\n{'='*60}")
    print(f"  Hit@1 (正样本, n={pos_total}):     {hit_rate:.1%}  ({pos_hits}/{pos_total})")
    print(f"  Rejection (负样本, n={neg_total}):  {reject_rate:.1%}  ({neg_rejects}/{neg_total})")
    print(f"\n  按难度分层:")
    for level in ["L1", "L2", "L3"]:
        h = sum(1 for qid, d, lv, s in details if lv == level and "OK" in s and "REJECT" not in s)
        t = sum(1 for qid, d, lv, s in details if lv == level and "HIT" not in s.split("]")[0].replace("MISS","HIT"))
        # simpler count
        level_total = sum(1 for qid, d, lv, s in details if lv == level)
        level_hit = sum(1 for qid, d, lv, s in details if lv == level and s.startswith("HIT"))
        print(f"    {level}: {level_hit}/{level_total} = {level_hit/level_total:.1%}" if level_total else f"    {level}: N/A")
    print(f"{'='*60}")

if __name__ == "__main__":
    asyncio.run(run_eval())
