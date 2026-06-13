import asyncio, sys, json, time
sys.path.insert(0, '.')
from eval.llama_eval import run_llama_evaluation
from eval.test_questions import TEST_QUESTIONS

async def main():
    # 选 8 道：L1×2 + L2×2 + L3×2 + L5×2
    selected = [1, 4, 6, 9, 11, 14, 15, 16]
    qs = [q for q in TEST_QUESTIONS if q["id"] in selected]

    print(f"评估 {len(qs)} 道题（L1-L5 各层）...")
    t0 = time.time()
    result = await run_llama_evaluation(questions=qs, skip_correctness=False)
    elapsed = time.time() - t0

    s = result
    print(f"\n{'='*60}")
    print(f"  评估结果（8 题，{elapsed:.0f}s）")
    print(f"{'='*60}")
    print(f"  Faithfulness:        {s['faithfulness']:.1%}")
    print(f"  Relevancy:           {s['relevancy']:.1%}")
    print(f"  Context Precision:   {s['context_precision']:.1%}")
    print(f"  Context Recall:      {s['context_recall']:.1%}")
    if s.get('answer_correctness') is not None:
        print(f"  Answer Correctness:  {s['answer_correctness']:.1%}")
    print(f"  幻觉率:              {s['hallucination_rate']:.1%}")
    print(f"  平均延迟:            {s['avg_latency_s']:.1f}s")

    print(f"\n  --- 按难度 ---")
    for lv, stat in s.get("by_difficulty", {}).items():
        corr = f" Corr={stat.get('answer_correctness', 0):.1%}" if stat.get('answer_correctness') is not None else ""
        print(f"  {lv}: Faith={stat['faithfulness']:.1%} Relev={stat['relevancy']:.1%} "
              f"Prec={stat['context_precision']:.1%} Recall={stat['context_recall']:.1%}{corr} "
              f"延迟={stat['avg_latency']:.1f}s")

    print(f"\n  --- 逐题 ---")
    for d in s["details"]:
        if "error" not in d:
            print(f"  Q{d['id']} [{d['level']}] {d['question'][:50]}...")
            print(f"    Faith={d['faithfulness']:.1%} Relev={d['relevancy']:.1%} "
                  f"Prec={d['context_precision']:.1%} Recall={d['context_recall']:.1%} "
                  f"延时={d['elapsed']:.0f}s")

    print(f"\n{'='*60}")

asyncio.run(main())
