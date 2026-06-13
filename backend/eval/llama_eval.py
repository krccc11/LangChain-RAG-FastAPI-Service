"""
RAG 生成质量评估 v2 —— LLM-as-Judge 全维度评分

升级点：
  1. Faithfulness：从 2-gram 规则匹配 → LLM 逐断言验证
  2. Relevancy：从关键词命中率 → LLM 反推问题对比
  3. 新增 Context Precision：检索文档中有多少是真正相关的
  4. 新增 Context Recall：标准答案信息在检索文档中的覆盖度
  5. 新增 Answer Correctness：回答与标准答案的语义相似度
  6. 输出综评报告 + 雷达图数据

用法：
    python -m eval.llama_eval
"""

import asyncio
import json
import time
import re

from eval.test_questions import TEST_QUESTIONS
from app.rag.rag_service import RagService
from app.utils.factory import get_chat_model
from app.core.logger_handler import logger

# ============================================================
# LLM Judge Prompts
# ============================================================

FAITHFULNESS_PROMPT = """你是一个 RAG 评估专家。判断模型回答中的事实陈述是否都能从检索文档中找到依据。

**用户问题**：{question}

**检索到的文档**：{contexts}

**模型回答**：{answer}

请统计回答中有多少事实陈述能从文档中找到依据，仅输出 JSON：

```json
{{
  "faithfulness_score": 0.0,
  "hallucination_count": 0,
  "total_statements": 0,
  "brief": "一句话总结忠实度"
}}
```

faithfulness_score = 有依据的陈述数 / 总陈述数。宁可少算陈述数，保持 JSON 简短完整。"""


RELEVANCY_PROMPT = """你是一个 RAG 评估专家。你的任务是判断模型回答是否紧扣用户问题，有没有跑题或答非所问。

**用户问题**：
{question}

**模型回答**：
{answer}

请评估：
1. 回答是否直接回应了问题的核心意图
2. 有没有包含与问题无关的冗余信息
3. 回答的关键信息是否都能从问题自然引申出来

请严格按以下 JSON 格式输出：
```json
{{
  "relevancy_score": 0.0,
  "is_on_topic": true,
  "off_topic_parts": ["跑题片段"],
  "brief": "一句话总结相关性"
}}
```

relevancy_score: 1.0=完全切题，0.5=部分相关，0.0=完全跑题"""


CONTEXT_PRECISION_PROMPT = """你是一个 RAG 评估专家。你的任务是判断检索返回的文档中有多少是真正对回答问题有用的。

**用户问题**：
{question}

**检索到的文档**（按排名顺序）：
{contexts}

请逐条判断每个检索文档是否与问题相关，是否提供了回答该问题所需的信息。

请严格按以下 JSON 格式输出：
```json
{{
  "documents": [
    {{"rank": 1, "relevant": true, "reason": "判断理由"}},
    {{"rank": 2, "relevant": false, "reason": "判断理由"}}
  ],
  "context_precision_score": 0.0,
  "relevant_count": 0,
  "total_count": 0,
  "brief": "一句话评价检索精度"
}}
```

context_precision_score = 相关文档数 / 总文档数
注意：相关文档出现在越靠前的位置，实际精度越高。如果相关文档都排在后面，应该扣分。"""


CONTEXT_RECALL_PROMPT = """你是一个 RAG 评估专家。你的任务是判断回答用户问题所需的全部信息，在检索文档中被覆盖了多少。

**用户问题**：
{question}

**检索到的所有文档**：
{contexts}

请执行以下步骤：
1. 先分析要回答这个问题，需要哪些关键信息点
2. 逐条检查每个信息点是否能在检索文档中找到
3. 统计被覆盖的信息点比例

请严格按以下 JSON 格式输出：
```json
{{
  "required_info_points": ["信息点1", "信息点2", "信息点3"],
  "covered_points": ["被覆盖的信息点"],
  "missed_points": ["不被覆盖的信息点"],
  "context_recall_score": 0.0,
  "brief": "一句话评价召回情况"
}}
```

context_recall_score = 被覆盖的信息点数 / 总需求信息点数"""


ANSWER_CORRECTNESS_PROMPT = """你是一个 RAG 评估专家。你的任务是判断模型回答与标准答案的语义一致性。

**用户问题**：
{question}

**标准答案**：
{golden_answer}

**模型回答**：
{generated_answer}

请评估：
1. 模型回答是否覆盖了标准答案的核心信息点
2. 模型回答有没有明显的错误或遗漏
3. 如果标准答案的某个关键点模型没提到，要标记为遗漏

请严格按以下 JSON 格式输出：
```json
{{
  "correctness_score": 0.0,
  "covered_points": ["覆盖的信息点"],
  "missed_points": ["遗漏的信息点"],
  "wrong_points": ["错误的信息点"],
  "brief": "一句话总结正确性"
}}
```

correctness_score: 1.0=完全正确，0.7=大部分正确，0.5=只对了一半，0.0=完全错误"""


# ============================================================
# LLM Judge 调用
# ============================================================

def _try_extract_json(text: str) -> dict:
    """多策略尝试从 LLM 输出中提取 JSON"""
    # 策略1: ```json ... ``` 代码块
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 策略2: 裸 JSON 对象（贪婪匹配到最后一个 }）
    brace_start = text.find('{')
    if brace_start >= 0:
        # 从末尾往前找最后一个 }，处理截断情况
        brace_end = text.rfind('}')
        if brace_end > brace_start:
            try:
                return json.loads(text[brace_start:brace_end + 1])
            except json.JSONDecodeError:
                pass
        # 策略3: 截断修复——补上缺失的 }] 再试
        truncated = text[brace_start:]
        # 补全未闭合的字符串、数组和对象
        repaired = _repair_truncated_json(truncated)
        if repaired:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    # 策略4: 用正则提取关键分数（兜底）
    scores = {}
    for key in ["faithfulness_score", "relevancy_score", "context_precision_score",
                "context_recall_score", "correctness_score"]:
        m = re.search(rf'"{key}"\s*:\s*([0-9.]+)', text)
        if m:
            scores[key] = float(m.group(1))
    if scores:
        logger.info(f"[LLM Judge] 从截断输出中提取到分数: {scores}")
        return scores

    return {"error": "all_strategies_failed"}


def _repair_truncated_json(s: str) -> str | None:
    """尝试修复被截断的 JSON"""
    # 移除末尾不完整的片段（最后一个完整元素之后的内容）
    # 找到最后一个完整的 key:value 或数组元素
    s = s.rstrip()

    # 如果最后是 , 号，去掉
    if s.endswith(','):
        s = s[:-1]

    # 计算未闭合的括号
    open_braces = s.count('{') - s.count('}')
    open_brackets = s.count('[') - s.count(']')

    # 检查是否有未闭合的字符串（奇数个引号）
    in_string = False
    i = 0
    while i < len(s):
        if s[i] == '\\':
            i += 2
            continue
        if s[i] == '"':
            in_string = not in_string
        i += 1

    # 如果最后在字符串中间，截断到最后一个完整的引号
    if in_string:
        last_quote = s.rfind('"')
        if last_quote > 0:
            s = s[:last_quote]
            # 如果截断后末尾是 : 则删掉
            if s.rstrip().endswith(':'):
                s = s.rstrip()[:-1]

    # 重新计算括号
    open_braces = s.count('{') - s.count('}')
    open_brackets = s.count('[') - s.count(']')

    if open_braces <= 0 and open_brackets <= 0:
        return s if s.endswith('}') or s.endswith(']') or s.endswith('"') else None

    # 补全括号
    s += ']' * open_brackets
    s += '}' * open_braces

    return s


async def _llm_judge(prompt: str, timeout: float = 60.0) -> dict:
    """调用 LLM 裁判，返回解析后的 JSON 字典。
    增加超时到 60s，并支持截断 JSON 修复。"""
    try:
        response = await asyncio.wait_for(
            get_chat_model().ainvoke(prompt),
            timeout=timeout,
        )
        text = response.content.strip() if hasattr(response, "content") else str(response).strip()

        # 多策略提取 JSON
        result = _try_extract_json(text)
        if "error" not in result:
            return result

        logger.warning(f"[LLM Judge] 所有 JSON 提取策略失败，raw: {text[:300]}")
        return result

    except asyncio.TimeoutError:
        logger.warning("[LLM Judge] 超时")
        return {"error": "timeout"}
    except Exception as e:
        logger.warning(f"[LLM Judge] 调用失败: {e}")
        return {"error": str(e)}


# ============================================================
# 各维度评估函数
# ============================================================

async def _evaluate_faithfulness(query: str, answer: str, contexts: list) -> dict:
    """LLM 逐断言验证忠实度（缩短 context 避免输出截断）"""
    if not answer or not contexts:
        return {"faithfulness_score": 0.0, "error": "回答或文档为空"}

    # 每篇文档限制 200 字，最多 3 篇，减少 prompt 长度
    context_text = "\n\n---\n\n".join(
        f"[文档{i+1}] {c[:200]}" for i, c in enumerate(contexts[:3])
    )
    prompt = FAITHFULNESS_PROMPT.format(
        question=query, contexts=context_text, answer=answer[:600]
    )
    result = await _llm_judge(prompt)
    if "error" in result:
        return {"faithfulness_score": 0.0, "error": result["error"]}
    return result


async def _evaluate_relevancy(query: str, answer: str, contexts: list) -> dict:
    """LLM 判断回答相关性"""
    if not answer:
        return {"relevancy_score": 0.0, "error": "回答为空"}

    prompt = RELEVANCY_PROMPT.format(question=query, answer=answer[:800])
    result = await _llm_judge(prompt)
    if "error" in result:
        return {"relevancy_score": 0.0, "error": result["error"]}
    return result


async def _evaluate_context_precision(query: str, contexts: list) -> dict:
    """LLM 判断检索文档精度"""
    if not contexts:
        return {"context_precision_score": 0.0, "error": "无检索文档"}

    context_text = "\n\n---\n\n".join(
        f"[文档{i+1}] {c[:300]}" for i, c in enumerate(contexts[:10])
    )
    prompt = CONTEXT_PRECISION_PROMPT.format(question=query, contexts=context_text)
    result = await _llm_judge(prompt)
    if "error" in result:
        return {"context_precision_score": 0.0, "error": result["error"]}
    return result


async def _evaluate_context_recall(query: str, contexts: list) -> dict:
    """LLM 判断检索文档召回率——该搜到的信息搜全了没"""
    if not contexts:
        return {"context_recall_score": 0.0, "error": "无检索文档"}

    context_text = "\n\n---\n\n".join(
        f"[文档{i+1}] {c[:300]}" for i, c in enumerate(contexts[:10])
    )
    prompt = CONTEXT_RECALL_PROMPT.format(question=query, contexts=context_text)
    result = await _llm_judge(prompt)
    if "error" in result:
        return {"context_recall_score": 0.0, "error": result["error"]}
    return result


async def _evaluate_answer_correctness(query: str, golden_answer: str, generated_answer: str) -> dict:
    """LLM 判断答案正确性"""
    if not generated_answer:
        return {"correctness_score": 0.0, "error": "回答为空"}

    prompt = ANSWER_CORRECTNESS_PROMPT.format(
        question=query,
        golden_answer=golden_answer,
        generated_answer=generated_answer[:800],
    )
    result = await _llm_judge(prompt)
    if "error" in result:
        return {"correctness_score": 0.0, "error": result["error"]}
    return result


# ============================================================
# 主评估函数
# ============================================================

async def run_llama_evaluation(
    questions: list | None = None,
    skip_correctness: bool = True,
):
    """
    全维度 RAG 生成质量评估。

    :param questions: 测试题列表，为 None 则使用默认 L1-L3 正样本
    :param skip_correctness: 默认跳过 Correctness（测试题无标准答案），
                             有 golden_answer 的题才会计算
    :return: 综合评估字典
    """
    if questions is None:
        # 默认只评估正样本（L1-L3，L4 是负样本不评估生成质量）
        questions = [q for q in TEST_QUESTIONS if not q.get("negative", False)
                     and q.get("difficulty") in ("L1", "L2", "L3", "L5")]

    results = {
        "faithfulness_scores": [],
        "relevancy_scores": [],
        "context_precision_scores": [],
        "context_recall_scores": [],
        "correctness_scores": [],
        "latencies": [],
        "details": [],
    }

    rag = RagService()
    await rag.initialize_retriever()

    total = len(questions)
    for idx, q in enumerate(questions, 1):
        question = q["question"]
        qid = q.get("id", idx)
        difficulty = q.get("difficulty", "L?")
        domain = q.get("domain", "")
        golden = q.get("golden_answer", "")

        logger.info(f"[评估 {idx}/{total}] [{difficulty}] [{domain}] {question[:50]}...")

        try:
            start = time.time()

            # 1. 运行 RAG 管道
            doc_result = await rag.get_documents_and_summary(question)
            answer = doc_result.get("summary", "")
            docs = doc_result.get("documents", [])

            elapsed = time.time() - start
            results["latencies"].append(elapsed)

            # 2. 五维并发评估
            faith_task = _evaluate_faithfulness(question, answer, docs)
            relev_task = _evaluate_relevancy(question, answer, docs)
            precis_task = _evaluate_context_precision(question, docs)
            recall_task = _evaluate_context_recall(question, docs)

            faith_r, relev_r, precis_r, recall_r = await asyncio.gather(
                faith_task, relev_task, precis_task, recall_task
            )

            faith_score = faith_r.get("faithfulness_score", 0.0)
            relev_score = relev_r.get("relevancy_score", 0.0)
            precis_score = precis_r.get("context_precision_score", 0.0)
            recall_score = recall_r.get("context_recall_score", 0.0)

            results["faithfulness_scores"].append(faith_score)
            results["relevancy_scores"].append(relev_score)
            results["context_precision_scores"].append(precis_score)
            results["context_recall_scores"].append(recall_score)

            # 3. Answer Correctness（仅当有标准答案时）
            correctness_score = None
            if golden and not skip_correctness:
                corr_r = await _evaluate_answer_correctness(question, golden, answer)
                correctness_score = corr_r.get("correctness_score", None)
                if correctness_score is not None:
                    results["correctness_scores"].append(correctness_score)

            # 4. 记录详情
            detail = {
                "id": qid,
                "level": difficulty,
                "domain": domain,
                "question": question[:80],
                "faithfulness": faith_score,
                "relevancy": relev_score,
                "context_precision": precis_score,
                "context_recall": recall_score,
                "answer_correctness": correctness_score,
                "doc_count": len(docs),
                "answer_len": len(answer),
                "elapsed": round(elapsed, 2),
                "faith_brief": faith_r.get("brief", ""),
                "relev_brief": relev_r.get("brief", ""),
                "precis_brief": precis_r.get("brief", ""),
                "hallucination_count": faith_r.get("hallucination_count", 0),
                "total_statements": faith_r.get("total_statements", 0),
            }
            results["details"].append(detail)

            logger.info(
                f"[评估 {idx}/{total}] faith={faith_score:.2f} relev={relev_score:.2f} "
                f"precis={precis_score:.2f} time={elapsed:.1f}s"
            )

        except Exception as e:
            logger.error(f"[评估 {idx}/{total}] 失败: {e}")
            results["details"].append({
                "id": qid,
                "level": difficulty,
                "domain": domain,
                "question": question[:80],
                "error": str(e),
            })

    # ==================== 汇总 ====================
    faith_scores = results["faithfulness_scores"]
    relev_scores = results["relevancy_scores"]
    precis_scores = results["context_precision_scores"]
    recall_scores = results["context_recall_scores"]
    corr_scores = results["correctness_scores"]
    lats = results["latencies"]

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {
        "faithfulness": avg(faith_scores),
        "relevancy": avg(relev_scores),
        "context_precision": avg(precis_scores),
        "context_recall": avg(recall_scores),
        "answer_correctness": avg(corr_scores) if corr_scores else None,
        "avg_latency_s": round(avg(lats), 2),
        "total_questions": len(results["details"]),
        "hallucination_rate": round(
            sum(d.get("hallucination_count", 0) for d in results["details"]) /
            max(sum(d.get("total_statements", 0) for d in results["details"]), 1),
            4,
        ),
        "details": results["details"],
    }

    # 按难度分层
    summary["by_difficulty"] = {}
    for level in ["L1", "L2", "L3", "L5"]:
        level_details = [d for d in results["details"] if d.get("level") == level and "error" not in d]
        if level_details:
            summary["by_difficulty"][level] = {
                "count": len(level_details),
                "faithfulness": avg([d["faithfulness"] for d in level_details]),
                "relevancy": avg([d["relevancy"] for d in level_details]),
                "context_precision": avg([d["context_precision"] for d in level_details]),
                "context_recall": avg([d["context_recall"] for d in level_details]),
                "avg_latency": avg([d["elapsed"] for d in level_details]),
            }

    return summary


# ============================================================
# 输出格式化
# ============================================================

def print_eval_report(summary: dict):
    """打印美化的评估报告"""
    s = summary
    print("\n" + "=" * 72)
    print("  RAG 生成质量评估报告 v2（LLM-as-Judge 全维度）")
    print("=" * 72)

    # 总览
    print(f"\n  ┌──────────────────────┬──────────┐")
    print(f"  │ {'指标':<20s} │ {'分数':>8s} │")
    print(f"  ├──────────────────────┼──────────┤")
    print(f"  │ {'Faithfulness (忠实度)':<20s} │ {s['faithfulness']:>7.1%} │")
    print(f"  │ {'Relevancy (相关性)':<20s} │ {s['relevancy']:>7.1%} │")
    print(f"  │ {'Context Precision':<20s} │ {s['context_precision']:>7.1%} │")
    print(f"  │ {'Context Recall':<20s} │ {s['context_recall']:>7.1%} │")
    if s["answer_correctness"] is not None:
        print(f"  │ {'Answer Correctness':<20s} │ {s['answer_correctness']:>7.1%} │")
    print(f"  │ {'幻觉率':<20s} │ {s['hallucination_rate']:>7.1%} │")
    print(f"  │ {'平均延迟':<20s} │ {s['avg_latency_s']:>6.2f}s │")
    print(f"  │ {'评估题数':<20s} │ {s['total_questions']:>7d} │")
    print(f"  └──────────────────────┴──────────┘")

    # 按难度分层
    if s.get("by_difficulty"):
        print(f"\n  --- 按难度分层 ---")
        print(f"  {'难度':<6} {'题数':<6} {'Faith':>8} {'Relev':>7} {'Prec':>7} {'Recall':>7} {'延迟':>7}")
        print(f"  {'-'*50}")
        for level, stat in s["by_difficulty"].items():
            print(f"  {level:<6} {stat['count']:<6} "
                  f"{stat['faithfulness']:>7.1%} {stat['relevancy']:>6.1%} "
                  f"{stat['context_precision']:>6.1%} {stat['context_recall']:>6.1%} "
                  f"{stat['avg_latency']:>6.1f}s")

    # 逐题明细
    print(f"\n  --- 逐题明细 ---")
    print(f"  {'ID':<4} {'Lv':<4} {'域':<12} {'Faith':>6} {'Relev':>6} {'Prec':>5} {'Recall':>6} {'延时':>6}")
    print(f"  {'-'*80}")
    for d in s.get("details", []):
        if "error" in d:
            print(f"  {d['id']:<4} {d['level']:<4} {d['domain']:<12} {'ERROR':>6}  {d['error'][:30]}")
        else:
            print(f"  {d['id']:<4} {d['level']:<4} {d['domain']:<12} "
                  f"{d['faithfulness']:>5.1%} {d['relevancy']:>5.1%} {d['context_precision']:>4.1%} "
                  f"{d['context_recall']:>5.1%} {d['elapsed']:>5.1f}s")

    # 雷达图数据
    print(f"\n  --- 雷达图数据（可直接粘贴到绘图工具）---")
    print(f"  {json.dumps({k: v for k, v in s.items() if k != 'details'}, ensure_ascii=False, indent=2)}")

    print(f"\n{'=' * 72}\n")
    return s


# ============================================================
# CLI 入口
# ============================================================

if __name__ == '__main__':
    summary = asyncio.run(run_llama_evaluation())
    print_eval_report(summary)
