# RAG 评测模块

本目录包含 RAG 系统的离线评测脚本，用于度量检索质量和生成质量。

## 文件说明

| 文件 | 用途 |
|------|------|
| `run_eval.py` | **消融实验**：4 组检索策略对比，LLM-as-Judge 评估 Hit@1 |
| `test_questions.py` | 测试题集（20 道，L1~L5 难度分层） |
| `llama_eval.py` | **LlamaIndex 交叉验证**：Faithfulness + Relevancy 评分 |

## 运行消融实验

```bash
# 在 backend/ 目录下执行
cd backend
.venv/Scripts/python.exe -m eval.run_eval
```

### 前置条件

1. Ollama 运行中且已拉取 `qwen3-embedding:0.6b`
2. DashScope API Key 已配置在 `.env`
3. 重排序模型已下载或路径可访问
4. `backend/data/` 中有知识库文档

### 实验设计

**4 组检索配置**：

| 组别 | 检索策略 | 说明 |
|------|----------|------|
| A | 纯向量检索 | ChromaDB similarity search（k=1） |
| B | +HyDE | LLM 生成假设文档 → 向量检索（k=1） |
| C | +HyDE+Rerank | B 的检索结果（k=3）→ CrossEncoder 精排取首位 |
| D | +HyDE+Rerank+BM25 | 混合检索（BM25 + 向量）→ Rerank 精排取首位 |

**20 道测试题**：

| 类别 | 题号 | 题型 |
|------|------|------|
| L1 基础定义 | Q1-Q5 | 单文档直接可答（FastAPI/Vue3/Pydantic/Docker） |
| L2 实操应用 | Q6-Q10 | 需理解多个概念 |
| L3 跨文档对比 | Q11-Q14 | 需要跨文档/多概念串联 |
| L5 模糊边界 | Q15-Q16 | 无原文可抄，需推断 |
| L4 负样本 | Q17-Q20 | 知识库不包含的领域（Rust/ML/React/Go） |

### 评分方式

使用 **LLM-as-Judge**（qwen3-max）：

- 给 Judge 同时展示 4 组检索到的 top-1 文档
- 逐组判断"是否包含与问题相关的信息"
- 输出 YES/NO，计算 Hit@1 和 Rejection Rate

### 运行耗时

约 27 分钟（CPU 环境，含重排序）。主要耗时在 D 组（混合检索 + Rerank ~20 篇文档）。

## 运行 LlamaIndex 交叉验证

```bash
.venv/Scripts/python.exe -m eval.llama_eval
```

评估维度：

| 指标 | 含义 | 检测目标 |
|------|------|---------|
| **Faithfulness** | 回答是否忠实于检索文档 | 幻觉检测 |
| **Relevancy** | 检索结果与问题的匹配度 | 检索质量 |

与消融实验互补：消融实验回答"检索准不准"，LlamaIndex 评估回答"生成靠不靠谱"。

## 添加新测试题

编辑 `test_questions.py`，按格式添加：

```python
{
    "id": 21,              # 唯一递增 ID
    "domain": "FastAPI",   # 知识域
    "difficulty": "L2",    # L1/L2/L3/L5(正样本) 或 L4(负样本)
    "negative": False,     # True=负样本
    "question": "...",     # 场景化问题，不直接抄文档标题
    "golden_answer": "",   # 正样本必填（供 Answer Correctness 评分）
}
```

### 出题原则

1. 每道题都能在 `data/` 的文档中找到答案
2. 用场景化语言，不直接抄文档标题
3. 负样本选择知识库完全不包含的领域（及"相似技术干扰"项）
4. `golden_answer` 提供评分参照
