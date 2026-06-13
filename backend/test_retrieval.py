import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.rag.vector_store import VectorStoreService

async def test_retrieval():
    store = VectorStoreService()
    retriever = store.vectors_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 3}
    )
    
    queries = [
        "FastAPI CORS跨域配置",
        "Vue3 ref和reactive区别",
        "Pydantic field_validator",
        "Redis分布式锁",
        "React useEffect清理函数",
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print('='*60)
        results = await retriever.ainvoke(query)
        print(f"检索到 {len(results)} 个文档")
        for i, doc in enumerate(results):
            source = doc.metadata.get('source', 'unknown')
            print(f"\n--- 文档{i+1} (来源: {os.path.basename(source)}) ---")
            print(doc.page_content[:300] + "...")

if __name__ == "__main__":
    asyncio.run(test_retrieval())
