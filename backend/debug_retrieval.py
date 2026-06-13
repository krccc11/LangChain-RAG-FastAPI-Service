import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.rag.vector_store import VectorStoreService

async def test():
    store = VectorStoreService()
    retriever = store.vectors_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 3}
    )
    
    queries = [
        ("Q1 CORS", "我的前端跑在 localhost:3000，后端跑在 localhost:8000，浏览器报跨域错误，怎么解决？"),
        ("Q2 Docker", "Docker容器和虚拟机的核心区别是什么？什么时候该用容器而不是虚拟机？"),
        ("Q3 Git", "我在feature分支写了一半的代码，老板突然让我修线上bug，怎么临时保存当前进度切到main分支？"),
        ("Q4 Pydantic", "Pydantic模型里，怎么让一个字段只接受特定的几个值，比如status只能是active或inactive？"),
        ("Q7 Vue3 ref", "Vue3的ref和reactive到底有什么区别？"),
        ("Q15 SQLAlchemy", "SQLAlchemy里select_related和prefetch_related的区别是什么？"),
    ]
    
    for label, query in queries:
        docs = await retriever.ainvoke(query)
        print(f"\n{label}: {query[:50]}...")
        for i, doc in enumerate(docs):
            src = os.path.basename(doc.metadata.get('source', 'unknown'))
            print(f"  Doc{i+1}: [{src}] {doc.page_content[:120]}...")

if __name__ == "__main__":
    asyncio.run(test())
