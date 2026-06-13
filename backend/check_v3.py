import asyncio
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.rag.vector_store import VectorStoreService

async def check():
    store = VectorStoreService()
    docs = await store._get_all_documents()
    print(f"Doc count: {len(docs)}")
    retriever = store.vectors_store.as_retriever(search_type='similarity', search_kwargs={'k':3})
    results = await retriever.ainvoke("FastAPI CORS")
    print(f"Retrieved: {len(results)} docs")
    for i, r in enumerate(results):
        src = r.metadata.get('source', 'unknown')
        print(f"  Doc{i+1}: {os.path.basename(src)} -> {r.page_content[:100]}...")

asyncio.run(check())
