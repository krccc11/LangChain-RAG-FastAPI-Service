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
        "FastAPI CORS middleware configuration",
        "Vue3 ref vs reactive",
        "Pydantic field_validator decorator",
        "Redis distributed lock",
        "React useEffect cleanup function",
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        results = await retriever.ainvoke(query)
        print(f"Found {len(results)} documents")
        for i, doc in enumerate(results):
            source = doc.metadata.get('source', 'unknown')
            print(f"\n--- Doc {i+1} (source: {os.path.basename(source)}) ---")
            print(doc.page_content[:200] + "...")

if __name__ == "__main__":
    asyncio.run(test_retrieval())
