import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.rag.vector_store import VectorStoreService
from app.core.logger_handler import logger

async def rebuild():
    logger.info("开始重建向量数据库...")
    store = VectorStoreService()
    await store.get_document()
    logger.info("向量数据库重建完成")

    # 验证文档数量
    all_docs = await store._get_all_documents()
    logger.info(f"向量库中当前文档块数量: {len(all_docs)}")

    # 统计文件类型
    sources = {}
    for doc in all_docs:
        source = doc.metadata.get('source', 'unknown')
        sources[source] = sources.get(source, 0) + 1
    for s, count in sorted(sources.items()):
        logger.info(f"  {s}: {count} 个块")

if __name__ == "__main__":
    asyncio.run(rebuild())
