"""
LlamaIndex 数据摄入管道 —— 替换 LangChain 的 RecursiveCharacterTextSplitter

核心改进：
1. SimpleDirectoryReader：一行代码自动识别并加载所有文件类型（PDF/Word/PPT/MD/TXT）
   替代手写的 pdf_loader/txt_loader/markdown_loader/word_loader/ppt_loader 五个函数
2. SentenceWindowNodeParser：按句子边界切分（而非按字符数硬切），每个 chunk 带左右窗口
   检索时小 chunk 精确匹配 → 自动拼接窗口恢复完整语义

用法：
    from app.rag.llama_ingestion import run_llama_ingestion
    langchain_docs = await run_llama_ingestion()
    vector_store.add_documents(langchain_docs)  # 照常写入 ChromaDB
"""
import asyncio
import os

from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.schema import MetadataMode

from app.core.logger_handler import logger
from app.utils.config import chroma_config
from app.utils.path_tool import get_abstract_path


async def run_llama_ingestion() -> list:
    """
    使用 LlamaIndex 管道加载并切分文档，返回 LangChain Document 列表。

    流程：SimpleDirectoryReader → SentenceWindowNodeParser → LangChain Document

    :return: List[langchain_core.documents.Document]
    """
    data_path = get_abstract_path(chroma_config['data_path'])

    if not os.path.isdir(data_path):
        logger.error(f"【LlamaIndex 摄入】目录不存在: {data_path}")
        return []

    # ---- Step 1: SimpleDirectoryReader 自动加载所有文件类型 ----
    # 原生支持: PDF, DOCX, PPTX, MD, TXT, CSV, HTML, JPEG, PNG 等 20+ 种格式
    # 这是 LangChain 没有的——LangChain 需要手写每种文件类型的 loader
    logger.info(f"【LlamaIndex 摄入】开始加载文档目录: {data_path}")
    reader = SimpleDirectoryReader(
        input_dir=data_path,
        recursive=True,
        required_exts=chroma_config.get('allow_knowledge_file_types',
                                        ['.txt', '.pdf', '.md', '.pptx', '.docx', '.rst', '.asc']),
    )
    documents = await asyncio.to_thread(reader.load_data)
    logger.info(f"【LlamaIndex 摄入】加载完成，共 {len(documents)} 个文档")

    if not documents:
        return []

    # ---- Step 2: SentenceWindowNodeParser 按句子边界切分 ----
    # 跟 LangChain RecursiveCharacterTextSplitter 的区别：
    #   - 按句子边界切（。！？etc），不会拦腰截断一句话
    #   - 每个 Node 带 window_metadata 记录左右邻居
    #   - 检索时可自动拼接窗口，恢复被切分的完整段落
    node_parser = SentenceWindowNodeParser.from_defaults(
        chunk_size=512,          # 主 chunk 大小（tokens）
        chunk_overlap=128,       # 窗口间重叠
        window_size=3,           # 检索时附带左右各 3 个 chunk
        window_metadata_key="window",       # 窗口信息存储 key
        original_text_metadata_key="original_text",  # 原文存储 key
    )

    logger.info(f"【LlamaIndex 摄入】开始 SentenceWindow 切分...")
    nodes = node_parser.get_nodes_from_documents(documents)
    logger.info(f"【LlamaIndex 摄入】切分完成，共 {len(nodes)} 个 chunk")

    # ---- Step 3: Node → LangChain Document，无缝对接 ChromaDB ----
    langchain_docs = []
    for node in nodes:
        from langchain_core.documents import Document

        metadata = dict(node.metadata)
        # 保存窗口信息到 metadata，检索时可恢复完整上下文
        if hasattr(node, 'relationships') and node.relationships:
            metadata['llama_relationships'] = str(node.relationships)

        langchain_doc = Document(
            page_content=node.get_content(metadata_mode=MetadataMode.NONE),
            metadata=metadata,
        )
        langchain_docs.append(langchain_doc)

    logger.info(f"【LlamaIndex 摄入】转换完成，返回 {len(langchain_docs)} 个 LangChain Document")
    return langchain_docs
