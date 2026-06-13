import threading
from abc import ABC, abstractmethod
from typing import Optional
import os
from dotenv import load_dotenv

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import OllamaEmbeddings

from app.utils.config import rag_config

# 加载环境变量
load_dotenv()


class BaseModelFactory(ABC):
    """基础模型工厂"""

    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """生成模型"""
        pass


class ChatModelFactory(BaseModelFactory):
    """聊天模型工厂"""
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """生成模型"""
        return ChatTongyi(
            model=rag_config['chat_model_name'],
            api_key=os.getenv("ALIYUN_ACCESS_KEY_SECRET"),
            streaming=True,
            top_p=0.7,
        )


class EmbedModelFactory(BaseModelFactory):
    """嵌入模型工厂"""
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """生成模型"""
        return OllamaEmbeddings(
            model=rag_config['text_embedding_model_name'],
            base_url="http://localhost:11434"
        )


class RerankerModelFactory(BaseModelFactory):
    """重排序模型工厂 - 已废弃，使用CrossEncoder模型"""
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        """生成模型"""
        # 注意：重排序服务已改为使用sentence_transformers的CrossEncoder模型
        # 这个工厂不再使用，保留仅为向后兼容
        return None


# ============================================================
# 懒加载 + double-check locking（线程安全）
# 模块 import 时不再实例化模型，首次调用 get_*() 时才连接。
# 这样 import factory 不会触发 ChatTongyi/OllamaEmbeddings 的网络请求，
# 测试/CLI 工具可以安全 import 而不必跑完整服务。
# ============================================================

_chat_model = None
_embed_model = None
_lock_chat = threading.Lock()
_lock_embed = threading.Lock()


def get_chat_model():
    """懒加载获取聊天模型实例（线程安全）"""
    global _chat_model
    if _chat_model is None:
        with _lock_chat:
            if _chat_model is None:  # double-check
                _chat_model = ChatModelFactory().generator()
    return _chat_model


def get_embed_model():
    """懒加载获取嵌入模型实例（线程安全）"""
    global _embed_model
    if _embed_model is None:
        with _lock_embed:
            if _embed_model is None:  # double-check
                _embed_model = EmbedModelFactory().generator()
    return _embed_model


def get_reranker_model():
    """获取重排序模型（已废弃，保留向后兼容）"""
    return None