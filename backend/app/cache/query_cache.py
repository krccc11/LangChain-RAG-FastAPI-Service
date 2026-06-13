"""
查询缓存模块 —— 两级缓存（精确 + 语义）

- 精确匹配：MD5(query)，零延迟，同字串秒命中
- 语义匹配：query embedding 余弦相似度 ≥ 0.95，"什么是X" 和 "X是什么" 命中同一缓存
- L1: 进程内 LRU 缓存（零延迟，重启丢失）
- L2: Redis 缓存（多进程共享，可选，仅精确匹配）

时效性查询（天气/时间）短 TTL，知识类查询长 TTL。
"""

import hashlib
import math
import time
import asyncio
import threading
from collections import OrderedDict
from typing import Optional, Tuple, List

from app.core.logger_handler import logger

# ============================================================
# L1 内存缓存（LRU，线程安全 + 语义匹配）
# ============================================================
_MAX_MEMORY_ENTRIES = 200

def _cosine(a: List[float], b: List[float]) -> float:
    """余弦相似度，纯 Python 实现，零依赖"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class _LRUCache:
    def __init__(self, max_size: int = _MAX_MEMORY_ENTRIES):
        self._data: OrderedDict[str, Tuple[str, float, Optional[List[float]]]] = OrderedDict()
        self._max = max_size
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        """精确 MD5 匹配"""
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            value, expires_at, _ = entry
            if time.monotonic() > expires_at:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def find_semantic(self, query_embedding: List[float], threshold: float = 0.95) -> Optional[str]:
        """语义匹配：扫描所有缓存项，返回余弦相似度最高的（≥ 阈值）"""
        if not query_embedding:
            return None
        best_key, best_score = None, 0.0
        now = time.monotonic()
        with self._lock:
            for key, (value, expires_at, embedding) in list(self._data.items()):
                if now > expires_at:
                    del self._data[key]
                    continue
                if embedding is None:
                    continue
                score = _cosine(query_embedding, embedding)
                if score > best_score:
                    best_score = score
                    best_key = key
            if best_key and best_score >= threshold:
                self._data.move_to_end(best_key)
                logger.info(f"[查询缓存] 语义命中 (cos={best_score:.4f}): {best_key[:12]}...")
                return self._data[best_key][0]
        return None

    def set(self, key: str, value: str, ttl: int, embedding: Optional[List[float]] = None):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (value, time.monotonic() + ttl, embedding)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def clear(self):
        with self._lock:
            self._data.clear()


_memory_cache = _LRUCache()


# ============================================================
# L2 Redis 缓存（可选，仅精确匹配）
# ============================================================
_redis_client = None
_redis_lock = threading.Lock()


def _get_redis():
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    with _redis_lock:
        if _redis_client is not None:
            return _redis_client
        try:
            import redis
            import os
            r = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                db=int(os.getenv("REDIS_DB", "0")),
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            r.ping()
            _redis_client = r
            logger.info("[查询缓存] Redis 连接成功")
        except Exception as e:
            logger.warning(f"[查询缓存] Redis 不可用，仅使用内存缓存: {e}")
            _redis_client = None
    return _redis_client


# ============================================================
# TTL 分类
# ============================================================
SHORT_TTL = 300       # 5 分钟：天气、时间等时效性查询
DEFAULT_TTL = 1800    # 30 分钟：知识类查询

_TIME_SENSITIVE_KEYS = {"天气", "时间", "几月", "几号", "星期", "今天", "明天",
                        "weather", "time", "today", "tomorrow", "now", "日期",
                        "温度", "气温", "实时", "当前", "最新"}


def _ttl_for_query(query: str) -> int:
    for kw in _TIME_SENSITIVE_KEYS:
        if kw in query:
            return SHORT_TTL
    return DEFAULT_TTL


# ============================================================
# Embedding 懒加载（避免 import 时触发网络请求）
# ============================================================
_embed_model = None
_embed_lock = threading.Lock()


def _get_embed_model():
    global _embed_model
    if _embed_model is not None:
        return _embed_model
    with _embed_lock:
        if _embed_model is not None:
            return _embed_model
        from app.utils.factory import get_embed_model
        _embed_model = get_embed_model()
        return _embed_model


async def _embed_query(query: str) -> Optional[List[float]]:
    """获取查询的 embedding 向量"""
    try:
        model = _get_embed_model()
        embedding = await model.aembed_query(query)
        return embedding
    except Exception as e:
        logger.warning(f"[查询缓存] Embedding 失败: {e}")
        return None


# ============================================================
# 公开 API
# ============================================================
_SEMANTIC_THRESHOLD = 0.95

def cache_key(query: str) -> str:
    """生成缓存键：query 的 MD5"""
    raw = query.strip().lower()
    return hashlib.md5(raw.encode()).hexdigest()


async def cache_get(query: str) -> Optional[str]:
    """读取缓存：精确匹配 → 语义匹配 → L2 Redis"""
    key = cache_key(query)

    # 1. L1 精确匹配
    result = _memory_cache.get(key)
    if result is not None:
        logger.info("[查询缓存] L1 精确命中")
        return result

    # 2. L1 语义匹配（"什么是X" ↔ "X是什么"）
    embedding = await _embed_query(query)
    if embedding is not None:
        result = _memory_cache.find_semantic(embedding, _SEMANTIC_THRESHOLD)
        if result is not None:
            return result

    # 3. L2 Redis（仅精确匹配）
    redis = _get_redis()
    if redis:
        try:
            result = await asyncio.to_thread(redis.get, key)
            if result:
                val = result.decode("utf-8") if isinstance(result, bytes) else result
                ttl = _ttl_for_query(query)
                _memory_cache.set(key, val, ttl, embedding)
                logger.info("[查询缓存] L2 命中")
                return val
        except Exception:
            pass
    return None


async def cache_set(query: str, value: str):
    """写入缓存（L1 带 embedding + L2 仅精确 key）"""
    key = cache_key(query)
    ttl = _ttl_for_query(query)

    # 获取 embedding（L1 语义匹配用）
    embedding = await _embed_query(query)

    # L1
    _memory_cache.set(key, value, ttl, embedding)

    # L2（只存精确 key，不存 embedding）
    redis = _get_redis()
    if redis:
        try:
            await asyncio.to_thread(redis.setex, key, ttl, value)
        except Exception as e:
            logger.debug(f"[查询缓存] Redis 写入失败: {e}")
    logger.info(f"[查询缓存] 已缓存 (TTL={ttl}s): {query[:30]}...")


async def cache_clear():
    """清空所有缓存"""
    _memory_cache.clear()
    redis = _get_redis()
    if redis:
        try:
            await asyncio.to_thread(redis.flushdb)
        except Exception:
            pass
