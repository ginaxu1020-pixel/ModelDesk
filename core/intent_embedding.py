"""意图向量匹配，支持共享本地 BGE-M3、可选远程向量及本地 n-gram。"""
import asyncio
import hashlib
import json
import logging
import math
import os
import time

import httpx

logger = logging.getLogger(__name__)


class IntentEmbedding:
    MODEL = 'BAAI/bge-m3'
    URL = 'https://api.siliconflow.cn/v1/embeddings'

    def __init__(self):
        self.provider = os.getenv('INTENT_EMBEDDING_PROVIDER', 'auto').strip().lower()
        if self.provider not in {'auto', 'local', 'siliconflow', 'local-bge'}:
            raise ValueError('INTENT_EMBEDDING_PROVIDER 只支持 auto/local/siliconflow/local-bge')
        self.key = '' if self.provider=='local-bge' else os.getenv('SILICONFLOW_API_KEY', '').strip()
        self.enabled = self.provider not in {'local','local-bge'} and bool(self.key)
        self._local_bge = None
        self.retry_at = 0.0
        self.last_error = None
        self.last_source = None
        self.last_dimensions = None
        self.fallback_reason = (
            'configured_local' if self.provider == 'local'
            else 'configured_local_bge' if self.provider == 'local-bge'
            else 'missing_api_key' if not self.key else None
        )
        self.remote_templates = {}
        self.local_templates = {}
        self.lock = asyncio.Lock()
        if self.provider == 'siliconflow' and not self.key:
            logger.warning('在线意图向量未启用：缺少 SILICONFLOW_API_KEY，将使用本地 n-gram')

    @classmethod
    def local_bge(cls, config):
        """Explicit offline experiment/DI construction; never reads provider credentials."""
        obj=cls.__new__(cls)
        obj.provider='local-bge'; obj.enabled=False; obj.key=''; obj._local_bge=None
        obj._local_bge_config=config; obj.last_source=None; obj.last_dimensions=None
        obj.last_error=None; obj.fallback_reason='configured_local_bge'
        return obj

    def status(self):
        if self.provider=='local-bge':
            return {'configured_provider':'local-bge','model':self.MODEL,'last_source':self.last_source,
                    'last_dimensions':self.last_dimensions,'online_configured':False,'last_error':self.last_error,
                    'fallback_reason':self.fallback_reason,'shared_service':self._local_bge.status() if self._local_bge else None}
        return {'configured_provider': self.provider, 'online_configured': self.enabled,
                'model': self.MODEL if self.enabled else 'local-ngram-256',
                'cooldown': time.monotonic() < self.retry_at, 'last_error': self.last_error,
                'last_source': self.last_source, 'last_dimensions': self.last_dimensions,
                'fallback_reason': self.fallback_reason,
                'retry_after_s': round(max(0, self.retry_at - time.monotonic()), 1)}

    async def vectors(self, message, templates, local_embed):
        if self.provider=='local-bge':
            from core.embedding_service import get_service, local_config
            self._local_bge=get_service(getattr(self,'_local_bge_config',None) or local_config())
            try:
                result=await self._local_bge.vectors_async(message,templates)
                self.last_source=result[2]; self.last_dimensions=len(result[1]); self.last_error=None; self.fallback_reason=None
                return result
            except Exception as ex:
                self.last_error=type(ex).__name__; self.last_source='unavailable'; self.fallback_reason='local_bge_failed'
                raise  # Never silently mix hash vectors into the local BGE experiment.
        # 快照防止 learn 在远程请求期间改变模板顺序或数量。
        snapshot = {key: tuple(texts) for key, texts in templates.items()}
        fingerprint = hashlib.sha256(json.dumps([(str(k), v) for k, v in snapshot.items()], ensure_ascii=True).encode()).hexdigest()
        if self.enabled and time.monotonic() >= self.retry_at:
            try:
                async with asyncio.timeout(8):
                    async with httpx.AsyncClient(timeout=6, follow_redirects=False) as client:
                        async with self.lock:
                            if time.monotonic() < self.retry_at:
                                raise RuntimeError('cooldown')
                            if fingerprint not in self.remote_templates:
                                texts = [text for group in snapshot.values() for text in group]
                                vectors = []
                                for start in range(0, len(texts), 32):
                                    vectors.extend(await self._request(client, texts[start:start+32]))
                                if len({len(v) for v in vectors}) != 1:
                                    raise ValueError('template_dimension_mismatch')
                                groups, offset = {}, 0
                                for key, group in snapshot.items():
                                    groups[key] = vectors[offset:offset+len(group)]
                                    offset += len(group)
                                self.remote_templates = {fingerprint: groups}
                            groups = self.remote_templates[fingerprint]
                        query = (await self._request(client, [message]))[0]
                        if any(len(v) != len(query) for group in groups.values() for v in group):
                            self.remote_templates.clear()
                            raise ValueError('query_dimension_mismatch')
                        self.last_error = None
                        self.last_source = 'siliconflow/' + self.MODEL
                        self.last_dimensions = len(query)
                        self.fallback_reason = None
                        return groups, query, 'siliconflow/BAAI/bge-m3'
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                # 不记录异常全文，避免暴露请求内容或认证信息。
                self.last_error = (f'http_{ex.response.status_code}' if isinstance(ex, httpx.HTTPStatusError) else type(ex).__name__)
                self.retry_at = time.monotonic() + 60
                logger.warning('在线意图向量调用失败，回退本地 n-gram，冷却 60 秒：%s', self.last_error)
        if fingerprint not in self.local_templates:
            self.local_templates = {fingerprint: {key: [local_embed(t) for t in group] for key, group in snapshot.items()}}
        query = local_embed(message)
        self.last_source = 'local-ngram'
        self.last_dimensions = len(query)
        self.fallback_reason = (
            'configured_local' if self.provider == 'local'
            else 'missing_api_key' if not self.key else self.last_error or 'cooldown'
        )
        return self.local_templates[fingerprint], query, 'local-ngram'

    async def _request(self, client, texts):
        response = await client.post(self.URL, headers={'Authorization': 'Bearer ' + self.key},
                                     json={'model': self.MODEL, 'input': texts, 'encoding_format': 'float'})
        response.raise_for_status()
        rows = response.json().get('data')
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ValueError('invalid_embedding_count')
        result = [None] * len(texts)
        dimension = None
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('invalid_embedding_row')
            index, vector = row.get('index'), row.get('embedding')
            if type(index) is not int or not 0 <= index < len(texts) or result[index] is not None:
                raise ValueError('invalid_embedding_index')
            if not isinstance(vector, list) or not vector or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
                raise ValueError('invalid_embedding_vector')
            dimension = dimension or len(vector)
            norm = math.sqrt(sum(x*x for x in vector))
            if len(vector) != dimension or not math.isfinite(norm) or norm == 0:
                raise ValueError('invalid_embedding_dimension_or_norm')
            result[index] = [x/norm for x in vector]
        return result
