"""独立索引上的 MiniLM、BGE-M3、BM25 和 RRF。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_IMPORT_STARTED = time.perf_counter()
import jieba
from rank_bm25 import BM25Okapi
from core.deadline import RequestBudgetExceeded
MODULE_DEPENDENCY_IMPORT_MS = (time.perf_counter() - _IMPORT_STARTED) * 1000

class RetrievalBusy(RuntimeError):
    pass


TECH_OR_HAN = re.compile(r"/[A-Za-z0-9_./-]+|[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*|[\u4e00-\u9fff]+")
from core.embedding_service import DEFAULT_CACHE


def tokenize(text: str) -> list[str]:
    """文档与查询共享规则；技术词完整保留，中文交给 jieba。"""
    result = []
    for match in TECH_OR_HAN.finditer(text):
        term = match.group()
        if "\u4e00" <= term[0] <= "\u9fff":
            result.extend(part for part in jieba.lcut(term) if part.strip())
        else:
            result.append(term.lower())
    return result


def stable_chunks(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """调用原切片函数，ID 与 KnowledgeBase.add_documents 保持一致。"""
    from tooling.knowledge_base import KnowledgeBase

    kb = object.__new__(KnowledgeBase)
    chunks = []
    for doc in documents:
        identity = json.dumps(["explicit", doc["document_id"]], ensure_ascii=True)
        prefix = hashlib.sha256(identity.encode()).hexdigest()
        for index, content in enumerate(kb._chunk_text(doc["content"], chunk_size=500)):
            chunks.append({"chunk_id": f"{prefix}:{index}", "document_id": doc["document_id"],
                           "chunk_index": index, "content": content, "title": doc["title"],
                           "category": doc["category"], "version": doc["version"],
                           "tags": ",".join(doc["tags"]), "source": doc["source"]})
    return chunks


def _record(chunk: dict[str, Any], rank: int, score: float | None, elapsed_ms: float | None = None) -> dict[str, Any]:
    return {"chunk_id": chunk["chunk_id"], "document_id": chunk["document_id"],
            "title": chunk["title"], "category": chunk["category"], "rank": rank,
            "score": score, "latency_ms": elapsed_ms}


class BM25Retriever:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.tokens = [tokenize(item["content"]) for item in chunks]
        self.token_sets = [set(tokens) for tokens in self.tokens]
        self.index = BM25Okapi(self.tokens) if chunks else None

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        terms = tokenize(query)
        if not terms or self.index is None:
            return []
        query_terms = set(terms)
        scores = self.index.get_scores(terms)
        # BM25Okapi 可返回非正分；词项交集才是有效候选判断依据。
        candidates = [i for i, tokens in enumerate(self.token_sets) if tokens & query_terms]
        candidates.sort(key=lambda i: (-float(scores[i]), self.chunks[i]["chunk_id"]))
        return [_record(self.chunks[i], rank, float(scores[i]))
                for rank, i in enumerate(candidates[:top_k], 1)]


def rrf_fuse(branches: dict[str, list[dict[str, Any]]], top_k: int = 5,
             k: int = 60, weights: dict[str, float] | None = None) -> list[dict[str, Any]]:
    if k <= 0 or top_k <= 0:
        raise ValueError("RRF k 和 top_k 必须为正数")
    weights = weights or {name: 1.0 for name in branches}
    merged: dict[str, dict[str, Any]] = {}
    for name, rows in branches.items():
        seen = set()
        for rank, row in enumerate(rows, 1):
            chunk_id = row["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            slot = merged.setdefault(chunk_id, {"chunk_id": chunk_id,
                                                  "document_id": row["document_id"],
                                                  "title": row.get("title", ""),
                                                  "category": row.get("category", ""),
                                                  "rrf_score": 0.0, "branches": {}})
            slot["rrf_score"] += weights.get(name, 1.0) / (k + rank)
            slot["branches"][name] = {"rank": rank, "score": row.get("score")}
    ranked = sorted(merged.values(), key=lambda row: (-row["rrf_score"], row["chunk_id"]))[:top_k]
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    return ranked


class LocalDenseIndexes:
    def __init__(self, path: Path | None, chunks: list[dict[str, Any]], client: Any = None,
                 bge_collection: str = "hybrid_r2_bge_m3", create_minilm: bool = True,
                 existing_only: bool = False):
        import chromadb

        self.chunks = chunks
        self.by_id = {item["chunk_id"]: item for item in chunks}
        self.client = client or chromadb.PersistentClient(path=str(path),
                                               settings=chromadb.Settings(anonymized_telemetry=False))
        # R0 不指定 embedding_function 或 hnsw:space，保持 Chroma 0.5.23 默认 ONNX/L2。
        self.minilm = self.client.get_or_create_collection("hybrid_r0_minilm") if create_minilm else None
        self.bge = (self.client.get_collection(bge_collection) if existing_only else
                    self.client.get_or_create_collection(bge_collection, metadata={"hnsw:space": "cosine"}))
        if (self.bge.metadata or {}).get("hnsw:space") != "cosine":
            raise RuntimeError("BGE Collection 距离空间必须为 cosine")
        self.model = None

    def build_minilm(self) -> float:
        # Chroma 的默认 ONNX 模型不走 Hugging Face 缓存。离线实验不隐式下载。
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        cache = ONNXMiniLM_L6_V2.DOWNLOAD_PATH
        extracted = cache / ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME
        required = ("config.json", "model.onnx", "special_tokens_map.json",
                    "tokenizer_config.json", "tokenizer.json", "vocab.txt")
        archive = cache / ONNXMiniLM_L6_V2.ARCHIVE_FILENAME
        ready = all((extracted / name).is_file() for name in required)
        archive_valid = archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() == ONNXMiniLM_L6_V2._MODEL_SHA256
        if not ready and not archive_valid:
            raise RuntimeError(f"Chroma MiniLM ONNX 缓存缺失或不完整：{cache}；请由用户下载并校验 {ONNXMiniLM_L6_V2.MODEL_DOWNLOAD_URL}")
        started = time.perf_counter()
        self.minilm.upsert(ids=[x["chunk_id"] for x in self.chunks],
                           documents=[x["content"] for x in self.chunks],
                           metadatas=[{key: x[key] for key in ("document_id", "title", "category", "version", "tags", "source", "chunk_index")}
                                      for x in self.chunks])
        return (time.perf_counter() - started) * 1000

    def load_bge(self, device: str = "cuda", cache_folder: str | None = None) -> float:
        from core.embedding_service import get_service, ModelConfig

        started = time.perf_counter()
        self.model = get_service(ModelConfig(device=device, cache_folder=cache_folder or os.getenv("MODELDESK_HF_CACHE") or DEFAULT_CACHE))
        probe = self.model.encode(["ModelDesk 检索测试"], normalize_embeddings=True,
                                  convert_to_numpy=True)
        if probe.shape != (1, 1024):
            raise RuntimeError(f"BGE-M3 向量维度异常：{probe.shape}")
        return (time.perf_counter() - started) * 1000

    def build_bge(self, batch_size: int = 8) -> tuple[float, float]:
        if self.model is None:
            raise RuntimeError("BGE-M3 尚未加载")
        started = time.perf_counter()
        vectors = self.model.encode([x["content"] for x in self.chunks],
                                    batch_size=batch_size, normalize_embeddings=True,
                                    convert_to_numpy=True)
        embed_ms = (time.perf_counter() - started) * 1000
        if vectors.shape[1] != 1024:
            raise RuntimeError("BGE-M3 文档向量不是 1024 维")
        self.bge.upsert(ids=[x["chunk_id"] for x in self.chunks],
                        documents=[x["content"] for x in self.chunks],
                        embeddings=vectors.tolist(),
                        metadatas=[{key: x[key] for key in ("document_id", "title", "category", "version", "tags", "source", "chunk_index")}
                                   for x in self.chunks])
        return (time.perf_counter() - started) * 1000, embed_ms

    def search_minilm(self, query: str, top_k: int) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
        started = time.perf_counter()
        results = self.minilm.query(query_texts=[query], n_results=min(top_k, self.minilm.count()),
                                    include=["distances", "metadatas"])
        rows = self._parse(results)
        return rows, {"dense_ms": (time.perf_counter() - started) * 1000,
                      "embedding_ms": None}  # query_texts 内含 ONNX 编码，无法独立计时而不改变 R0 路径

    def search_bge(self, query: str, top_k: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
        if self.model is None:
            raise RuntimeError("BGE-M3 尚未加载")
        started = time.perf_counter()
        vector = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        embed_ms = (time.perf_counter() - started) * 1000
        dense_started = time.perf_counter()
        results = self.bge.query(query_embeddings=[vector.tolist()], n_results=min(top_k, self.bge.count()),
                                 include=["distances", "metadatas"])
        return self._parse(results), {"dense_ms": (time.perf_counter() - started) * 1000,
                                      "embedding_ms": embed_ms,
                                      "dense_query_ms": (time.perf_counter()-dense_started)*1000}

    def _parse(self, results: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for rank, (chunk_id, distance) in enumerate(zip(results["ids"][0], results["distances"][0]), 1):
            item = _record(self.by_id[chunk_id], rank, float(distance))
            item["distance"] = item.pop("score")
            rows.append(item)
        return rows


class HybridRetriever:
    """ModelDesk R5/R6 service on the existing knowledge collection.

    The legacy collection remains authoritative. BGE and BM25 are derived indexes.
    All model and index work is lazy; one instance is shared by Agent tools.
    """

    async def _run_sync(self, operation, *args):
        """Bound outstanding thread jobs, retaining admission until real completion."""
        import asyncio
        from core import deadline
        deadline.require('rag.thread')
        if getattr(self,'_sync_pending',0)>=getattr(self,'max_inflight',32):
            raise RetrievalBusy('retrieval_capacity_exceeded')
        self._sync_pending=getattr(self,'_sync_pending',0)+1
        def work():
            deadline.require('rag.thread_start')
            return operation(*args)
        task=asyncio.create_task(asyncio.to_thread(work))
        def complete(t):
            self._sync_pending-=1
            if not t.cancelled():t.exception()
        task.add_done_callback(complete)
        return await asyncio.shield(task)

    MODES = {"fast", "accurate", "legacy"}

    def __init__(self, knowledge_base: Any, manager: Any, mode: str = "accurate",
                 bge_collection: str = "modeldesk_knowledge_bge_m3_v1",
                 device: str = "cpu", cache_folder: str | None = None, cache_ttl: float = 300.0):
        initialized = time.perf_counter()
        if mode not in self.MODES:
            raise ValueError(f"未知检索模式: {mode}")
        if device not in {"cpu", "cuda"}:
            raise ValueError(f"未知 BGE 推理设备: {device}")
        self.kb, self.manager, self.mode = knowledge_base, manager, mode
        self.device, self.cache_folder = device, cache_folder
        self.cache_ttl = cache_ttl
        self._lock = threading.RLock()
        self._indexes = None
        self._bm25 = None
        self._version = None
        self._dirty = True
        self._cache = {}
        self._inflight = {}
        self.cache_capacity = max(0, int(os.getenv("MODELDESK_RAG_CACHE_CAPACITY", "256")))
        self.max_inflight = max(1, int(os.getenv("MODELDESK_RAG_MAX_INFLIGHT", "32")))
        self.bge_collection = bge_collection
        self.initialization_timings = {}
        self._last_retrieval_timings = {}
        self.constructor_ms = (time.perf_counter()-initialized)*1000

    async def preload(self):
        """Read/validate existing indexes and run load_bge's one short encode probe.

        No search(), completed cache entry, tool call, rerank or document encoding.
        """
        await self._run_sync(self._ensure_synced)
        return self.runtime_status()

    def runtime_status(self):
        model = getattr(self._indexes, 'model', None)
        return {'ready': not self._dirty, 'mode': self.mode,
                'constructor_ms': self.constructor_ms,
                'module_dependency_import_ms': MODULE_DEPENDENCY_IMPORT_MS,
                'initialization_ms': dict(self.initialization_timings),
                'chunk_count': len(getattr(self._indexes, 'by_id', {})),
                'embedding': model.status() if hasattr(model, 'status') else None}

    def _source_chunks(self) -> list[dict[str, Any]]:
        data = self.kb._collection.get(include=["documents", "metadatas"])
        chunks = []
        for chunk_id, content, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            meta = meta or {}
            chunks.append({"chunk_id": chunk_id, "document_id": meta.get("source_document_id") or meta.get("document_id", ""),
                           "chunk_index": meta.get("chunk_index", 0), "content": content,
                           "title": meta.get("title", ""), "category": meta.get("category", ""),
                           "version": meta.get("version", ""), "tags": meta.get("tags", ""),
                           "source": meta.get("source", ""),
                           "content_hash": meta.get("content_hash") or hashlib.sha256(content.encode()).hexdigest()})
        return sorted(chunks, key=lambda row: row["chunk_id"])

    def sync_index(self) -> int:
        """Reconcile BGE and BM25 with the authoritative MiniLM collection."""
        with self._lock:
            self._dirty = True
            chunks = self._source_chunks()
            version = hashlib.sha256(json.dumps(
                [(x["chunk_id"], x["content_hash"]) for x in chunks]).encode()).hexdigest()
            if self._indexes is None:
                self._indexes = LocalDenseIndexes(None, chunks, client=self.kb._client,
                                                   bge_collection=self.bge_collection, create_minilm=False)
            if self._indexes.model is None:
                self._indexes.load_bge(self.device, self.cache_folder)
            existing = self._indexes.bge.get(include=["metadatas"])
            old = {chunk_id: (meta or {}).get("content_hash")
                   for chunk_id, meta in zip(existing["ids"], existing["metadatas"])}
            changed = [x for x in chunks if old.get(x["chunk_id"]) != x["content_hash"]]
            if changed:
                vectors = self._indexes.model.encode([x["content"] for x in changed], batch_size=8,
                                                      normalize_embeddings=True, convert_to_numpy=True)
                if vectors.shape[1] != 1024:
                    raise RuntimeError("BGE-M3 文档向量不是 1024 维")
                self._indexes.bge.upsert(
                    ids=[x["chunk_id"] for x in changed], documents=[x["content"] for x in changed],
                    embeddings=vectors.tolist(), metadatas=[{
                        key: x[key] for key in ("document_id", "title", "category", "version", "tags", "source", "chunk_index", "content_hash")
                    } for x in changed])
            stale = sorted(set(old) - {x["chunk_id"] for x in chunks})
            if stale:
                self._indexes.bge.delete(ids=stale)
            if set(self._indexes.bge.get(include=[])["ids"]) != {x["chunk_id"] for x in chunks}:
                raise RuntimeError("BGE 与源知识库的 Chunk ID 不一致")
            self._indexes.chunks = chunks
            self._indexes.by_id = {x["chunk_id"]: x for x in chunks}
            self._bm25 = BM25Retriever(chunks)
            self._version = version
            self._cache.clear()
            self._dirty = False
            return len(chunks)

    async def add_documents_async(self, documents: list[dict]) -> int:
        def write():
            with self._lock:
                self._dirty = True
                count = self.kb.add_documents(documents)
                self.sync_index()
                return count
        return await __import__("asyncio").to_thread(write)

    async def delete_document_async(self, document_id: str) -> int:
        if not document_id or not document_id.strip():
            raise ValueError("document_id 不能为空")
        def delete():
            with self._lock:
                self._dirty = True
                matches = self.kb._collection.get(where={"source_document_id": document_id}, include=[])["ids"]
                if matches:
                    self.kb._collection.delete(ids=matches)
                self.sync_index()
                return len(matches)
        return await __import__("asyncio").to_thread(delete)

    def _retrieve(self, query: str) -> tuple[list[dict], list[str], dict, str]:
        with self._lock:
            if self._dirty:
                self.sync_index()
            errors = []
            branches = {}
            timings = {}
            try:
                if self._indexes.bge.count():
                    branches["bge"], timings = self._indexes.search_bge(query, 10)
                else:
                    branches["bge"] = []
            except Exception as ex:
                errors.append("bge:" + type(ex).__name__)
            try:
                started = time.perf_counter()
                branches["bm25"] = self._bm25.search(query, 10)
                timings['bm25_ms'] = (time.perf_counter()-started)*1000
            except Exception as ex:
                errors.append("bm25:" + type(ex).__name__)
            if not branches:
                raise RuntimeError("混合检索两路均失败: " + ", ".join(errors))
            count = len({row["chunk_id"] for rows in branches.values() for row in rows})
            started = time.perf_counter()
            pool = rrf_fuse(branches, top_k=count, k=60, weights={name: 1 for name in branches}) if count else []
            timings['rrf_ms'] = (time.perf_counter()-started)*1000
            self._last_retrieval_timings = dict(timings)
            return pool, errors, dict(self._indexes.by_id), self._version

    def _ensure_synced(self) -> None:
        with self._lock:
            if self._dirty:
                self.sync_index()

    def _retrieve_with_timings(self, query):
        # Copy the timings while still owning the retrieval lock, before another query.
        with self._lock:
            rows = self._retrieve(query)
            return rows, dict(self._last_retrieval_timings)

    def _evidence(self, row: dict, by_id: dict) -> dict:
        source = by_id[row["chunk_id"]]
        return {"title": source["title"], "content": source["content"],
                "document_id": source["chunk_id"], "source_document_id": source["document_id"],
                "chunk_id": source["chunk_id"], "chunk": source["chunk_index"],
                "category": source["category"], "version": source["version"],
                "tags": source["tags"], "source": source["source"],
                "score": row["rrf_score"], "score_type": "rrf", "rrf_score": row["rrf_score"],
                "branches": row["branches"]}

    async def search(self, query: str, top_k: int = 5, mode: str | None = None,
                     manager: Any = None, permission_scope: str = "public"):
        import asyncio
        import copy
        from tooling.tool_manager import ToolResult
        mode = mode or self.mode
        if mode == "legacy":
            return await self._search_once(query, top_k, mode, manager)
        if not isinstance(query,str) or not query.strip() or type(top_k) is not int or not 1<=top_k<=20 or mode not in self.MODES:
            raise ValueError("query/top_k/mode无效")
        sync_started=time.perf_counter()
        was_dirty=self._dirty
        try:
            await self._run_sync(self._ensure_synced)
        except RetrievalBusy:
            return ToolResult(False, [], 'knowledge_search', error='retrieval_capacity_exceeded')
        except RequestBudgetExceeded:
            raise
        except Exception as ex:
            return ToolResult(False, [], 'knowledge_search',error=f'混合检索失败: {type(ex).__name__}')
        sync_ms=(time.perf_counter()-sync_started)*1000
        manager = manager or self.manager
        namespace = getattr(getattr(self.kb, '_collection', None), 'name', None)
        key=(query,top_k,mode,namespace,self.bge_collection,self._version,self.device,
             getattr(manager,'_model',None),permission_scope,10,10,60,1,1)
        now=time.monotonic()
        for expired in [k for k,v in self._cache.items() if v[0]<=now]:self._cache.pop(expired,None)
        cached=self._cache.pop(key,None)
        if cached:
            self._cache[key]=cached
            result=copy.deepcopy(cached[1]);result.cached=True
            result.cache_hit=True;result.singleflight_shared=False;result.singleflight_wait_ms=0
            result.retrieval_executions=0
            result.retrieval_timings = {}  # do not report old computation as cache-hit work
            result.sync_check_ms=(time.perf_counter()-sync_started)*1000
            result.initialization_in_request=was_dirty
            return result
        task=self._inflight.get(key)
        shared=task is not None
        if task is None:
            if len(self._inflight)>=self.max_inflight:
                return ToolResult(False, [], 'knowledge_search',error='retrieval_capacity_exceeded')
            async def execute():
                try:
                    result=await self._search_once(query,top_k,mode,manager)
                    if result.success and not result.degraded and self.cache_ttl>0 and self.cache_capacity>0 and key[5]==self._version:
                        self._cache[key]=(time.monotonic()+self.cache_ttl,copy.deepcopy(result))
                        while len(self._cache)>self.cache_capacity:self._cache.pop(next(iter(self._cache)))
                    return result
                finally:
                    self._inflight.pop(key,None)
            task=asyncio.create_task(execute())
            self._inflight[key]=task
            task.add_done_callback(lambda t:t.exception() if not t.cancelled() else None)
        started=time.monotonic()
        result=copy.deepcopy(await asyncio.shield(task))
        result.sync_check_ms=sync_ms
        result.initialization_in_request=was_dirty
        result.cache_hit=False;result.singleflight_shared=shared
        result.singleflight_wait_ms=round((time.monotonic()-started)*1000,1) if shared else 0
        result.retrieval_executions=0 if shared else 1
        return result

    async def _search_once(self, query: str, top_k: int = 5, mode: str | None = None,
                     manager: Any = None):
        import asyncio
        from tooling.tool_manager import ToolResult

        mode = mode or self.mode
        if mode not in self.MODES:
            raise ValueError(f"未知检索模式: {mode}")
        if type(top_k) is not int or not 1 <= top_k <= 20 or not isinstance(query, str) or not query.strip():
            raise ValueError("query 或 top_k 无效")
        manager = manager or self.manager
        if mode == "legacy":
            result = await manager.search_with_rewrite("knowledge_search", query, top_k=top_k)
            result.retrieval_mode = "legacy"
            return result
        try:
            await self._run_sync(self._ensure_synced)
        except RetrievalBusy:
            return ToolResult(False, [], 'knowledge_search',error='retrieval_capacity_exceeded')
        except RequestBudgetExceeded:
            raise
        except Exception as ex:
            return ToolResult(False, [], "knowledge_search", error=f"混合检索失败: {type(ex).__name__}")
        key = (mode, self._version, self.bge_collection, "BAAI/bge-m3", self.device,
               getattr(manager, "_model", None), 10, 10, 60, 1, 1, top_k, query)
        cached = None  # completed cache is managed by search(), including permission scope
        if cached and cached[0] > time.monotonic():
            import copy
            result = copy.deepcopy(cached[1])
            result.cached = True
            return result
        try:
            retrieved, retrieval_timings = await self._run_sync(self._retrieve_with_timings, query)
            pool, errors, by_id, retrieved_version = retrieved
        except RetrievalBusy:
            return ToolResult(False, [], 'knowledge_search',error='retrieval_capacity_exceeded')
        except RequestBudgetExceeded:
            raise
        except Exception as ex:
            return ToolResult(False, [], "knowledge_search", error=f"混合检索失败: {type(ex).__name__}")
        selected, reranked, degraded = pool[:top_k], False, bool(errors)
        reason = ", ".join(errors) if errors else None
        if mode == "accurate" and len(pool) > top_k:
            # Match the frozen R6 prompt payload exactly; enrich evidence only after reranking.
            payload = [{"title": row["title"], "content": by_id[row["chunk_id"]]["content"],
                        "document_id": row["document_id"], "chunk_id": row["chunk_id"],
                        "rrf_score": row["rrf_score"], "rank": row["rank"]} for row in pool]
            try:
                ranked, reranked = await manager._rerank_with_status(query, payload, top_k)
                if reranked:
                    pool_by_id = {row["chunk_id"]: row for row in pool}
                    selected = [pool_by_id[item["chunk_id"]] for item in ranked[:top_k]]
                else:
                    degraded, reason = True, "rerank_failed_or_timed_out"
            except Exception as ex:
                degraded, reason = True, "rerank:" + type(ex).__name__
        result = ToolResult(True, [self._evidence(row, by_id) for row in selected], "knowledge_search",
                            reranked=reranked)
        result.degraded = degraded
        result.degradation_reason = reason
        result.retrieval_mode = mode
        result.candidate_count = len(pool)
        result.retrieval_timings = retrieval_timings
        if False:  # no unscoped secondary cache
            self._cache[key] = (time.monotonic() + self.cache_ttl, result)
        return result
