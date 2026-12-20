"""Isolated local Chroma + mock encoder/LLM tests for the production RAG entry."""
import asyncio
import hashlib
from types import SimpleNamespace

import numpy as np

from agents.tools import build_shared_rag_tools
from tooling.hybrid_retrieval import HybridRetriever, LocalDenseIndexes, rrf_fuse
from tooling.knowledge_base import KnowledgeBase
from tooling.tool_manager import ToolResult
from tooling.tool_manager import MCPToolManager, Tool


class Encoder:
    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            vector = np.zeros(1024, dtype=np.float32)
            for token in text.lower().split():
                vector[int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 1024] += 1
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.stack(rows)


class Manager:
    def __init__(self):
        self.rerank_calls = 0
        self.fail = False
        self.legacy_calls = 0

    async def _rerank_with_status(self, query, items, top_k):
        self.rerank_calls += 1
        return (items[:top_k], False) if self.fail else (list(reversed(items))[:top_k], True)

    async def search_with_rewrite(self, name, query, top_k):
        self.legacy_calls += 1
        return ToolResult(True, [{"document_id": "legacy"}], name)


def make_service(tmp_path, monkeypatch, mode="accurate"):
    def load(self, device="cpu", cache_folder=None):
        self.model = Encoder()
        return 0
    monkeypatch.setattr(LocalDenseIndexes, "load_bge", load)
    kb = KnowledgeBase(chroma_path=str(tmp_path / "chroma"),
                       collection_name="modeldesk_hybrid_test", force_local=True)
    manager = Manager()
    service = HybridRetriever(kb, manager, mode=mode, bge_collection="modeldesk_bge_test")
    return kb, manager, service


def test_modes_ranking_cache_and_agent_tool(tmp_path, monkeypatch):
    kb, manager, service = make_service(tmp_path, monkeypatch)
    docs = [{"document_id": f"d{i}", "title": f"Title {i}", "content": f"401 API token {i}",
             "category": "api", "version": "v1", "source": "test", "tags": ["API"]}
            for i in range(7)]

    async def exercise():
        assert await service.add_documents_async(docs) == 7
        fast = await service.search("401 API", mode="fast")
        assert fast.success and not fast.reranked and not fast.cached
        assert len(fast.data) == 5
        dense, _ = service._indexes.search_bge("401 API", 10)
        bm = service._bm25.search("401 API", 10)
        expected = rrf_fuse({"bge": dense, "bm25": bm}, top_k=5, k=60)
        assert [x["chunk_id"] for x in fast.data] == [x["chunk_id"] for x in expected]
        assert all(x["source_document_id"].startswith("d") and x["source"] == "test"
                   and x["version"] == "v1" for x in fast.data)
        assert (await service.search("401 API", mode="fast")).cached
        accurate = await service.search("401 API", mode="accurate")
        assert accurate.success and accurate.reranked and not accurate.cached
        assert manager.rerank_calls == 1
        assert (await service.search("401 API", mode="accurate")).cached
        legacy = await service.search("401 API", mode="legacy")
        assert legacy.data[0]["document_id"] == "legacy" and manager.legacy_calls == 1
        manager._modeldesk_retriever = service
        spec = build_shared_rag_tools(manager)["search_knowledge_base"]
        payload = await spec.handler(SimpleNamespace(message="401 API"), {"query": "401 API", "top_k": 5})
        assert payload["success"] and payload["retrieval_mode"] == "accurate"
        assert payload["results"][0]["source_document_id"]

    asyncio.run(exercise())
    assert kb.doc_count == service._indexes.bge.count() == 7


def test_index_update_delete_and_cache_invalidation(tmp_path, monkeypatch):
    kb, _, service = make_service(tmp_path, monkeypatch, mode="fast")

    async def exercise():
        doc = {"document_id": "a", "title": "A", "content": "401 alpha", "version": "v1"}
        await service.add_documents_async([doc])
        first = await service.search("401", mode="fast")
        assert first.data[0]["content"] == "401 alpha"
        assert (await service.search("401", mode="fast")).cached
        await service.add_documents_async([{**doc, "content": "429 beta", "version": "v2"}])
        updated = await service.search("429", mode="fast")
        assert not updated.cached and updated.data[0]["content"] == "429 beta"
        assert service._indexes.bge.count() == kb.doc_count == 1
        assert await service.delete_document_async("a") == 1
        empty = await service.search("429", mode="fast")
        assert empty.success and empty.data == []
        assert kb.doc_count == service._indexes.bge.count() == 0

    asyncio.run(exercise())


def test_rerank_and_branch_failures_are_visible(tmp_path, monkeypatch):
    _, manager, service = make_service(tmp_path, monkeypatch)
    docs = [{"document_id": str(i), "title": str(i), "content": f"429 API {i}"} for i in range(7)]

    async def exercise():
        await service.add_documents_async(docs)
        fast = await service.search("429 API", mode="fast")
        manager.fail = True
        accurate = await service.search("429 API", mode="accurate")
        assert accurate.success and accurate.degraded and not accurate.reranked
        assert accurate.degradation_reason == "rerank_failed_or_timed_out"
        assert [x["chunk_id"] for x in accurate.data] == [x["chunk_id"] for x in fast.data]
        assert not (await service.search("429 API", mode="accurate")).cached
        monkeypatch.setattr(service._indexes, "search_bge", lambda *args: (_ for _ in ()).throw(TimeoutError()))
        partial = await service.search("429 API other", mode="fast")
        assert partial.success and partial.degraded and "bge:TimeoutError" in partial.degradation_reason

    asyncio.run(exercise())


def test_legacy_rerank_failure_is_marked_degraded():
    manager = MCPToolManager(api_key="unused-local-test")

    async def handler(params, context):
        return [{"content": f"evidence {i}", "source_document_id": str(i)} for i in range(7)]

    async def rewrite(query, n=3):
        return [query]

    async def failed_rerank(query, items, top_k):
        return items[:top_k], False

    manager.register(Tool(name="knowledge_search", description="test", handler=handler,
                          schema={"type": "object", "properties": {"query": {"type": "string"},
                                  "top_k": {"type": "integer"}}, "required": ["query"]},
                          cache_ttl=300, supports_rerank=True))
    manager.rewrite_query = rewrite
    manager._rerank_with_status = failed_rerank

    async def exercise():
        try:
            first = await manager.search_with_rewrite("knowledge_search", "test", top_k=5)
            second = await manager.search_with_rewrite("knowledge_search", "test", top_k=5)
            assert first.success and first.degraded and not first.reranked
            assert first.degradation_reason == "rerank_failed_or_timed_out"
            assert first.candidate_count == 7
            assert not second.cached  # degraded result must not enter the pipeline cache
        finally:
            await manager._client.close()

    asyncio.run(exercise())


def test_accurate_timeout_falls_back_to_fast_and_two_branch_failure_is_explicit(tmp_path, monkeypatch):
    _, manager, service = make_service(tmp_path, monkeypatch)
    docs = [{"document_id": str(i), "title": str(i), "content": f"429 API {i}"} for i in range(7)]

    async def timed_out(query, items, top_k):
        raise TimeoutError("mock timeout")

    async def exercise():
        await service.add_documents_async(docs)
        fast = await service.search("429 API", mode="fast")
        manager._rerank_with_status = timed_out
        accurate = await service.search("429 API", mode="accurate")
        assert accurate.success and accurate.degraded and accurate.degradation_reason == "rerank:TimeoutError"
        assert [x["chunk_id"] for x in accurate.data] == [x["chunk_id"] for x in fast.data]
        monkeypatch.setattr(service._indexes, "search_bge", lambda *args: (_ for _ in ()).throw(RuntimeError()))
        monkeypatch.setattr(service._bm25, "search", lambda *args: (_ for _ in ()).throw(RuntimeError()))
        failed = await service.search("never-cached", mode="fast")
        assert not failed.success and "混合检索失败" in failed.error

    asyncio.run(exercise())
