"""Local Chroma schema/distance smoke test, with deterministic embeddings."""
import asyncio
from contextlib import asynccontextmanager
import time

import chromadb

from memory.conversation_memory import MemoryManager


class FixedEmbedding:
    def __call__(self, input):
        return [[float("401" in text), float("429" in text), 1.0] for text in input]


def test_actual_chroma_event_metadata_upsert_query_and_delete():
    async def run():
        client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection("memory_v2_schema_test",
            metadata={"hnsw:space":"l2"}, embedding_function=FixedEmbedding())
        memory = MemoryManager.__new__(MemoryManager)
        memory._episodic = collection

        @asynccontextmanager
        async def lease(_):
            yield

        memory._user_lock = lease
        first = {"topic":"API 401","entities":["401"],"problem":"API返回401",
                 "solution":"建议检查认证","response_status":"answered","user_feedback":None,"source_turns":["1"]}
        await memory._store_episodic("schema-user","session",[first],{})
        await memory._store_episodic("schema-user","session",[first],{})
        assert collection.count() == 1
        await memory._store_episodic("other","session",[first],{})
        events = await memory._search_episodic("schema-user","session","401",strict=True)
        assert len(events) == 1 and events[0]["same_session"]
        distances = collection.query(query_texts=["429"], n_results=1,
                                     where={"user_id":"schema-user"})["distances"][0]
        assert abs(distances[0]-2.0) < 1e-6  # squared L2 for [1,0,1] vs [0,1,1]
        collection.delete(where={"expires_at":{"$lte":time.time()}})
        assert collection.count() == 2
        ident = events[0]["event_id"]
        raw = collection.get(ids=[ident])
        collection.update(ids=[ident], metadatas=[{**raw["metadatas"][0], "expires_at":time.time()-1}])
        assert await memory._search_episodic("schema-user","session","401",strict=True) == []
        collection.delete(where={"expires_at":{"$lte":time.time()}})
        assert collection.count() == 1
        client.delete_collection(collection.name)

    asyncio.run(run())
