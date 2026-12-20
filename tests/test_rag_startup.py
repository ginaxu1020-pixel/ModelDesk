import asyncio
import ast
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from core import embedding_service as embeddings
from core.rag_startup import prepare_rag
from tooling import openrouter_knowledge as knowledge
from tooling.hybrid_retrieval import LocalDenseIndexes, _record


@pytest.fixture
def fake_rag(monkeypatch):
    monkeypatch.setattr(embeddings, '_registry', {})
    models=[]
    class Model:
        def __init__(self,*args,**kwargs):self.tokenizer=object();models.append(self)
        def encode(self,texts,**kwargs):return np.ones((len(texts),1024),dtype=np.float32)
    monkeypatch.setitem(sys.modules,'sentence_transformers',SimpleNamespace(SentenceTransformer=Model))
    rows=[dict(chunk_id=str(i),document_id='auth',content=f'API authentication {i}',title='Auth',
               category='openrouter',version='test',tags='',source='https://openrouter.ai/docs/api_reference/authentication',
               section_path=['Auth'],source_hash='test',chunk_index=0) for i in range(6)]
    class Index:
        def __init__(self,*args,**kwargs):
            assert kwargs['existing_only'] is True
            self.by_id={r['chunk_id']:r for r in rows};self.model=None
            self.bge=SimpleNamespace(count=lambda:len(rows),get=lambda **kwargs:{'ids':[r['chunk_id'] for r in rows],
                                                        'documents':[r['content'] for r in rows]})
        load_bge=LocalDenseIndexes.load_bge
        def search_bge(self,query,top_k):
            self.model.encode([query],normalize_embeddings=True,convert_to_numpy=True)
            return [_record(r,i,0.2) for i,r in enumerate(rows,1)],{'embedding_ms':1.,'dense_query_ms':2.,'dense_ms':3.}
    monkeypatch.setattr(knowledge,'load_chunks',lambda:rows)
    monkeypatch.setattr(knowledge,'LocalDenseIndexes',Index)
    retriever=knowledge.OpenRouterRetriever(SimpleNamespace(_client=object()),None,mode='fast')
    return retriever,models,rows


def test_optional_lazy_does_not_load_or_call_search(fake_rag):
    rag,models,_=fake_rag
    report=asyncio.run(prepare_rag(rag,False))
    assert report['state']=='lazy' and not models and rag._dirty


def test_preload_once_no_writes_no_user_cache_and_query_rank_unchanged(fake_rag):
    rag,models,_=fake_rag
    async def run():
        reports=await asyncio.gather(*(prepare_rag(rag,True) for _ in range(6)))
        assert all(r['state']=='ready' for r in reports)
        assert len(models)==rag._indexes.model.loads==1
        assert rag._indexes.model.encode_calls==1  # one existing probe, no 346-document encode
        assert not rag._cache and not rag._inflight
        snapshot=rag.runtime_status()
        assert snapshot['ready'] and snapshot['chunk_count']==6
        assert snapshot['embedding']['first_encode_ms'] is not None
        first=await rag.search('API authentication');second=await rag.search('API authentication')
        assert first.success and not first.cached and not first.initialization_in_request
        assert second.cached and second.retrieval_timings=={}
        assert [x['chunk_id'] for x in first.data]==[x['chunk_id'] for x in second.data]
        assert first.retrieval_timings['dense_query_ms']==2.
        assert not first.reranked and rag._indexes.model.encode_calls==2
    asyncio.run(run())


def test_missing_index_fails_readiness_without_loading_model(fake_rag,monkeypatch):
    rag,models,_=fake_rag
    original=knowledge.LocalDenseIndexes
    def broken(*args,**kwargs):
        idx=original(*args,**kwargs);idx.bge.get=lambda **kwargs:{'ids':[],'documents':[]};return idx
    monkeypatch.setattr(knowledge,'LocalDenseIndexes',broken)
    with pytest.raises(RuntimeError,match='版本不一致'):asyncio.run(prepare_rag(rag,True))
    assert rag._dirty and not models and not rag._cache


def test_model_failure_can_recover_without_cached_failure(fake_rag,monkeypatch):
    rag,models,_=fake_rag
    original=knowledge.LocalDenseIndexes.load_bge
    def fail(*args,**kwargs):raise RuntimeError('offline model missing')
    monkeypatch.setattr(knowledge.LocalDenseIndexes,'load_bge',fail)
    with pytest.raises(RuntimeError):asyncio.run(prepare_rag(rag,True))
    assert rag._dirty and not rag._cache
    monkeypatch.setattr(knowledge.LocalDenseIndexes,'load_bge',original)
    assert asyncio.run(prepare_rag(rag,True))['state']=='ready'
    assert len(models)==1


def test_warmup_does_not_block_loop_and_cancellation_retains_actual_job(fake_rag,monkeypatch):
    rag,_,_=fake_rag;entered=threading.Event();release=threading.Event()
    original=rag.sync_index
    def blocked():entered.set();release.wait(3);return original()
    monkeypatch.setattr(rag,'sync_index',blocked)
    async def run():
        task=asyncio.create_task(prepare_rag(rag,True))
        assert await asyncio.to_thread(entered.wait,1)
        await asyncio.sleep(0)  # event loop can schedule during synchronous loading
        task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
        assert rag._sync_pending==1
        release.set()
        for _ in range(500):
            if rag._sync_pending==0:break
            await asyncio.sleep(.002)
        assert rag._sync_pending==0 and rag.runtime_status()['ready']
    asyncio.run(run())


def test_no_preload_writes_for_legacy_and_health_wiring():
    with pytest.raises(ValueError):asyncio.run(prepare_rag(None,True,'demo'))
    root=Path(__file__).resolve().parents[1]
    source=(root/'api/main.py').read_text(encoding='utf-8');ast.parse(source)
    assert source.index("await prepare_rag(")<source.index('logger.info("ModelDesk 已就绪")')
    assert "not _startup_status.get('ready')" in source
    assert 'MODELDESK_RAG_PRELOAD' in (root/'docker-compose.yml').read_text(encoding='utf-8')


def test_http_acceptance_explicit_utf8():
    from scripts.accept_rag_startup import http
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps({'中文':'证据'},ensure_ascii=False).encode('utf-8-sig')
    opener=SimpleNamespace(open=lambda *args,**kwargs:Response())
    assert http(opener,'http://127.0.0.1:8010/health')['中文']=='证据'
