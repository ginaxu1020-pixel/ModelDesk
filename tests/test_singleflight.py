import asyncio
import time
from tooling.hybrid_retrieval import HybridRetriever
from tooling.tool_manager import ToolResult


def test_concurrent_cold_search(monkeypatch):
    r=HybridRetriever(None,None,mode='fast',cache_ttl=0)
    r._dirty=False;r._version='test'
    calls=[]
    async def run():
        def retrieve(*args):
            calls.append(1);time.sleep(.02)
            return [],[],{},'test'
        monkeypatch.setattr(r,'_retrieve',retrieve)
        await asyncio.gather(*(r.search('same') for _ in range(10)))
    asyncio.run(run())
    assert len(calls)==1


def test_key_isolation_cache_and_cancellation(monkeypatch):
    r=HybridRetriever(None,None,mode='fast',cache_ttl=10)
    r._dirty=False;r._version='v1';calls=[]
    def retrieve(query):
        calls.append(query);time.sleep(.02);return [],[],{},'v1'
    monkeypatch.setattr(r,'_retrieve',retrieve)
    async def run():
        one=asyncio.create_task(r.search('same'));two=asyncio.create_task(r.search('same'))
        await asyncio.sleep(.005);one.cancel()
        await asyncio.gather(one,return_exceptions=True)
        assert (await two).success
        assert (await r.search('same')).cached
        await r.search('same',top_k=3)
        await r.search('same',permission_scope='private-test')
        await asyncio.gather(*(r.search(str(i)) for i in range(10)))
    asyncio.run(run());assert len(calls)==13


def test_failure_recovery_lru_and_expiry(monkeypatch):
    r=HybridRetriever(None,None,mode='fast',cache_ttl=10)
    r._dirty=False;r._version='v';r.cache_capacity=2
    calls=[];fail=[True]
    def retrieve(query):
        calls.append(query)
        if fail[0]:raise ConnectionError()
        return [],[],{},'v'
    monkeypatch.setattr(r,'_retrieve',retrieve)
    async def run():
        assert not (await r.search('a')).success
        assert not r._inflight and not r._cache
        fail[0]=False
        await r.search('a');await r.search('b');assert (await r.search('a')).cached
        await r.search('c');assert len(r._cache)==2
        assert not (await r.search('b')).cached
        for key,value in list(r._cache.items()):r._cache[key]=(0,value[1])
        assert not (await r.search('b')).cached
    asyncio.run(run())
