import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pytest
from core import embedding_service as s


@pytest.fixture
def fake(monkeypatch):
    import sentence_transformers
    models=[]
    class Model:
        def __init__(self,*a,**kw): self.tokenizer=object(); models.append(self)
        def encode(self,texts,**kw): return np.ones((len(texts),1024),dtype=np.float32)
    monkeypatch.setattr(sentence_transformers,'SentenceTransformer',Model)
    monkeypatch.setattr(s,'_registry',{})
    return models


def test_same_configuration_shares_model_and_tokenizer(fake):
    a=s.get_service(); b=s.get_service()
    assert a is b
    with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(lambda _:a.encode(['q']),range(8)))
    assert len(fake)==a.loads==1 and a.tokenizer is b.tokenizer
    assert s.get_service(s.ModelConfig(device='cuda')) is not a
    assert s.get_service(s.ModelConfig(dtype='float32')) is not a


def test_prototype_reuse_invalidation_and_isolation(fake):
    a=s.get_service(); a.vectors('q',{'a':['t']}); a.vectors('new',{'a':['t']})
    assert a.prototype_builds==1 and a.prototype_hits==1
    a.vectors('q',{'a':['changed']}); assert a.prototype_builds==2
    a.vectors('q',{'a':['changed']})[0]['a'][0][0]=99
    assert a.vectors('q',{'a':['changed']})[0]['a'][0][0]==1
    assert s.get_service(s.ModelConfig(max_seq_length=100)).prototype_builds==0


def test_cancel_does_not_release_thread_capacity(fake):
    async def run():
        a=s.get_service(); a.encode(['init']); entered=threading.Event(); release=threading.Event()
        def encode(*args,**kw): entered.set(); release.wait(5); return np.ones((1,1024))
        a._model.encode=encode
        task=asyncio.create_task(a.encode_async(['q']))
        await asyncio.to_thread(entered.wait,3); task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        with pytest.raises(s.EmbeddingBusy): await a.encode_async(['other'])
        release.set()
        for _ in range(100):
            if not a._pending: break
            await asyncio.sleep(.001)
        assert not a._pending
        assert (await a.encode_async(['again'])).shape==(1,1024)
    asyncio.run(run())


def test_failure_recovers(fake,monkeypatch):
    a=s.get_service()
    import sentence_transformers
    original=sentence_transformers.SentenceTransformer
    monkeypatch.setattr(sentence_transformers,'SentenceTransformer',lambda *x,**y: (_ for _ in ()).throw(RuntimeError('load')))
    with pytest.raises(RuntimeError): a.encode(['q'])
    assert a._model is None
    monkeypatch.setattr(sentence_transformers,'SentenceTransformer',original)
    a.encode(['q']); a._model.encode=lambda *x,**y: (_ for _ in ()).throw(RuntimeError('encode'))
    with pytest.raises(RuntimeError): asyncio.run(a.encode_async(['q']))
    assert not a._pending


def test_local_provider_no_credentials_and_rag_shared(fake,monkeypatch):
    from core.intent_embedding import IntentEmbedding
    from tooling.hybrid_retrieval import LocalDenseIndexes
    monkeypatch.setenv('INTENT_EMBEDDING_PROVIDER','local-bge')
    monkeypatch.setenv('MODELDESK_BGE_DEVICE','cpu')
    p=IntentEmbedding(); idx=LocalDenseIndexes.__new__(LocalDenseIndexes)
    idx.load_bge('cpu')
    _,q,source=asyncio.run(p.vectors('q',{'a':['t']},lambda x:[]))
    assert p._local_bge is idx.model and len(fake)==1 and len(q)==1024
    assert source=='local-bge/BAAI/bge-m3' and not p.enabled


def test_actual_encode_concurrency_is_one(fake):
    a=s.get_service();a.encode(['initialize'])
    entered=threading.Event();release=threading.Event();lock=threading.Lock()
    counts={'active':0,'maximum':0}
    def encode(*args,**kwargs):
        with lock:
            counts['active']+=1;counts['maximum']=max(counts['maximum'],counts['active'])
        entered.set();release.wait(2)
        try:return np.ones((1,1024))
        finally:
            with lock:counts['active']-=1
    a._model.encode=encode
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(a.encode,['q']) for _ in range(4)]
        assert entered.wait(1)
        release.set()
        for future in futures:future.result()
    assert counts['maximum']==1 and counts['active']==0
