"""Process-local, offline model ownership. No query-result cache or remote provider."""
import asyncio
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path


BGE_REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
DEFAULT_CACHE = str(Path(os.getenv('HF_HOME', str(Path.home() / '.cache' / 'huggingface'))) / 'hub')


@dataclass(frozen=True)
class ModelConfig:
    model: str = 'BAAI/bge-m3'
    device: str = 'cpu'
    cache_folder: str = DEFAULT_CACHE
    revision: str | None = None
    dtype: str | None = None
    max_seq_length: int | None = None

    def canonical(self):
        cache=str(Path(self.cache_folder).resolve())
        revision=self.revision
        if revision is None and self.model == 'BAAI/bge-m3':
            revision=os.getenv('MODELDESK_BGE_REVISION') or BGE_REVISION
        ref=Path(cache)/('models--'+self.model.replace('/','--'))/'refs/main'
        if revision is None and ref.is_file(): revision=ref.read_text(encoding='utf-8').strip()
        return ModelConfig(self.model,self.device,cache,revision,self.dtype,self.max_seq_length)


_registry={}
_registry_lock=threading.Lock()


def get_service(config=None):
    config=(config or ModelConfig()).canonical()
    with _registry_lock:
        if config not in _registry: _registry[config]=EmbeddingService(config)
        return _registry[config]


def local_config():
    return ModelConfig(device=os.getenv('INTENT_LOCAL_BGE_DEVICE',os.getenv('MODELDESK_BGE_DEVICE','cpu')),
        cache_folder=os.getenv('MODELDESK_HF_CACHE') or ModelConfig.cache_folder)


class EmbeddingBusy(RuntimeError): pass


class EmbeddingService:
    def __init__(self,config):
        self.config=config; self._lock=threading.RLock(); self._admission=threading.Lock()
        self._pending=False; self._model=None; self._prototypes={}
        self.loads=0; self.load_ms=0.; self.encode_calls=0; self.prototype_builds=0; self.prototype_hits=0
        self.import_ms=0.; self.model_init_ms=0.; self.first_encode_ms=None; self.last_encode_ms=None

    def _load(self):
        if self._model is None:
            started=time.perf_counter()
            from sentence_transformers import SentenceTransformer
            self.import_ms+=(time.perf_counter()-started)*1000
            started=time.perf_counter()
            kwargs={'device':self.config.device,'cache_folder':self.config.cache_folder,'local_files_only':True}
            if self.config.revision: kwargs['revision']=self.config.revision
            model=SentenceTransformer(self.config.model,**kwargs)
            if self.config.dtype=='float32': model.float()
            elif self.config.dtype not in (None,'float32'): raise ValueError('Unsupported explicit dtype')
            if self.config.max_seq_length is not None: model.max_seq_length=self.config.max_seq_length
            self._model=model; self.loads+=1
            elapsed=(time.perf_counter()-started)*1000
            self.model_init_ms+=elapsed; self.load_ms+=elapsed
        return self._model

    @property
    def tokenizer(self):
        with self._lock: return self._load().tokenizer

    @property
    def max_seq_length(self):
        # Existing offline chunk audits read this SentenceTransformer attribute.
        with self._lock: return self._load().max_seq_length

    def encode(self,texts,**kwargs):
        # RAG callers keep exactly their encode arguments, including batch defaults.
        with self._lock:
            from core.deadline import require
            require('embedding.encode')
            model=self._load(); started=time.perf_counter()
            result=model.encode(texts,**kwargs); self.encode_calls+=1
            self.last_encode_ms=(time.perf_counter()-started)*1000
            if self.first_encode_ms is None:self.first_encode_ms=self.last_encode_ms
            return result

    def vectors(self,message,templates):
        snapshot=[(str(key),list(rows)) for key,rows in templates.items()]
        key=hashlib.sha256(json.dumps([repr(self.config),snapshot,{'normalize':True,'numpy':True}],ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            if key not in self._prototypes:
                flat=[text for rows in templates.values() for text in rows]
                vec=self.encode(flat,normalize_embeddings=True,convert_to_numpy=True)
                if vec.shape[1]!=1024: raise RuntimeError('Local BGE dimension mismatch')
                groups={}; offset=0
                for category,rows in templates.items():
                    groups[category]=vec[offset:offset+len(rows)].tolist(); offset+=len(rows)
                self._prototypes={key:groups}; self.prototype_builds+=1
            else: self.prototype_hits+=1
            query=self.encode([message],normalize_embeddings=True,convert_to_numpy=True)[0].tolist()
            if len(query)!=1024: raise RuntimeError('Local BGE query dimension mismatch')
            import copy
            return copy.deepcopy(self._prototypes[key]),query,'local-bge/BAAI/bge-m3'

    async def _thread(self,operation):
        # At most one pending async job, including a thread surviving cancellation.
        with self._admission:
            if self._pending: raise EmbeddingBusy('Local embedding execution busy')
            self._pending=True
        def work():
            try: return operation()
            finally:
                with self._admission: self._pending=False
        task=asyncio.create_task(asyncio.to_thread(work))
        task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return await asyncio.shield(task)

    async def vectors_async(self,message,templates):
        return await self._thread(lambda:self.vectors(message,templates))

    async def encode_async(self,texts,**kwargs):
        return await self._thread(lambda:self.encode(texts,**kwargs))

    async def warmup_async(self):
        return await self.encode_async(['ModelDesk 检索测试'],normalize_embeddings=True,convert_to_numpy=True)

    def status(self):
        return {'config':repr(self.config),'loaded':self._model is not None,'loads':self.loads,
                'load_ms':self.load_ms,'encode_calls':self.encode_calls,'prototype_builds':self.prototype_builds,
                'prototype_hits':self.prototype_hits,'async_pending':self._pending,
                'dependency_import_ms':self.import_ms,'model_and_tokenizer_init_ms':self.model_init_ms,
                'first_encode_ms':self.first_encode_ms,'last_encode_ms':self.last_encode_ms}
