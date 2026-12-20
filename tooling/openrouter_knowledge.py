"""Load the locally generated revised chunks without resplitting or mixing demo documents."""
import hashlib
import os
import json
import time
from pathlib import Path
from tooling.hybrid_retrieval import HybridRetriever, LocalDenseIndexes, BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = Path(os.getenv('MODELDESK_OPENROUTER_CHUNKS', str(ROOT/'data/runtime/openrouter/chunks.json')))
MANIFEST = Path(os.getenv('MODELDESK_OPENROUTER_MANIFEST', str(ROOT/'data/runtime/openrouter/manifest.json')))
COLLECTION = 'modeldesk_openrouter_v21_bge'


def load_chunks(path=CHUNKS, manifest_path=MANIFEST):
    try:
        blob=Path(path).read_bytes()
        generated=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise RuntimeError('OpenRouter运行资源缺失；请先执行知识库准备和初始化脚本') from exc
    if hashlib.sha256(blob).hexdigest()!=generated['chunks_file_sha256']:
        raise ValueError('OpenRouter片段与生成清单Hash不一致')
    rows=json.loads(blob)
    manifest={r['document_id']:r for r in generated['documents']}
    if not rows or len(rows)!=generated['chunk_count'] or len({r['chunk_id'] for r in rows})!=len(rows):
        raise ValueError('OpenRouter片段数量或唯一ID校验失败')
    for row in rows:
        row['source']=manifest[row['document_id']]['source_url']
        row['source_hash']=manifest[row['document_id']]['raw_sha256']
        if not row['source'].startswith('https://openrouter.ai/docs/'):
            raise ValueError('非官方来源')
        row.update(title=' > '.join(row['section_path']),category='openrouter',
                   version=generated['version'],tags='',chunk_index=0)
    return rows


def initialize(client,device='cpu',cache_folder=None):
    rows=load_chunks()
    index=LocalDenseIndexes(None,rows,client=client,bge_collection=COLLECTION,create_minilm=False)
    saved=index.bge.get(include=[])
    if set(saved['ids']) - {r['chunk_id'] for r in rows}:
        raise RuntimeError('现有OpenRouter索引包含不同版本的片段；请使用新的独立Chroma数据卷初始化')
    index.load_bge(device,cache_folder)
    index.build_bge()
    return index.bge.count()


class OpenRouterRetriever(HybridRetriever):
    async def preload(self):
        def prepare():
            self._ensure_synced()
            import jieba
            phase=time.perf_counter()
            jieba.initialize()
            self.initialization_timings['jieba_preload_ms']=(time.perf_counter()-phase)*1000
        await self._run_sync(prepare)
        return self.runtime_status()

    def sync_index(self):
        started=time.perf_counter(); timings={}
        rows=load_chunks()
        timings['source_read_ms']=(time.perf_counter()-started)*1000
        phase=time.perf_counter()
        index=LocalDenseIndexes(None,rows,client=self.kb._client,bge_collection=COLLECTION,
                                create_minilm=False,existing_only=True)
        saved=index.bge.get(include=['documents'])
        if dict(zip(saved['ids'],saved['documents']))!={r['chunk_id']:r['content'] for r in rows}:
            raise RuntimeError('OpenRouter索引缺失或版本不一致；请先运行初始化脚本')
        timings['chroma_collection_validate_ms']=(time.perf_counter()-phase)*1000
        phase=time.perf_counter()
        index.load_bge(self.device,self.cache_folder)
        timings['model_load_and_probe_ms']=(time.perf_counter()-phase)*1000
        phase=time.perf_counter()
        self._indexes=index;self._bm25=BM25Retriever(rows)
        timings['bm25_and_jieba_ms']=(time.perf_counter()-phase)*1000
        import hashlib
        self._version=hashlib.sha256(json.dumps([(r['chunk_id'],r['content']) for r in rows]).encode()).hexdigest()
        self._dirty=False
        timings['total_ms']=(time.perf_counter()-started)*1000
        self.initialization_timings=timings
        return len(rows)

    def _evidence(self,row,by_id):
        result=super()._evidence(row,by_id)
        result['section_path']=by_id[row['chunk_id']]['section_path']
        result['source_url']=by_id[row['chunk_id']]['source']
        result['source_hash']=by_id[row['chunk_id']]['source_hash']
        import hashlib
        result['content_hash']=hashlib.sha256(by_id[row['chunk_id']]['content'].encode()).hexdigest()
        return result

    async def search(self,query,top_k=5,mode=None,manager=None,permission_scope="public"):
        if (mode or self.mode)=='legacy':
            raise ValueError('OpenRouter结构化知识库暂不支持legacy；请显式选择模拟知识库兼容模式')
        return await super().search(query,top_k,mode,manager,permission_scope)

    async def add_documents_async(self,documents):
        raise ValueError('OpenRouter快照只允许通过独立初始化入口更新')

    async def delete_document_async(self,document_id):
        raise ValueError('OpenRouter官方快照为只读')
