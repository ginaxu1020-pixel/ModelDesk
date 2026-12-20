import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tooling.knowledge_base import KnowledgeBase
from tooling.openrouter_knowledge import initialize

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--host',default=os.getenv('CHROMA_HOST'));p.add_argument('--port',type=int,default=int(os.getenv('CHROMA_PORT','8000')))
    p.add_argument('--path',default='data/chroma_openrouter_formal')
    p.add_argument('--device',default=os.getenv('MODELDESK_BGE_DEVICE','cpu'));p.add_argument('--cache-folder',default=os.getenv('MODELDESK_HF_CACHE'))
    args=p.parse_args()
    kb=KnowledgeBase(chroma_host=args.host or 'localhost',chroma_port=args.port,chroma_path=args.path,
                     collection_name='modeldesk_openrouter_namespace',force_local=not bool(args.host))
    if args.host and not kb._use_server:raise RuntimeError('指定Chroma服务不可用')
    print({'openrouter_chunks':initialize(kb._client,args.device,args.cache_folder)})
