"""Optional statistics-only observer; never persists prompt text."""
import hashlib
import json
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    from core.embedding_service import local_config
    config = local_config().canonical()
    return AutoTokenizer.from_pretrained(config.model, cache_dir=config.cache_folder,
        revision=config.revision, local_files_only=True)


def summarize_request(kwargs):
    if os.getenv('MODELDESK_CONTEXT_AUDIT','0')!='1':return None
    try:
        encode=lambda value:tokenizer().encode(value,add_special_tokens=False)
        def stat(value):
            text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
            return {'estimated_tokens':len(encode(text)),'chars':len(text),
                    'fingerprint':hashlib.sha256(text.encode()).hexdigest()}
        system=kwargs.get('system','')
        parts={'system_combined':stat(system),'tools_schema':stat(kwargs.get('tools',[]))}
        messages=[]
        for message in kwargs.get('messages',[]):
            content=message.get('content','')
            kind='text_or_context'
            if isinstance(content,list):
                kind='tool_results' if any(isinstance(b,dict) and b.get('type')=='tool_result' for b in content) else 'assistant_blocks'
            messages.append({'role':message.get('role'),'kind':kind,**stat(content if isinstance(content,(str,list,dict)) else str(content))})
        total=sum(x['estimated_tokens'] for x in parts.values())+sum(x['estimated_tokens'] for x in messages)
        return {'estimator':'BGE-M3 tokenizer; not DeepSeek billing tokenizer','parts':parts,'messages':messages,
                'estimated_total':total,'note':'RAG is nested in tool_results, not counted twice; wire framing excluded'}
    except Exception as ex:
        return {'observation_error':type(ex).__name__}
