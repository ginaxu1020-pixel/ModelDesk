"""Frozen automatic-reference offline evaluation; never loads credentials or calls LLMs."""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_openrouter_kb import DATA, chunks, digest
from tooling.knowledge_base import KnowledgeBase
from tooling.hybrid_retrieval import LocalDenseIndexes, BM25Retriever, rrf_fuse

OUT = ROOT/'data/eval/modeldesk/openrouter_v21'


def write(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def improve(text):
    # Exported Mintlify accordions are plain blockquotes, not JSX: restore FAQ boundaries.
    text = re.sub(r'(?m)^> \[accordion\] (.+)$', r'### \1', text)
    text = re.sub(r'(?m)^> ?', '', text)
    text = '\n'.join(x for x in text.splitlines() if 'Use this file to discover all available pages' not in x)
    # Split oversized tables by rows, preserving the two header lines.
    def table(match):
        lines = match.group().strip().splitlines()
        groups, current = [], lines[:2]
        for row in lines[2:]:
            if sum(map(len, current)) + len(row) > 1400 and len(current) > 2:
                groups.append('\n'.join(current)); current = lines[:2]
            current.append(row)
        groups.append('\n'.join(current))
        return '\n\n'.join(groups)+'\n'
    text = re.sub(r'(?m)^\|.*\n\|[ :|\-]+\n(?:\|.*\n?)+', table, text)
    # Sentence splitting outside fences; code stays atomic even if oversized.
    result, fenced = [], False
    for line in text.splitlines():
        if re.match(r'^\s*(```|~~~)', line): fenced = not fenced
        if len(line) > 1400 and not fenced and not line.startswith('|'):
            result.extend(re.split(r'(?<=[.!?])\s+', line))
        else: result.append(line)
    return '\n'.join(result)


def spans(text):
    """Source sections and evidence use original normalized coordinates, not chunk IDs."""
    pattern = re.compile(r'(?m)^(#{1,6}) (.+)$|^> \[accordion\] (.+)$')
    matches = list(pattern.finditer(text))
    result = []
    for i, match in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        title = match[2] or match[3]
        body = text[match.end():end].strip()
        if len(body) < 100: continue
        candidates = re.split(r'\n\s*\n', body)
        evidence = next((p.strip() for p in candidates if 100 <= len(p.strip()) <= 900
                         and '```' not in p and not p.lstrip().startswith(('|', '#', '<'))), None)
        if evidence:
            result.append((title, evidence, text.find(evidence, match.end()), bool(match[3])))
    return result


def norm(text):
    return re.sub(r'\W+', '', text.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--cache-folder")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'freeze.json').exists():
        raise RuntimeError('Output already frozen; preserve results and use a new version directory')
    manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    frozen = json.loads((DATA/'chunks.json').read_text(encoding='utf-8'))
    write('structured_336_snapshot.json', frozen)
    documents = {}
    for item in manifest:
        slug = item['source_url'].split('/docs/')[1][:-3]
        documents[item['document_id']] = (DATA/'normalized'/(slug.replace('/', '__')+'.md')).read_text(encoding='utf-8')
    modes = {k: [] for k in ('e0', 'e1', 'e2', 'e3', 'e4')}
    base = object.__new__(KnowledgeBase)
    cases = []
    for doc, text in documents.items():
        for title, evidence, start, faq in spans(text):
            if title.lower() in {'overview', 'example', 'examples', 'usage', 'getting started'}: continue
            query = title if faq or title.endswith('?') else f'OpenRouter {title}'
            if len(query) < 12 or len(query) > 180: continue
            if any(SequenceMatcher(None, norm(query), norm(c['query'])).ratio() > .85 for c in cases): continue
            group = doc+'|'+title
            cases.append({'case_id': f'OR{len(cases)+1:03}', 'query': query, 'document_id': doc,
                          'section': title, 'evidence': evidence, 'source_start': start,
                          'source_end': start+len(evidence), 'source_url': next(x['source_url'] for x in manifest if x['document_id']==doc),
                          'label_type': 'automatic_reference_not_human_ground_truth',
                          'method': 'official_faq_extraction' if faq else 'heading_template',
                          'language': 'en', 'category': 'faq' if faq else 'section',
                          'split': 'holdout' if int(digest(group)[:8],16)%4==0 else 'dev',
                          'lexical_overlap': len(set(re.findall(r'\w+',query.lower())) & set(re.findall(r'\w+',text.lower()))) / max(1,len(set(re.findall(r'\w+',query.lower())))),
                          'direct_query_in_corpus': query in text or title in text})
        for mode, size in [('e0',500),('e1',500),('e2',1500)]:
            for i, content in enumerate(base._chunk_text(text, chunk_size=size)):
                modes[mode].append({'document_id':doc,'chunk_id':digest(mode+doc+str(i)), 'content':content})
        modes['e3'].extend(dict(x) for x in frozen if x['document_id']==doc)
        modes['e4'].extend(chunks(improve(text),doc))
    # Limit to 100 deterministic, source-derived cases; no output-guided filtering.
    cases = cases[:100]
    write('automatic_cases.json',cases)
    write('chunk_variants.json',modes)
    write('freeze.json',{'source_sha256': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA/'raw').glob('*.md')},
                         'dataset_sha256':digest(json.dumps(cases,sort_keys=True)), 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         'config':{'dense_top_k':10,'bm25_top_k':10,'rrf_k':60,'weights':[1,1],'final_top_k':5},
                         'metrics':'document hit; section/evidence via whitespace-normalized reference-span containment in top5 union; no fuzzy relevance labels'})
    indexes = None
    results, quality = {}, {}
    for mode, rows in modes.items():
        for i,row in enumerate(rows): row.update(title=' > '.join(row.get('section_path',[])),category='openrouter',version='v21-eval',tags='',source='official',chunk_index=i)
        index = LocalDenseIndexes(OUT/'local_index',rows,bge_collection='openrouter_'+mode)
        if mode == 'e0': index.build_minilm()
        else:
            if indexes is None: index.load_bge(args.device,args.cache_folder); indexes=index
            else: index.model=indexes.model
        token_lengths = None
        if mode != 'e0':
            token_lengths=[len(index.model.tokenizer.encode(x['content'],truncation=False)) for x in rows]
        t=time.perf_counter()
        if mode!='e0': index.build_bge()
        build_ms=(time.perf_counter()-t)*1000
        bm=BM25Retriever(rows)
        by_id={x['chunk_id']:x for x in rows}
        out=[]
        for case in cases:
            if case['split']!='dev': continue
            t=time.perf_counter()
            if mode=='e0': final,_=index.search_minilm(case['query'],5); candidate_count=len(final)
            else:
                dense,_=index.search_bge(case['query'],10); sparse=bm.search(case['query'],10)
                candidate_count=len({x['chunk_id'] for x in dense+sparse})
                final=rrf_fuse({'bge':dense,'bm25':sparse},top_k=5)
            elapsed=(time.perf_counter()-t)*1000
            evidence=norm(case['evidence'])
            found=[norm(by_id[x['chunk_id']]['content']) for x in final if x['document_id']==case['document_id']]
            # Coverage of source evidence characters via exact substring matches; all-or-nothing reliable reference unit.
            hit=any(evidence in content for content in found)
            rank=next((i for i,x in enumerate(final,1) if x['document_id']==case['document_id']),None)
            texts=[by_id[x['chunk_id']]['content'] for x in final]
            out.append({'case_id':case['case_id'],'query':case['query'],'reference':case,'results':[dict(x,content=by_id[x['chunk_id']]['content']) for x in final],
                        'document_hit':rank is not None,'evidence_unit_recall':int(hit),'section_hit':hit,
                        'mrr':1/rank if rank else 0,'latency_ms':elapsed,'candidate_count':candidate_count,
                        'duplicate_body_ratio':(len(texts)-len(set(texts)))/max(1,len(texts)),
                        'evidence_tokens':sum(len(indexes.model.tokenizer.encode(x,truncation=False)) for x in texts) if indexes else None,
                        'failure_reason':None if hit else 'reference_span_not_fully_contained_in_any_top5_chunk'})
        results[mode]=out
        n=len(out)
        lengths=sorted(token_lengths or [])
        quality[mode]={'chunks':len(rows),'build_ms':build_ms,'token_p50':lengths[len(lengths)//2] if lengths else None,
                       'token_p95':lengths[math.ceil(.95*len(lengths))-1] if lengths else None,'token_max':max(lengths,default=None),
                       'encoder_max_seq_length':index.model.max_seq_length if index.model else None,
                       'would_truncate':sum(n>index.model.max_seq_length for n in lengths) if lengths else None,
                       'metrics':{key:sum(float(r[key]) for r in out)/n for key in ['document_hit','section_hit','evidence_unit_recall','mrr','latency_ms','duplicate_body_ratio']},
                       'p95_latency_ms':sorted(r['latency_ms'] for r in out)[math.ceil(.95*n)-1]}
        write('results.json',results);write('quality_metrics.json',quality)
    print(json.dumps({'cases':len(cases),'dev':sum(c['split']=='dev' for c in cases),'holdout':sum(c['split']=='holdout' for c in cases),'metrics':quality}))


if __name__=='__main__': main()
