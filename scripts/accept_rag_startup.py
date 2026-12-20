"""User-run, UTF-8 HTTP readiness + four uncached searches; no keys/models/LLM."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, ProxyHandler

QUERIES = [
    'Authorization Bearer 请求头如何填写？',
    '429 Retry-After 应该如何重试？',
    'Tool Calling tools tool_choice 参数如何使用？',
    'Streaming stream=true 如何处理 SSE？',
]


def http(opener, url, method='GET'):
    with opener.open(Request(url, method=method), timeout=120) as response:
        return json.loads(response.read().decode('utf-8-sig'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url',default='http://127.0.0.1:8010')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preload',choices=['true','false'],required=True)
    parser.add_argument('--started-at',help='UTC timestamp captured immediately before recreate; includes Compose time')
    parser.add_argument('--ready-timeout',type=float,default=180.)
    args=parser.parse_args()
    if args.output.exists():raise SystemExit('Refusing to overwrite result')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    opener=build_opener(ProxyHandler({})); base=args.base_url.rstrip('/')
    report={'kind':'user_run_real_cpu_search_acceptance','rows':[], 'expected_preload':args.preload=='true'}
    started=time.monotonic()
    def save():args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        while True:
            try:
                health=http(opener,base+'/health')
                break
            except (HTTPError,URLError,TimeoutError,OSError):
                if time.monotonic()-started>=args.ready_timeout:raise TimeoutError('readiness_timeout')
                time.sleep(1)
        report['poll_to_ready_ms']=(time.monotonic()-started)*1000
        report['ready_at']=datetime.now(timezone.utc).isoformat()
        if args.started_at:
            deploy_started=datetime.fromisoformat(args.started_at.replace('Z','+00:00'))
            if deploy_started.tzinfo is None:raise ValueError('started-at requires timezone')
            report['compose_start_to_observed_ready_ms']=(datetime.now(timezone.utc)-deploy_started).total_seconds()*1000
        report['health_before']={k:health.get(k) for k in ('status','startup','rag')}
        startup=health.get('startup') or {}; rag=health.get('rag') or {}
        if (startup.get('rag_preload') or {}).get('enabled') != report['expected_preload']:
            raise ValueError('preload_configuration_mismatch')
        if rag.get('mode')!='fast':raise ValueError('fast_mode_required_to_avoid_llm')
        for number,query in enumerate(QUERIES,1):
            phase=time.monotonic()
            result=http(opener,base+'/search?'+urlencode({'query':query,'top_k':5}),'POST')
            row={k:result.get(k) for k in ('retrieval_mode','cached','cache_hit','reranked','degraded',
                'degradation_reason','retrieval_timings','elapsed_ms','sync_check_ms','initialization_in_request')}
            row.update(number=number,query=query,http_ms=(time.monotonic()-phase)*1000,
                       evidence=[{k:item.get(k) for k in ('chunk_id','source_document_id','source_url','section_path')}
                                 for item in result.get('results',[])])
            report['rows'].append(row);save()
            if row['cached'] or row['cache_hit']:raise ValueError('unexpected_cache_hit_restart_app_before_test')
            if row['reranked'] or row['retrieval_mode']!='fast' or row['degraded'] or not row['evidence']:
                raise ValueError('search_acceptance_failed')
        health=http(opener,base+'/health')
        report['health_after']={k:health.get(k) for k in ('status','startup','rag')}
        report['model_loads']=(health.get('rag') or {}).get('embedding',{}).get('loads')
        if report['model_loads']!=1:raise ValueError('expected_one_shared_model_load')
        report['passed']=True
    except Exception as exc:
        report.update(passed=False,error_type=type(exc).__name__)
        # Only local validation messages, never remote exception bodies/headers.
        if isinstance(exc,ValueError):report['failure']=str(exc)
    save()
    print(json.dumps({'output':str(args.output),'passed':report['passed'],'searches':len(report['rows'])}))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
