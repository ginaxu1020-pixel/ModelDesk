"""User-run HTTP acceptance only. Does not load .env, models, or credentials."""
import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.redaction import redact

QUESTIONS = [
    ('technical', 'Authorization Bearer请求头如何填写？API返回401怎么办？'),
    ('compound', 'API返回429，而且我还想查询模拟账户的Credits余额。'),
    ('multi', '我想查询模拟账户的Credits余额。'),
    ('multi', '另外，请告诉我如何开始使用OpenRouter。'),
    ('multi', '不查余额了，现在只想了解哪些模型支持工具调用。'),
]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:8010')
    parser.add_argument('--limit', type=int, choices=range(1,6), default=1)
    parser.add_argument('--case-ids', type=int, choices=range(1,6), nargs='+',
                        help='Select existing case IDs; selected cases use independent new sessions')
    parser.add_argument('--evidence-dir', type=Path,
                        default=Path(__file__).resolve().parents[1]/'data/eval/modeldesk/evidence_trace/records')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if args.output.exists():raise SystemExit('Refusing to overwrite acceptance result')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener=build_opener(ProxyHandler({}));run_id=uuid.uuid4().hex
    results={'run_id':run_id,'kind':'user_executed_real_service','rows':[]}
    def http(path, payload=None):
        body=None if payload is None else json.dumps(payload,ensure_ascii=False).encode('utf-8')
        request=Request(args.base_url.rstrip('/')+path,data=body,
                        headers={'Content-Type':'application/json; charset=utf-8'})
        with opener.open(request, timeout=65) as response:
            return json.loads(response.read().decode('utf-8-sig'))
    def save():
        args.output.write_text(json.dumps(redact(results), ensure_ascii=False, indent=2), encoding='utf-8')
    selected=list(dict.fromkeys(args.case_ids)) if args.case_ids else list(range(1,args.limit+1))
    for case_id in selected:
        number=case_id-1;family,query=QUESTIONS[number]
        if args.case_ids:
            family=f'selected-{case_id}'
        started=time.monotonic();row={'case':case_id,'query':query}
        try:
            chat=http('/chat',{'user_id':'demo-account','conv_id':f'a8-accept-{run_id}-{family}',
                'client_request_id':f'{run_id}-{number}', 'message':query})
            for key in ['request_id','intent','primary_agent','supporting_agents','routing_reason',
                        'tools_used','latency_ms','status','performance']:
                row[key]=chat.get(key)
            row['response']=re.sub(r'<(think|thinking|analysis|reasoning)\b[^>]*>.*?(?:</\1\s*>|\Z)',
                                    '[HIDDEN_CONTENT_REMOVED]',chat.get('response',''),flags=re.I|re.S)
            trace=http('/trace/tool/'+chat['request_id'])
            raw=trace.get('trace',{})
            row['trace_found']=trace.get('found')
            row['intent_classification']=raw.get('intent_classification')
            row['request_budget']=raw.get('request_budget')
            row['evidence_observation']=raw.get('evidence_observation')
            record_id=(row['evidence_observation'] or {}).get('record_id','')
            if re.fullmatch('[a-f0-9]{64}',record_id):
                path=args.evidence_dir/(record_id+'.json')
                row['evidence_file_found']=path.is_file()
                if path.is_file():
                    record=json.loads(path.read_text(encoding='utf-8'))
                    row['evidence_request_matches']=record.get('request_id')==chat['request_id']
                    row['evidence_capture_complete']=record.get('complete')
            allowed={'event','agent_type','tool_name','tool_use_id','success','result_success','failure_type','timeout',
                'circuit_state','degraded','fallback_reason','latency_ms','duration_ms','model_requests',
                'tool_requests','tool_executions','duplicate_reuses','final_only','termination_reason','usage',
                'input','cached','cache_hit','reranked','reused','source'}
            row['tool_events']=[{k:v for k,v in event.items() if k in allowed} for event in raw.get('tool_calls',[])]
            row['model_call_count']=len((chat.get('performance') or {}).get('llm_calls',[]))
        except Exception as exc:
            row['error_type']=type(exc).__name__
            if isinstance(exc,HTTPError):row['http_status']=exc.code
        row['observed_http_ms']=(time.monotonic()-started)*1000
        results['rows'].append(row);save()
        if row.get('error_type'):break  # no automatic paid retry
    print(json.dumps({'output':str(args.output),'completed':len(results['rows'])}))


if __name__=='__main__':main()
