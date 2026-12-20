import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from core import evidence_trace as e
from core.skill_loader import SkillManager, Skill
from agents.agent_orchestrator import GeneralAgent, Request, ResponseComposer, AgentResponse, AgentType
from agents.tools import build_shared_rag_tools, make_tool


class Client:
    base_url=''
    def __init__(self, steps):
        self.calls=[];self.steps=steps;self.messages=SimpleNamespace(create=self.create)
    async def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        await asyncio.sleep(0)
        return SimpleNamespace(content=self.steps[len(self.calls)-1],stop_reason='end_turn',
            usage=SimpleNamespace(input_tokens=10,output_tokens=2,cache_read_input_tokens=4))


def answer(text='done'):
    return [{'type':'text','text':text}]


def use(i='t1',query='limits'):
    return [{'type':'tool_use','id':i,'name':'search_knowledge_base','input':{'query':query}}]


class Harness:
    def __init__(self, agent):self.agent=agent
    @e.observe_request
    async def run(self, req):
        result=await self.agent._call_llm(req)
        return SimpleNamespace(response=result.content,status=result.status)


def record(directory, req):
    return json.loads((directory/(req.evidence_observation['record_id']+'.json')).read_text(encoding='utf8'))


def deref(doc, ref):
    return doc['blobs'][ref['ref']]['content']


def make_agent(steps, manager=None):
    client=Client(steps)
    skill=SkillManager('.')
    skill._skills=[Skill('test-skill','public','evidence rules','skills/example.md',agents=['general'])]
    agent=GeneralAgent(client, 'mock', skill_manager=skill)
    manager=manager or SimpleNamespace(_modeldesk_retriever=SimpleNamespace(search=AsyncMock(return_value=
        SimpleNamespace(success=True, data=[{'document_id':'d1','chunk_id':'c1','source_url':'https://openrouter.ai/docs/faq',
            'section_path':['Limits'],'content':'evidence text'}], retrieval_mode='fast', cached=False))))
    tools=build_shared_rag_tools(manager);agent.set_shared_tools(tools)
    agent.get_tools=lambda:tools
    return agent,client


def test_off_on_identical_requests_and_evidence_links(monkeypatch,tmp_path):
    monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    requests=[]
    for enabled in ['false','true']:
        monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE',enabled)
        agent,client=make_agent([use(),answer()])
        req=Request('limits','demo-account','c',request_id='controlled-1')
        result=asyncio.run(Harness(agent).run(req));assert result.response=='done'
        requests.append(client.calls)
        if enabled=='false':assert not list(tmp_path.iterdir())
    assert requests[0]==requests[1]
    doc=record(tmp_path,req)
    tool=next(v for v in doc['events'] if v['event']=='tool_result')
    models=[v for v in doc['events'] if v['event']=='model_input']
    assert models[1]['evidence'][0]['content']==tool['wire_content']
    assert tool['tool_use_id']=='t1' and tool['model_round']==1
    rag=next(v for v in doc['events'] if v['event']=='rag_return')
    assert rag['tool_use_id']=='t1' and rag['retrieval_mode']=='fast'
    assert deref(doc,rag['ranked_items'])[0]['item']['chunk_id']=='c1'
    assert any(v['event']=='skill_injected' for v in doc['events'])
    assert len([v for v in doc['events'] if v['event']=='model_usage'])==2


def test_parallel_agents_composer_and_context_isolation(monkeypatch,tmp_path):
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE','true');monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    class Multi:
        @e.observe_request
        async def run(self,req):
            one,_=make_agent([answer(req.message+'-A')]);two,_=make_agent([answer(req.message+'-B')])
            two.agent_type=AgentType.BILLING
            outputs=await asyncio.gather(one._call_llm(req),two._call_llm(req))
            responses=[AgentResponse(role,out.content,True) for role,out in zip([AgentType.GENERAL,AgentType.BILLING],outputs)]
            c=ResponseComposer(Client([answer('composed-'+req.message)]),'mock')
            result=await c.compose_result(req,responses)
            return SimpleNamespace(response=result.content,status=result.status)
    async def run():
        reqs=[Request(text,'demo-account','c',request_id=text) for text in ['REQ_ALPHA','REQ_BETA']]
        await asyncio.gather(*(Multi().run(r) for r in reqs))
        return reqs
    reqs=asyncio.run(run())
    for req in reqs:
        doc=record(tmp_path,req);serialized=json.dumps(doc)
        other='REQ_BETA' if req.message=='REQ_ALPHA' else 'REQ_ALPHA'
        assert other not in serialized
        events=doc['events'];assert sum(v['event']=='agent_answer' for v in events)==2
        assert any(v['event']=='composer_input' for v in events)
        assert any(v['event']=='composer_output' and not v['fallback'] for v in events)


def test_different_parameters_and_reuse_are_distinct(monkeypatch,tmp_path):
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE','true');monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    monkeypatch.setenv('MODELDESK_AGENT_MAX_MODEL_REQUESTS','4')
    agent,_=make_agent([use('1','a'),use('2','a'),use('3','b'),answer()])
    req=Request('test','demo-account','c');asyncio.run(Harness(agent).run(req))
    tools=[v for v in record(tmp_path,req)['events'] if v['event']=='tool_result']
    assert tools[0]['parameter_fingerprint']==tools[1]['parameter_fingerprint']
    assert tools[2]['parameter_fingerprint']!=tools[0]['parameter_fingerprint']
    assert [v['reused'] for v in tools]==[False,True,False]
    assert [v['tool_use_id'] for v in tools]==['1','2','3']


@pytest.mark.parametrize('result',[
    SimpleNamespace(success=False,data=[],error='failed',degraded=True),
    SimpleNamespace(success=True,data=[],cached=True,degraded=False),
    SimpleNamespace(success=True,data=[{'content':'fallback evidence'}],degraded=True),
])
def test_empty_failed_and_degraded(monkeypatch,tmp_path,result):
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE','true');monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    manager=SimpleNamespace(_modeldesk_retriever=SimpleNamespace(search=AsyncMock(return_value=result)))
    agent,_=make_agent([use(),answer()],manager)
    req=Request('x','demo-account','c');asyncio.run(Harness(agent).run(req))
    event=next(v for v in record(tmp_path,req)['events'] if v['event']=='rag_return')
    assert event['success']==result.success and event['degraded']==result.degraded


def test_timeout_recorded_without_fabricated_evidence(monkeypatch,tmp_path):
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE','true');monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    monkeypatch.setenv('MODELDESK_AGENT_TOOL_TIMEOUT_S','.01')
    async def slow(*args):await asyncio.sleep(.05);return {'success':True}
    agent,_=make_agent([use(),answer()]);tools={'search_knowledge_base':make_tool('search_knowledge_base','test',{'query':{'type':'string'}},slow)}
    agent.get_tools=lambda:tools
    req=Request('x','demo-account','c');asyncio.run(Harness(agent).run(req))
    doc=record(tmp_path,req);event=next(v for v in doc['events'] if v['event']=='tool_result')
    assert deref(doc,event['result'])['timeout'] is True
    assert not any(v['event']=='rag_return' for v in doc['events'])


def test_sanitization_simulated_fields_and_capture_truncation(tmp_path):
    r=e.Recorder('safe',tmp_path,blob_limit=150)
    value={'api_key':'secret-plain','authorization':'Bearer private', 'email':'hello@example.org',
           'balance':123,'reasoning':'private-reasoning-detail','content':'<think>hidden text</think>Bearer token-value'}
    ref=r.blob(value);r.emit('test',value=ref);r.save()
    text=(tmp_path/(r.record_id+'.json')).read_text()
    assert all(secret not in text for secret in ['secret-plain','Bearer private','hello@example.org','private-reasoning-detail','hidden text','token-value'])
    assert json.loads(text)['truncated_blobs']==1 and not json.loads(text)['complete']
    safe=e.clean({'is_simulated':True,'balance':25,'account_id':'demo-account','source':'fixture'})
    assert safe['balance']==25 and safe['account_id']=='demo-account'
    assert e.clean({'balance':125})['balance']=='[PRIVATE_FIELD_REMOVED]'


def test_non_demo_is_not_captured_and_disk_failure_is_non_fatal(monkeypatch,tmp_path):
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE','true');monkeypatch.setattr(e,'DIRECTORY',tmp_path)
    agent,_=make_agent([answer()]);req=Request('x','real-account','c')
    assert asyncio.run(Harness(agent).run(req)).response=='done'
    assert not list(tmp_path.iterdir()) and req.evidence_observation['reason']=='controlled_demo_only'
    monkeypatch.setattr(e,'DIRECTORY',tmp_path/'not-directory');(tmp_path/'not-directory').write_text('file')
    agent,_=make_agent([answer()]);req=Request('x','demo-account','c')
    assert asyncio.run(Harness(agent).run(req)).response=='done'
    assert req.evidence_observation['status']=='unavailable'


def test_composer_identical_requests_and_fallback(tmp_path):
    sent=[]
    responses=[AgentResponse(AgentType.TECHNICAL,'technical facts',True),
               AgentResponse(AgentType.BILLING,'simulated data',True)]
    for enabled in [False,True]:
        recorder=e.Recorder('composer',tmp_path)
        token=e._current.set(recorder if enabled else None)
        try:
            client=Client([answer('combined')]);composer=ResponseComposer(client,'mock')
            result=asyncio.run(composer.compose_result(Request('request','demo-account','c'),responses))
            assert result.content=='combined'
            sent.append(client.calls)
        finally:e._current.reset(token)
    assert sent[0]==sent[1]
    token=e._current.set(recorder)
    try:
        result=asyncio.run(ResponseComposer(Client([answer('')]),'mock').compose_result(
            Request('request','demo-account','c'),responses))
        assert 'technical facts' in result.content and 'simulated data' in result.content
        assert any(v['event']=='composer_fallback' for v in recorder.events)
    finally:e._current.reset(token)


def test_rerank_real_200_character_cut_without_request_changes(tmp_path):
    from tooling.tool_manager import MCPToolManager as ToolManager
    items=[{'content':'x'*300+'LATE_EVIDENCE'},{'content':'second'},{'content':'third'}]
    calls=[]
    for enabled in [False,True]:
        r=e.Recorder('rerank',tmp_path);token=e._current.set(r if enabled else None)
        try:
            manager=ToolManager.__new__(ToolManager);manager._model='mock'
            client=Client([answer('[0,1,2]')]);manager._client=client
            output=asyncio.run(manager._rerank_with_status('question',items,1))
            assert output==([items[0]],True)
            calls.append(client.calls)
        finally:e._current.reset(token)
    assert calls[0]==calls[1]
    event=next(v for v in r.events if v['event']=='rerank_candidates')
    assert event['truncated_indices']==[0]
    assert 'LATE_EVIDENCE' not in r.blobs[event['sent_items_text']['ref']]['content']
    assert 'LATE_EVIDENCE' in r.blobs[event['full_items']['ref']]['content'][0]['content']


def test_acceptance_case_selection_utf8_and_new_sessions(monkeypatch,tmp_path):
    import io
    from scripts import accept_a8_http as accept
    posts=[]
    class Opener:
        def open(self, req, timeout):
            if req.data:
                body=json.loads(req.data.decode('utf8'));posts.append(body)
                response={'request_id':str(len(posts)),'response':'response','performance':{'llm_calls':[]}}
            else:response={'found':True,'trace':{}}
            return io.BytesIO(json.dumps(response,ensure_ascii=False).encode('utf8'))
    monkeypatch.setattr(accept,'build_opener',lambda *args:Opener())
    output=tmp_path/'accept.json'
    monkeypatch.setattr('sys.argv',['accept','--case-ids','1','2','4','--output',str(output)])
    accept.main()
    saved=json.loads(output.read_text(encoding='utf8'))
    assert [r['case'] for r in saved['rows']]==[1,2,4]
    assert len({r['conv_id'] for r in posts})==3
    assert [r['message'] for r in posts]==[accept.QUESTIONS[n-1][1] for n in [1,2,4]]


def test_redaction_preserves_content_addressed_references():
    digest='a13812345678b1234567890123456c'+'d'*34
    assert e.clean({'ref':digest})=={'ref':digest}
    assert e.clean('phone: 13812345678')=='phone: [PHONE_REMOVED]'
