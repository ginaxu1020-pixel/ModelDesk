import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from core.intent_recognizer import IntentRecognizer, IntentCategory
from core import structured_intent as protocol
from agents import agent_orchestrator as orch


def make_router():
    router = orch.AgentOrchestrator.__new__(orch.AgentOrchestrator)
    router._pool = {cls.agent_type: [cls(SimpleNamespace(), 'mock')]
                    for cls in (orch.GeneralAgent, orch.TechnicalAgent, orch.BillingAgent, orch.EscalationAgent)}
    return router


class Client:
    base_url = 'http://mock.invalid'
    def __init__(self, raw):
        self.raw = raw
        self.messages = SimpleNamespace(create=AsyncMock(side_effect=self.create))
    def with_options(self, **kwargs):
        assert kwargs == {'max_retries': 0}
        return self
    async def create(self, **kwargs):
        if isinstance(self.raw, Exception):
            raise self.raw
        return SimpleNamespace(content=[{'type': 'text', 'text': self.raw}], stop_reason='end_turn',
            usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def data(intent='billing', secondary=None, context=None, negated=None):
    return dict(intent=intent, confidence=.9, reasoning='[OMITTED]', secondary_intents=secondary or [],
                context_intents=context or [], negated_intents=negated or [])


def rec(raw=None):
    r = IntentRecognizer.__new__(IntentRecognizer)
    r.strategy='structured'; r.client=Client(json.dumps(data()) if raw is None else raw)
    r.model='frozen-mock'; r._cache={}; r._cache_expiries={}; r.cache_hits=0; r.cache_misses=0
    r._embedding=SimpleNamespace(provider='mock'); r._fallback_embedding=None
    r._fallback_bge=AsyncMock(return_value={'intent':'billing','confidence':.01,'source':'local-bge/BAAI/bge-m3'})
    r._pattern_recognize=AsyncMock()  # replaced below: synchronous production method
    r._pattern_recognize=lambda message: {'intent':IntentCategory.RATE_LIMIT,'confidence':.5}
    return r


def request(result, query='401 credits balance', history=None):
    return orch.Request(query,'demo-account','mock',intent=result.intent,
        intent_group=result.intent_group, intent_confidence=result.confidence, urgency=result.urgency,
        intent_result=result, history=history or [], conversation_state={})


def test_normal_and_cache_no_embedding_or_repeat_llm():
    r=rec(); first=asyncio.run(r.recognize('Credits?')); second=asyncio.run(r.recognize('Credits?'))
    assert not first.cache_hit and second.cache_hit and second.model_calls==0 and second.usage=={}
    assert r.client.messages.create.await_count==1
    r._fallback_bge.assert_not_called()
    second.secondary_intents.append('query')
    assert not r._cache[next(iter(r._cache))].secondary_intents


@pytest.mark.parametrize('raw', ['{', '{}', json.dumps({**data(), 'secondary_intents': None}), TimeoutError(), RuntimeError()])
def test_fallback_recovery_not_cached(raw):
    r=rec(raw); result=asyncio.run(r.recognize('check'))
    assert result.fallback and result.classification_source=='local-bge' and not r._cache
    r.client.raw=json.dumps(data()); result=asyncio.run(r.recognize('check'))
    assert not result.fallback and r.client.messages.create.await_count==2


def test_pattern_and_other():
    r=rec('{}');r._fallback_bge=AsyncMock(side_effect=RuntimeError())
    assert asyncio.run(r.recognize('x')).classification_source=='pattern'
    r._pattern_recognize=lambda message: {'intent':IntentCategory.OTHER,'confidence':0}
    result=asyncio.run(r.recognize('x'))
    assert result.intent==IntentCategory.OTHER
    assert make_router()._needs_clarification(request(result,'x'))


@pytest.mark.parametrize('d,support', [
    (data('technical_login'), []),
    (data('technical_login', context=['billing']), []),
    (data('technical_login', negated=['billing']), []),
    (data('technical_login', secondary=['query']), ['general']),
    (data('technical_login', secondary=['rate_limit','technical_crash']), []),
])
def test_formal_c2b(d,support):
    result=asyncio.run(rec(json.dumps(d)).recognize('401 credits balance'))
    route=make_router()._route_decision(request(result))
    assert [r.value for r in route.supporting_agents]==support


def test_handoff_and_role_unavailability():
    router=make_router()
    result=asyncio.run(rec(json.dumps(data('technical_login', secondary=['human_handoff']))).recognize('help'))
    assert router._route_decision(request(result)).primary_agent.value=='escalation'
    result=asyncio.run(rec(json.dumps(data('technical_login',secondary=['billing']))).recognize('help'))
    router._pool.pop(orch.AgentType.BILLING)
    req=request(result); route=router._route_decision(req)
    assert not route.supporting_agents and req.routing_blocks


def test_strategy_state_model_history_cache_isolation():
    r=rec(); k=r._cache_key('x',[],{})
    for attr,value in [('strategy','legacy'),('model','another')]:
        before=getattr(r,attr);setattr(r,attr,value)
        assert r._cache_key('x',[],{})!=k
        setattr(r,attr,before)
    assert r._cache_key('x',[],{'intent_tasks':{'active':['billing']}})!=k
    assert r._cache_key('x',[{'role':'user','content':'previous'}],{})!=k


def test_multiturn_replaces_canceled_tasks_and_trace():
    router=make_router();router._recent_tool_traces=[]
    router._execute=AsyncMock(return_value=orch.AgentResponse(
        orch.AgentType.GENERAL,'mock',True))
    previous={}
    for d in [data('billing'),data('billing',secondary=['query']),data('query',negated=['billing']),data('usage_query')]:
        result=asyncio.run(rec(json.dumps(d)).recognize('follow up', history=[{'role':'user','content':'old request'}]))
        req=request(result,'follow up');req.conversation_state=previous
        # Focus state persistence without running model/composer/agent workers.
        router.run_parallel=AsyncMock(side_effect=lambda *args: None)
        # Single-agent state paths use no real tools.
        if result.secondary_intents:
            asyncio.run(router.run(req))
        else:
            asyncio.run(router.run(req))
        previous=req.conversation_state
        assert previous['intent_tasks']['active']==[result.intent.value]+result.secondary_intents
    assert previous['intent_tasks']['active']==['usage_query']
    assert router._recent_tool_traces[-1]['intent_classification']['primary_intent']=='usage_query'


def test_s2_prompt_and_request_contract():
    natural={'query':'Bearer header?', 'history':[{'role':'user','content':'SDK issue'}]}
    r=rec();asyncio.run(r.recognize(natural['query'],natural['history']))
    actual=r.client.messages.create.call_args.kwargs
    current_prompt = actual['messages'][0]['content']
    assert 'reasoning' not in current_prompt and 'context_intents' not in current_prompt and 'negated_intents' not in current_prompt
    assert 'profile_patch' in current_prompt and 'event_updates' in current_prompt
    assert protocol.VERSION == 's2-active-tasks-memory-v2.1'
    assert actual['temperature']==.1 and actual['max_tokens']==2048


def test_output_truncation_is_not_accepted():
    r=rec()
    original=r.client.create
    async def truncated(**kwargs):
        response=await original(**kwargs)
        response.stop_reason='max_tokens'
        return response
    r.client.messages.create=AsyncMock(side_effect=truncated)
    result=asyncio.run(r.recognize('help'))
    assert result.fallback and result.fallback_reason=='output_truncated'


def test_memory_fields_independent_and_patches_not_cached():
    invalid = {**data('query'), 'profile_patch': ['invalid'],
               'event_updates': [{'action': 'invalid'}, {'action': ['malformed']}]}
    r = rec(json.dumps(invalid))
    result = asyncio.run(r.recognize('普通问题'))
    assert result.structured_valid and result.intent == IntentCategory.QUERY
    assert result.profile_patch == {} and result.event_updates == []
    r = rec(json.dumps({**data('query'), 'profile_patch': {'code_language': 'Python', 'answer_style': 'concise'}}))
    message = '请记住，以后优先给我Python代码示例，回答尽量简洁。'
    assert asyncio.run(r.recognize(message)).profile_patch == {'code_language': 'Python', 'answer_style': 'concise'}
    assert not r._cache
    asyncio.run(r.recognize(message))
    assert r.client.messages.create.await_count == 2


def test_explicit_history_and_cancelled_balance_recovery():
    r = rec(json.dumps(data('other')))
    result = asyncio.run(r.recognize('我使用的是什么操作系统？有什么回答偏好？'))
    assert result.intent == IntentCategory.QUERY and result.structured_valid
    r = rec(json.dumps(data('billing', negated=['billing'])))
    result = asyncio.run(r.recognize('不用查余额了，继续解决429问题。'))
    assert result.structured_valid and not result.fallback
    assert result.intent == IntentCategory.RATE_LIMIT
    assert result.memory_routing_adjustment == 'explicit_cancel_and_rate_limit'
    route = make_router()._route_decision(request(result, '不用查余额了，继续解决429问题。'))
    assert route.primary_agent.value == 'technical' and not route.supporting_agents


def test_s2_accepts_legacy_fields_and_requires_only_active_schema():
    raw = {'intent': 'account', 'confidence': 0, 'secondary_intents': [],
           'context_intents': ['account'], 'negated_intents': ['account'], 'reasoning': 'old'}
    parsed = protocol.parse_data(raw, [])
    assert parsed['intent'] == 'account' and parsed['confidence'] == 0
    assert not {'context_intents', 'negated_intents', 'reasoning'} & parsed.keys()
    assert protocol.parse_data({'intent': 'other', 'confidence': .7, 'secondary_intents': []}, [])['intent'] == 'other'


def test_normal_other_and_exhausted_vs_system_error():
    router = make_router()
    router._recent_tool_traces=[]
    router._execute = AsyncMock(return_value=orch.AgentResponse(
        orch.AgentType.GENERAL, 'mock', True))
    valid = asyncio.run(rec(json.dumps({'intent': 'other', 'confidence': .7, 'secondary_intents': []})).recognize('项目背景'))
    result = asyncio.run(router.run(request(valid, '项目背景')))
    assert result.primary_agent.value == 'general' and router._execute.await_count == 1
    assert valid.classification_status == 'valid' and not valid.clarification_required
    for raw, expected in [('{}', 'exhausted'), (RuntimeError(), 'system_error')]:
        r = rec(raw)
        r._fallback_bge=AsyncMock(side_effect=RuntimeError())
        r._pattern_recognize=lambda message: {'intent':'other','confidence':0}
        classified = asyncio.run(r.recognize('unknown'))
        result=asyncio.run(router.run(request(classified, 'unknown')))
        assert classified.clarification_required and classified.classification_status == expected
        assert not result.agent_types and '低置信度' not in result.routing_reason
        assert result.retryable == (expected == 'system_error')
    assert router._execute.await_count == 1


@pytest.mark.parametrize('source', ['local-bge', 'pattern'])
def test_degraded_route_does_not_reenter_keywords(source):
    r = rec('{}')
    r._fallback_bge=AsyncMock(return_value={'intent':'technical_login','confidence':.01,'source':'local-bge'})
    if source == 'pattern':
        r._fallback_bge=AsyncMock(side_effect=RuntimeError())
        r._pattern_recognize=lambda message: {'intent':'technical_login','confidence':.5}
    q='不要查询账户余额，只解决401认证问题。'
    classified=asyncio.run(r.recognize(q))
    assert classified.classification_source == source
    route=make_router()._route_decision(request(classified,q))
    assert route.primary_agent.value=='technical' and not route.supporting_agents


def test_pure_cancel_reconciles_route_and_allows_new_authorization():
    from core.conversation_state import finish_memory_turn
    router=make_router()
    router._recent_tool_traces=[]
    router._execute=AsyncMock(side_effect=lambda req, role: orch.AgentResponse(role,'mock',True))
    prev=finish_memory_turn({'intent_tasks':{'active':['billing'],'context':['query'],'negated':[]},'entities':{}},1,'answered','查询余额')
    prev['memory_turn']=1
    for turn,q,expected in [(2,'不用继续查余额了。','general'),(3,'继续吧。','general'),(4,'现在可以了，帮我查一下模拟余额。','billing')]:
        classified=asyncio.run(rec(json.dumps({'intent':'billing','confidence':.9,'secondary_intents':[]})).recognize(q,state=prev))
        req=request(classified,q);req.conversation_state=prev
        result=asyncio.run(router.run(req))
        assert result.primary_agent.value==expected
        prev=finish_memory_turn(req.conversation_state,turn,'answered',q);prev['memory_turn']=turn
        assert 'context' not in prev['intent_tasks'] and 'negated' not in prev['intent_tasks']
        if turn == 2:
            stale = asyncio.run(rec(json.dumps({'intent':'query','confidence':.9,'secondary_intents':['billing']})).recognize(
                '换个问题，哪些模型支持图片输入？',state=prev))
            req = request(stale,'换个问题，哪些模型支持图片输入？');req.conversation_state=prev
            out=asyncio.run(router.run(req))
            assert out.primary_agent.value=='general' and not out.supporting_agents
    assert sorted(row['response_status'] for row in prev['event_states'].values()) == ['answered','cancelled']


def test_valid_memory_patch_survives_core_schema_failure():
    r=rec(json.dumps({'intent':'nonexistent','confidence':.8,'secondary_intents':[],
                      'profile_patch':{'answer_style':'concise'}}))
    classified=asyncio.run(r.recognize('以后回答尽量简洁。'))
    assert classified.fallback and classified.profile_patch == {'answer_style':'concise'}
