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
    router=orch.AgentOrchestrator.__new__(orch.AgentOrchestrator)
    router._pool={cls.agent_type:[cls(SimpleNamespace(), "mock")] for cls in
                  (orch.GeneralAgent,orch.TechnicalAgent,orch.BillingAgent,orch.EscalationAgent)}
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


@pytest.mark.parametrize('raw', ['{', '{}', json.dumps(data(negated=['billing'])), TimeoutError(), RuntimeError()])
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
