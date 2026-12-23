"""Offline observation tests; Redis is an in-memory protocol fake, all models mocked."""
import asyncio
import copy
import json
import importlib.util
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import time

import fakeredis.aioredis
import pytest

from core import memory_trace as mt
from core import evidence_trace
from core.concurrency import KeyedLocks, MemoryMaintenanceWorker
from core.conversation_state import merge_state
from core.intent_recognizer import IntentRecognizer, IntentCategory, IntentResult, UrgencyLevel
from agents.agent_orchestrator import GeneralAgent, TechnicalAgent, BillingAgent, ResponseComposer, AgentResponse, AgentType, Request, OrchestratorResult
from agents.tools import make_tool
from core.skill_loader import Skill, SkillManager
import memory.conversation_memory as memory


@pytest.fixture
def observed(monkeypatch, tmp_path):
    monkeypatch.setattr(mt, 'DIRECTORY', tmp_path)
    monkeypatch.setattr(evidence_trace, 'DIRECTORY', tmp_path / 'evidence')
    monkeypatch.setenv('MODELDESK_EVIDENCE_TRACE', 'true')
    monkeypatch.setenv('MODELDESK_MEMORY_TRACE', 'true')
    return tmp_path


def events(record, name):
    return [e for e in record.events if e['event'] == name]


def rows(count):
    return [memory.Message(memory.MsgRole.USER if i % 2 == 0 else memory.MsgRole.ASSISTANT,
                           f'历史消息 {i}', datetime(2026, 1, 1)+timedelta(seconds=i),
                           {'request_id': f'old-private-{i//2}', 'turn': i//2+1})
            for i in range(count)]


def raw_rows(count):
    return [json.dumps({'role': r.role.value, 'content': r.content, 'ts': r.timestamp.isoformat(),
                        'metadata': r.metadata}) for r in rows(count)]


class Client:
    base_url = 'http://mock.invalid'

    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []
        self.messages = SimpleNamespace(create=self.create)

    def with_options(self, **kwargs):
        return self

    async def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        content = answer if isinstance(answer, list) else [{'type': 'text', 'text': answer}]
        return SimpleNamespace(content=content, stop_reason='end_turn',
                               usage=SimpleNamespace(input_tokens=30, output_tokens=8))


def manager():
    from test_memory_v2 import FakeCollection
    m = memory.MemoryManager.__new__(memory.MemoryManager)
    m._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    m._migrate_legacy_keys = AsyncMock()
    m._episodic = FakeCollection()
    m._profile = FakeCollection()
    m._profile.upsert(ids=['user_profile:demo-account'], documents=['{"response_language":"中文"}'],
                      metadatas=[{"user_id":"demo-account","expires_at":time.time()+86400,"accessed_at":time.time()}])
    m._model = 'mock'
    m._query_episodic = AsyncMock(return_value={})
    return m


def test_actual_memory_read_selection_and_exact_model_calls(observed, monkeypatch):
    async def run(flag):
        monkeypatch.setenv('MODELDESK_MEMORY_TRACE', flag)
        m = manager()
        key = m._wm_key('demo-account', 'private-conv')
        await m._redis.lpush(key, *raw_rows(24))
        await m._redis.set(m._summary_key('demo-account', 'private-conv'), '历史摘要')
        from test_memory_v2 import event
        await m._store_episodic('demo-account', 'private-conv', [event(1, '测试记忆1'), event(2, '测试记忆2')], {})
        m._query_episodic = AsyncMock(side_effect=m._episodic.query)
        agent_client = Client([[{'type': 'tool_use', 'id': 'tool-1', 'name': 'read', 'input': {'q': 'test'}}], '完成'])
        agent = GeneralAgent(agent_client, 'mock')
        skill = SkillManager('.')
        skill._skills = [Skill('demo-skill', 'desc', '补充规则', 'test.md', agents=['general'])]
        agent._skill_manager = skill
        tool = make_tool('read', 'test', {'q': {'type': 'string'}}, lambda *_: {'success': True, 'value': '工具证据'})
        agent.get_tools = lambda: {'read': tool}
        intent_client = Client(['{"intent":"query","confidence":0.9,"secondary_intents":[],"context_intents":[],"negated_intents":[]}'])
        recognizer = IntentRecognizer.__new__(IntentRecognizer)
        recognizer.client, recognizer.model = intent_client, 'mock'
        async with mt.request('demo-account', 'private-client', 'private-conv') as record:
            ctx = await m.get_context('demo-account', 'private-conv', '测试问题')
            history = [{'role': r.role.value, 'content': r.content} for r in ctx.initial_messages()]
            await recognizer._structured_classify('测试问题', history)
            result = await agent._call_llm(Request('测试问题', 'demo-account', 'private-conv', context=ctx.to_prompt_text()))
            assert result.content == '完成'
        assert m._query_episodic.await_count == 1
        await m._redis.aclose()
        return record, intent_client.calls, agent_client.calls

    off, intent_off, agent_off = asyncio.run(run('false'))
    assert off is None and not list(observed.glob('*.json'))
    record, intent_on, agent_on = asyncio.run(run('true'))
    assert intent_on == intent_off and agent_on == agent_off
    read = events(record, 'memory_read')[0]
    assert read['working']['read_count'] == 24 and read['working']['total_count'] == 24
    assert read['working']['rows'][0]['content'] == '历史消息 0'
    assert read['summary']['exists'] and read['profile']['response_language'] == '中文'
    search = events(record, 'episodic_search')[0]
    assert search['selected_count'] == 2
    calls = events(record, 'model_input')
    assert len(calls) == 3
    intent_parts = [p for p in calls[0]['sources'] if p['source'] == 'working_history']
    assert len(intent_parts) == 11 and {i for p in intent_parts for i in p['indices']} == set(range(17, 25))
    agent_parts = {p['source']: p for p in calls[1]['sources']}
    assert agent_parts['working_history']['indices'] == list(range(17, 25))
    assert agent_parts['episodic']['ranks'] == [1, 2]
    assert agent_parts['skill']['name'] == 'demo-skill' and 'profile' in agent_parts
    assert any(p['source'] == 'tool_result' and '工具证据' in p['value'] for p in calls[2]['sources'])
    stored = (observed / (record.record_id+'.json')).read_text(encoding='utf-8')
    assert 'private-conv' not in stored and 'old-private-' not in stored


def test_empty_and_commit_after_transaction_only(observed):
    async def run():
        m = manager()
        m._profile.rows.clear()
        async with mt.request('demo-account', 'old-client', 'conv') as r:
            ctx = await m.get_context('demo-account', 'conv')
            assert '"working_turn_count": 0' in ctx.to_prompt_text()
            assert events(r, 'memory_read')[0]['working']['read_count'] == 0
            assert events(r, 'episodic_search')[0]['status'] == 'not_called_empty_query'
            state = merge_state({}, {'error_code': ['429']}, 'technical', '429', r.request_id)
            state['intent_tasks'] = {'active': ['rate_limit', 'billing'], 'negated': []}
            await m.commit_turn('demo-account','conv','old-client','first',{'status':'success','response':'reply',
                'request_id':r.request_id}, {'event':'test'}, state=state)
            assert events(r, 'memory_commit')[-1]['status'] == 'committed'
            assert len(await m._get_working_memory('demo-account', 'conv')) == 2
        async with mt.request('demo-account','next-client','conv') as r2:
            ctx = await m.get_context('demo-account','conv')
            state = merge_state(ctx.state, {}, 'technical', '取消余额', r2.request_id)
            state['intent_tasks'] = {'active':['rate_limit'], 'negated':['billing']}
            await m.commit_turn('demo-account','conv','next-client','取消余额',
                {'status':'success','response':'已取消'}, state=state)
            commit = events(r2, 'memory_commit')[0]
            assert commit['state_before']['intent_tasks']['active'] == ['rate_limit','billing']
            assert commit['state_after']['intent_tasks']['negated'] == ['billing']
            assert commit['entity_diff']['inherited'] == ['error_code']
            assert [v['role'] for v in commit['new_messages']] == ['user','assistant']
            @asynccontextmanager
            async def failing_pipeline(**kwargs):
                fake = Mock()
                fake.execute = AsyncMock(side_effect=RuntimeError('write failed'))
                yield fake
            m._redis.pipeline = failing_pipeline
            with pytest.raises(RuntimeError):
                await m.commit_turn('demo-account','conv','bad','x',{'status':'success','response':'y'})
            assert events(r2,'memory_commit')[-1]['status'] == 'failed'
            assert events(r2,'memory_commit')[-1]['receipt_committed'] is None
        await m._redis.aclose()
    asyncio.run(run())


def test_background_single_archive_and_profile_patch_trace(observed, monkeypatch):
    @asynccontextmanager
    async def lease(*args, **kwargs):
        yield
    monkeypatch.setattr(memory, 'redis_lease', lease)
    async def run():
        m = manager()
        archive = {"rolling_summary":"合并摘要","episode_updates":[{
            "topic":"API事件","problem":"API故障","solution":"建议","entities":["API"],
            "response_status":"answered","user_feedback":None,"source_turns":["1"]}]}
        m._client = Client([json.dumps(archive)])
        uid, cid = 'demo-account', 'conv'
        async with mt.request(uid, 'one', cid) as parent:
            job = mt.background_job()
        with mt.background_scope(job):
            await m._compress(uid, cid)
            assert events(job, 'compression')[-1]['reason'] == 'below_threshold'
            await m._redis.lpush(m._wm_key(uid,cid), *raw_rows(16))
            await m._redis.set(m._summary_key(uid,cid), '原摘要')
            await m._compress(uid,cid)
            assert events(job,'compression')[-1]['status'] == 'success'
            assert events(job,'compression')[-1]['retained_count'] == 8
            assert events(job,'compression')[-1]['new_summary'] == '合并摘要'
            assert events(job,'episodic_write')[-1]['status'] == 'success'
            await m.apply_profile_patch(uid, {"answer_style": "concise"}, 1)
            assert events(job,'profile_update')[-1]['status'] == 'success'
            await m.apply_profile_patch(uid, {"answer_style": "concise"}, 2)
            assert events(job,'profile_update')[-1]['reason'] == 'same_value'
            assert len(m._client.calls) == 1 and len(events(job,'model_usage')) == 1
            await m.apply_profile_patch(uid, {"code_language": "Python"}, 3)
            assert events(job,'profile_update')[-1]['status'] == 'success'
            mt.job_status(job,'complete')
        assert (observed / (parent.record_id+'.background.json')).exists()
        await m._redis.aclose()
    asyncio.run(run())


def test_background_pending_coalesced_failure_and_isolation(observed):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        async def maintain(uid, cid):
            mt.emit('observed_snapshot', content=cid)
            if cid == 'first':
                entered.set()
                await release.wait()
            else:
                raise RuntimeError('mock')
        updater = MemoryMaintenanceWorker(SimpleNamespace(maintain=maintain), workers=1)
        updater.start()
        async def submit(cid, suffix=''):
            async with mt.request('demo-account', cid+'-client'+suffix, cid) as r:
                updater.submit('demo-account', cid)
            return r
        first = await submit('first')
        await entered.wait()
        old = await submit('later', 'old')
        later = await submit('later', 'new')
        def background(r):
            return json.loads((observed / (r.record_id+'.background.json')).read_text(encoding='utf8'))
        assert background(first)['status'] == 'running'
        assert background(old)['status'] == 'skipped'
        assert background(later)['status'] == 'submitted'
        release.set()
        await asyncio.wait_for(updater._queue.join(), 1)
        assert background(first)['status'] == 'complete'
        assert background(later)['status'] == 'failed'
        assert background(first)['job_ref'] != background(later)['job_ref']
        assert background(first)['record_id'] == first.record_id
        await updater.close()
    asyncio.run(run())


def test_controlled_scope_and_redaction(observed, monkeypatch):
    async def run():
        async with mt.request('real-user','x','y') as r:
            assert r is None
        async with mt.request('demo-account','private-client','private-conv') as r:
            mt.emit('sample', content='API Key: sk-fake-secret-value  Authorization: Bearer token-12345',
                    state={'sources': {'error_code': 'old-private-client'}})
        text = (observed / (r.record_id+'.json')).read_text(encoding='utf8')
        for forbidden in ('fake-secret-value', 'token-12345', 'old-private-client', 'private-conv'):
            assert forbidden not in text
    asyncio.run(run())


def test_two_roles_legacy_classification_and_composer_boundaries(observed):
    async def run():
        async with mt.request('demo-account','client','conv') as record:
            ctx = memory.MemoryContext(rows(10), ['记忆甲'], {'preferences':['Python']}, '摘要')
            mt.read_snapshot(ctx, 20, True)
            intent = IntentRecognizer.__new__(IntentRecognizer)
            intent.client = Client(['{"intent":"billing","confidence":0.9,"reasoning":"mock"}'])
            intent.model = 'mock'
            await intent._llm_recognize('费用和429', [{'role':m.role.value,'content':m.content} for m in rows(10)[-5:]])
            req = Request('费用和429','demo-account','conv', context=ctx.to_prompt_text())
            one, two = TechnicalAgent(Client(['技术答案']),'mock'), BillingAgent(Client(['费用答案']),'mock')
            manager = SkillManager('.')
            manager._skills = [Skill('technical-skill','desc','技术','test',agents=['technical']),
                               Skill('billing-skill','desc','费用','test',agents=['billing'])]
            one._skill_manager = two._skill_manager = manager
            first, second = await asyncio.gather(one._call_llm(req), two._call_llm(req))
            composer = ResponseComposer(Client(['合并答案']),'mock')
            await composer.compose_result(req, [AgentResponse(AgentType.TECHNICAL,first.content,True),
                                                AgentResponse(AgentType.BILLING,second.content,True)])
        calls = {c['stage']:c for c in events(record,'model_input')}
        history = lambda stage: [p['indices'] for p in calls[stage]['sources'] if p['source']=='working_history']
        assert history('intent') == [[8],[9],[10]]
        assert history('agent.technical') == history('agent.billing') == [list(range(3,11))]
        assert {p['name'] for p in calls['agent.technical']['sources'] if p['source']=='skill'} == {'technical-skill'}
        assert {p['name'] for p in calls['agent.billing']['sources'] if p['source']=='skill'} == {'billing-skill'}
        assert {p['value'] for p in calls['composer']['sources'] if p['source']=='agent_answer'} == {'技术答案','费用答案'}
        assert not history('composer')
    asyncio.run(run())


def test_chat_http_request_id_and_background_association(observed, monkeypatch):
    """Mock startup-only MCP mount and dotenv; use actual ASGI chat handler and fake Redis."""
    import dotenv
    import httpx
    from fastapi import FastAPI
    from pathlib import Path
    monkeypatch.setattr(dotenv,'load_dotenv',Mock(return_value=False))
    monkeypatch.setitem(sys.modules,'tooling.mcp_server',SimpleNamespace(http_app=FastAPI(), server=Mock()))
    monkeypatch.setenv('MODELDESK_ENV','development')
    monkeypatch.delenv('MODELDESK_API_TOKENS',raising=False)
    spec = importlib.util.spec_from_file_location('memory_trace_api_mock',Path(__file__).resolve().parents[1]/'api/main.py')
    api = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,spec.name,api)
    spec.loader.exec_module(api)
    @asynccontextmanager
    async def lease(*args, **kwargs):
        yield
    monkeypatch.setattr(memory,'redis_lease',lease)

    async def run():
        m = manager()
        m._request_locks = KeyedLocks()
        m.maintain = AsyncMock()
        updater = MemoryMaintenanceWorker(m,workers=1)
        updater.start()
        intent = IntentResult(IntentCategory.QUERY,.9,UrgencyLevel.LOW,'query',{},'mock',0)
        async def orchestrate(req):
            req.conversation_state = {'domain':'query','entities':{},'intent_tasks':{'active':['query']}}
            return OrchestratorResult(req.request_id,'完成',AgentType.GENERAL,IntentCategory.QUERY)
        orch = SimpleNamespace(recognize_intent=AsyncMock(return_value=intent), run=AsyncMock(side_effect=orchestrate),
                               get_tool_trace=Mock(return_value={'mock':True}))
        api._memory, api._orchestrator, api._memory_maintenance_worker = m, orch, updater
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),base_url='http://mock') as client:
            for i in range(2):
                data = {'message':f'第{i}轮','user_id':'demo-account','conv_id':'mock-session',
                        'client_request_id':f'client-{i}'}
                reply = await client.post('/chat',json=data)
                assert reply.status_code == 200, reply.text
                rid = mt.ref(reply.json()['request_id'])
                doc = json.loads((observed/(rid+'.json')).read_text(encoding='utf8'))
                assert doc['origin_client_ref'] == mt.ref(data['client_request_id'])
                assert next(e for e in doc['events'] if e['event']=='memory_read')['working']['read_count'] == i*2
                assert next(e for e in doc['events'] if e['event']=='memory_commit')['trace_committed']
                await asyncio.wait_for(updater._queue.join(),1)
                background = json.loads((observed/(rid+'.background.json')).read_text(encoding='utf-8'))
                assert background['job_ref'] == next(e['job_ref'] for e in doc['events'] if e['event']=='background_link')
                assert background['status'] == 'complete'
        await updater.close()
        await m._redis.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("value,expected", [("", 0), ("abcde", 2), ("汉字A", 3), ("😀😀😀😀", 1), ("中A😀", 2)])
def test_memory_budget_and_observation_share_estimator(value, expected):
    from memory.records import estimate, stats
    assert mt.stats is stats
    assert estimate(value) == expected
    assert mt.stats(value) == {"chars": len(value), "estimated_tokens": expected}
