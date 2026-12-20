import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from core import deadline as d
from core.llm_utils import create_message
from agents.agent_orchestrator import AgentOrchestrator, AgentResponse, AgentType, Request, RoutingDecision, ResponseComposer
from tooling.agent_tool_guard import AgentToolGuard


def test_expired_budget_never_evaluates_model_or_tool_factory():
    async def run():
        clock=[1.];budget=d.Deadline(2.,clock=lambda:clock[0]);token=d._current.set(budget)
        try:
            assert budget.remaining()==1
            clock[0]=3.;factory=AsyncMock()
            with pytest.raises(d.RequestBudgetExceeded):await d.wait(factory,10,'model')
            factory.assert_not_called();assert budget.stages==['model']
            guard=AgentToolGuard();spec=SimpleNamespace(name='read',handler=factory)
            assert (await guard.execute(spec,None,{}))['failure_type']=='request_budget_exhausted'
            assert guard.states['read']['breaker'].fail_count==0
            factory.assert_not_called()
        finally:d._current.reset(token)
    asyncio.run(run())


def test_normal_call_and_parallel_shared_deadline():
    async def run():
        client=SimpleNamespace(base_url='',messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(usage=None))))
        async with d.request_budget(1,reserve=0) as budget:
            async def branch():
                assert d.current() is budget
                return await create_message(client,stage='normal',model='mock',messages=[])
            await asyncio.gather(branch(),branch())
            assert client.messages.create.await_count==2
    asyncio.run(run())


def test_tool_budget_is_not_service_failure_and_pending_rag_is_rejected():
    async def run():
        gate=asyncio.Event();calls=[]
        async def handler(*args):calls.append(1);await gate.wait();return {'success':True}
        guard=AgentToolGuard();spec=SimpleNamespace(name='search_knowledge_base',handler=handler)
        # Keep the same 30ms work budget, without a 20ms cleanup race on Windows.
        async with d.request_budget(1,reserve=.97):
            result=await guard.execute(spec,None,{},timeout=2)
            assert result['failure_type']=='request_budget_exhausted'
        assert guard.states[spec.name]['breaker'].fail_count==0
        assert (await guard.execute(spec,None,{}))['failure_type']=='execution_busy'
        assert len(calls)==1
        gate.set();await asyncio.sleep(.001)
        assert (await guard.execute(spec,None,{}))['success']
    asyncio.run(run())


def test_own_tool_timeout_still_counts_failure():
    async def run():
        gate=asyncio.Event()
        async def handler(*args):await gate.wait()
        guard=AgentToolGuard();spec=SimpleNamespace(name='slow',handler=handler)
        async with d.request_budget(1,reserve=0):
            result=await guard.execute(spec,None,{},timeout=.005)
            assert result['failure_type']=='timeout'
        assert guard.states['slow']['breaker'].fail_count==1
        gate.set();await asyncio.sleep(.001)
    asyncio.run(run())


def test_originating_shared_job_budget_is_not_callers_budget():
    async def run():
        async def handler(*args):raise d.RequestBudgetExceeded('originating job expired')
        guard=AgentToolGuard();spec=SimpleNamespace(name='search_knowledge_base',handler=handler)
        async with d.request_budget(1,reserve=0):
            result=await guard.execute(spec,None,{})
            assert not d.exhausted()
        assert result['failure_type']=='shared_execution_budget_exhausted'
        assert guard.states[spec.name]['breaker'].fail_count==0
    asyncio.run(run())


def test_composer_budget_exhausted_keeps_results_without_model():
    async def run():
        client=SimpleNamespace(base_url='',messages=SimpleNamespace(create=AsyncMock()))
        token=d._current.set(d.Deadline(0))
        try:
            result=await ResponseComposer(client,'mock').compose_result(Request('x','demo-account','c'),[
                AgentResponse(AgentType.TECHNICAL,'TECH_FACTS',True),AgentResponse(AgentType.BILLING,'BILL_FACTS',True)])
            assert 'TECH_FACTS' in result.content and 'BILL_FACTS' in result.content and result.status=='partial'
            client.messages.create.assert_not_called()
        finally:d._current.reset(token)
    asyncio.run(run())


def test_parallel_partial_timeout_does_not_discard_finished_agent():
    async def run():
        router=AgentOrchestrator.__new__(AgentOrchestrator)
        async def execute(req,role):
            if role==AgentType.TECHNICAL:return AgentResponse(role,'AVAILABLE_FACTS',True)
            try:await d.wait(lambda:asyncio.sleep(1),10,'agent.billing')
            except d.RequestBudgetExceeded:return AgentResponse(role,'budget exhausted',False,error_code='request_budget_exhausted')
        router._execute=execute
        client=SimpleNamespace(base_url='',messages=SimpleNamespace(create=AsyncMock()))
        router._composer=ResponseComposer(client,'mock')
        recorded=[];router._record_tool_trace=lambda result,req:recorded.append(d.metadata())
        async with d.request_budget(1,reserve=.97):
            result=await router.run_parallel(Request('x','demo-account','c'),RoutingDecision(AgentType.TECHNICAL,[AgentType.BILLING]))
        assert result.status=='partial' and 'AVAILABLE_FACTS' in result.response
        assert recorded[0]['exhausted']
        client.messages.create.assert_not_called()
    asyncio.run(run())


def test_rag_thread_capacity_survives_waiter_cancellation_and_loop_is_responsive():
    from tooling.hybrid_retrieval import HybridRetriever,RetrievalBusy
    async def run():
        retriever=HybridRetriever.__new__(HybridRetriever);retriever.max_inflight=1
        entered=threading.Event();release=threading.Event()
        def work():entered.set();release.wait(2);return 'ok'
        job=asyncio.create_task(retriever._run_sync(work))
        assert await asyncio.to_thread(entered.wait,1)
        heartbeat=[]
        await asyncio.sleep(.001);heartbeat.append(1)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):await job
        assert retriever._sync_pending==1
        with pytest.raises(RetrievalBusy):await retriever._run_sync(lambda:None)
        release.set()
        for _ in range(100):
            if retriever._sync_pending==0:break
            await asyncio.sleep(.001)
        assert retriever._sync_pending==0 and heartbeat
        def fail():raise ValueError('mock')
        with pytest.raises(ValueError):await retriever._run_sync(fail)
        await asyncio.sleep(0)
        assert await retriever._run_sync(lambda:'recovered')=='recovered'
    asyncio.run(run())


def test_mcp_sync_thread_remains_owned_after_cancellation():
    from tooling.tool_manager import MCPToolManager,ToolExecutionBusy
    async def run():
        manager=MCPToolManager.__new__(MCPToolManager)
        entered=threading.Event();release=threading.Event()
        def handler(*args):entered.set();release.wait(2);return 'ok'
        spec=SimpleNamespace(name='sync',handler=handler)
        job=asyncio.create_task(manager._run_handler(spec,{},None))
        assert await asyncio.to_thread(entered.wait,1)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):await job
        with pytest.raises(ToolExecutionBusy):await manager._run_handler(spec,{},None)
        release.set()
        for _ in range(100):
            if not manager._thread_jobs:break
            await asyncio.sleep(.001)
        assert not manager._thread_jobs
    asyncio.run(run())


def test_business_contracts_are_loaded_and_data_remains_simulated():
    from core.skill_loader import SkillManager
    from agents.modeldesk_tools import get_account_status
    manager=SkillManager(str(Path(__file__).resolve().parents[1]/'skills'));manager.load()
    assert 'x-api-key' in manager.prompt_for('API 401','technical')
    assert 'GET /api/v1/credits' in manager.prompt_for('Credits','billing')
    assert '不断言其状态' in manager.prompt_for('开始','general')
    result=get_account_status(None,{'account_id':'demo-account'})
    assert result['is_simulated'] and result['balance_scope']=='simulated_account_credits'
    assert result['key_budget']['scope']=='simulated_key_spend_cap'


def test_composer_prompt_preserves_conditions_and_does_not_invent():
    async def run():
        client=SimpleNamespace(base_url='',messages=SimpleNamespace(create=AsyncMock(return_value=
            SimpleNamespace(content=[{'type':'text','text':'combined'}],stop_reason='end_turn'))))
        await ResponseComposer(client,'mock').compose_result(Request('x','demo-account','c'),[
            AgentResponse(AgentType.TECHNICAL,'conditional',True),AgentResponse(AgentType.BILLING,'25 simulated',True)])
        prompt=client.messages.create.call_args.kwargs['messages'][0]['content']
        assert '不能新增平台事实' in prompt and '适用条件与不确定性' in prompt
    asyncio.run(run())


def test_mcp_budget_does_not_count_as_service_failure_or_stick_half_open():
    from tooling.tool_manager import MCPToolManager,Tool,CircuitBreaker,CircuitState
    async def run():
        gate=asyncio.Event()
        async def handler(*args):await gate.wait()
        manager=MCPToolManager(api_key='test')
        tool=Tool('slow','',handler,{},timeout_s=1)
        tool.breaker=CircuitBreaker(failure_threshold=1,recovery_s=0)
        tool.breaker.record_failure();manager.register(tool)
        async with d.request_budget(1,reserve=.97):
            result=await manager.call('slow',{})
        assert result.error=='request_budget_exhausted'
        assert tool.breaker.fail_count==1 and tool.breaker.state==CircuitState.OPEN
        assert tool.stats.failed==0
    asyncio.run(run())
