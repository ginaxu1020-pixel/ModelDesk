import asyncio
from types import SimpleNamespace
from tooling.agent_tool_guard import AgentToolGuard


def test_recovery_business_and_single_probe(monkeypatch):
    clock=[0.0]
    monkeypatch.setattr('tooling.tool_manager.time.monotonic',lambda:clock[0])
    count=[0]
    async def handler(req,args):
        count[0]+=1
        if args.get('fail'):raise ConnectionError()
        if args.get('parameter'):raise ValueError()
        return {'success':True}
    spec=SimpleNamespace(name='test',handler=handler)
    async def run():
        g=AgentToolGuard()
        assert (await g.execute(spec,None,{'parameter':True}))['failure_type']=='parameter'
        for _ in range(5):await g.execute(spec,None,{'fail':True})
        before=count[0]
        assert (await g.execute(spec,None,{}))['failure_type']=='circuit_open'
        assert count[0]==before
        clock[0]=61
        assert (await g.execute(spec,None,{}))['success']
        assert g.states['test']['breaker'].state.value=='closed'
    asyncio.run(run())


def test_timeout_does_not_accumulate_work():
    async def run():
        gate=asyncio.Event(); calls=[]
        async def handler(req,args):
            calls.append(1);await gate.wait();return {'success':True}
        g=AgentToolGuard();s=SimpleNamespace(name='slow',handler=handler)
        assert (await g.execute(s,None,{},timeout=.01))['timeout']
        assert (await g.execute(s,None,{}))['failure_type']=='execution_busy'
        assert len(calls)==1
        gate.set();await asyncio.sleep(0);await asyncio.sleep(0)
    asyncio.run(run())


def test_read_memory_guard_failure_has_no_verified_match():
    async def run():
        async def handler(req, args):
            raise ConnectionError("offline backend failure")
        result = await AgentToolGuard().execute(SimpleNamespace(name='read_memory', handler=handler), None, {})
        assert not result['success'] and not result['matched'] and not result['results']
        assert result['retrieval_status'] == 'failed' and result['deduplicated_count'] == 0
        assert result['degraded'] and result['failure_type'] == 'connection'
    asyncio.run(run())
