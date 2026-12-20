import asyncio
import copy
from types import SimpleNamespace
import pytest
from agents.agent_orchestrator import GeneralAgent, Request, AgentCallError
from agents.tools import make_tool


def exercise(monkeypatch, steps, handler=None):
    calls=[]; executions=[]
    async def create(client,**kwargs):
        calls.append(copy.deepcopy(kwargs))
        content=steps[len(calls)-1]
        return SimpleNamespace(content=content,stop_reason='end_turn',usage=SimpleNamespace(input_tokens=10,output_tokens=2))
    monkeypatch.setattr('agents.agent_orchestrator.create_message',create)
    agent=GeneralAgent(client=SimpleNamespace(),model='mock')
    def tool(req,args):
        executions.append(args)
        return handler(args,len(executions)) if handler else {'success':True,'value':args}
    agent.set_shared_tools({'read':make_tool('read','read',{'x':{'type':'integer'}},tool,read_only=True)})
    # Tests isolate the loop from role-specific tool selection.
    monkeypatch.setattr(agent,'get_tools',lambda:agent._shared_tools)
    try:result=asyncio.run(agent._call_llm(Request(message='test',user_id='u',conv_id='c')))
    except AgentCallError as ex:result=ex
    return result,calls,executions


def use(i,x=1):return [{'type':'tool_use','id':str(i),'name':'read','input':{'x':x}}]
def answer(text='done'):return [{'type':'text','text':text}]


def test_final_tool_is_blocked_and_duplicate_reused(monkeypatch):
    result,calls,executions=exercise(monkeypatch,[use(1),use(2),use(3)])
    assert len(calls)==3 and len(executions)==1 and isinstance(result,AgentCallError)
    assert 'tools' not in calls[-1]
    assert result.tool_traces[-1]['termination_reason']=='final_only_tool_violation'


@pytest.mark.parametrize('steps,expected',[
    ([answer()],0),([use(1),answer()],1),([use(1),use(2,2),answer()],2),
    ([use(1),use(2),answer()],1),([use(1),use(2,2),answer('需要补充信息')],2)])
def test_normal_paths(monkeypatch,steps,expected):
    result,calls,executions=exercise(monkeypatch,steps)
    assert not isinstance(result,AgentCallError)
    assert len(executions)==expected
    assert result.tool_traces[-1]['model_requests']==len(steps)


def test_failed_tool_can_retry(monkeypatch):
    result,_,executions=exercise(monkeypatch,[use(1),use(2),answer()],
        lambda args,n:{'success':n>1})
    assert len(executions)==2 and result.tool_traces[-1]['duplicate_reuses']==0


def test_reused_result_keeps_current_tool_use_id(monkeypatch):
    result,calls,_=exercise(monkeypatch,[use('first'),use('second'),answer()])
    feedback=calls[-1]['messages'][-1]['content'][0]
    assert feedback['tool_use_id']=='second' and 'execution_feedback' in feedback['content']
    assert result.tool_traces[-1]['duplicate_reuses']==1


def test_configured_one_request_is_final_only(monkeypatch):
    monkeypatch.setenv('MODELDESK_AGENT_MAX_MODEL_REQUESTS','1')
    result,calls,executions=exercise(monkeypatch,[answer('证据不足，请补充错误信息')])
    assert 'tools' not in calls[0] and not executions
    assert result.tool_traces[-1]['final_only']
