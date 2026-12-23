import asyncio
import copy
from types import SimpleNamespace
import pytest
from agents.agent_orchestrator import GeneralAgent, Request, AgentCallError
from agents.tools import make_tool


def exercise(monkeypatch, steps, handler=None, question='test'):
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
    try:result=asyncio.run(agent._call_llm(Request(message=question,user_id='u',conv_id='c')))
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


@pytest.mark.parametrize('question,content,invalid', [
    ('我之前遇到过哪些API错误？', '先试一下\n<｜｜DSML｜｜invoke name="read_memory">', True),
    ('历史问题', '<tool_call>{"name":"read_memory"}</tool_call>', True),
    ('历史问题', '```xml\n<||DSML||tool_calls>\n</||DSML||tool_calls>\n```', True),
    ('历史问题', '遇到过401和429。', False),
    ('如何处理401？', '```python\nprint("<tool_call>")\n```', False),
    ('请展示DSML工具调用协议示例', '<｜｜DSML｜｜tool_calls>\n</｜｜DSML｜｜tool_calls>', False),
    ('请给出 tool call 原始格式示例', '```xml\n<tool_call>示例</tool_call>\n```', False),
    ('请解释工具返回的文本', '例如：\n```xml\n<tool_call>示例</tool_call>\n```', False),
])
def test_final_text_protocol_validation(monkeypatch, question, content, invalid):
    result, calls, executions = exercise(monkeypatch, [answer(content)], question=question)
    assert len(calls) == 1 and not executions
    if invalid:
        assert isinstance(result, AgentCallError)
        assert result.error_code == 'invalid_agent_output'
        assert result.tool_traces[-1]['termination_reason'] == 'invalid_final_output'
        assert content not in str(result)
    else:
        assert result.content == content


def test_composer_invalid_protocol_uses_existing_answers(monkeypatch):
    from agents.agent_orchestrator import AgentResponse, AgentType, ResponseComposer

    async def create(client, **kwargs):
        return SimpleNamespace(content=answer('<||DSML||tool_calls>'), stop_reason='end_turn')

    monkeypatch.setattr('agents.agent_orchestrator.create_message', create)
    composer = ResponseComposer(SimpleNamespace(), 'mock')
    result = asyncio.run(composer.compose_result(Request('历史问题', 'u', 'c'), [
        AgentResponse(AgentType.GENERAL, '401认证错误', True),
        AgentResponse(AgentType.TECHNICAL, '429限流错误', True),
    ]))
    assert result.status == 'partial'
    assert '401' in result.content and '429' in result.content and 'DSML' not in result.content
