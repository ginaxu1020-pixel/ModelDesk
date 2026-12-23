"""Fixed intent/Mock regression tests, never intent recognition accuracy tests."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from scripts.audit_role_alignment import setup
from agents.agent_orchestrator import (Request, IntentCategory, AgentType, SUPPORT_BOUNDARY,
    ResponseComposer, AgentResponse)
from agents.modeldesk_tools import account_tools
from core.conversation_state import merge_state
from core.skill_loader import SkillManager


def test_bom_frontmatter_keeps_role_and_keyword_filters(tmp_path):
    path = tmp_path / 'SKILL.md'
    path.write_text('---\nname: test\nagents: technical\nkeywords: SDK\nenabled: true\n---\nbody', encoding='utf-8-sig')
    manager = SkillManager(str(tmp_path))
    loaded = manager.load()
    assert loaded[0].agents == ['technical'] and loaded[0].keywords == ['SDK']
    assert manager.prompt_for('SDK', 'technical')
    assert not manager.prompt_for('SDK', 'billing')
    assert not manager.prompt_for('unmatched', 'technical')


@pytest.mark.parametrize('role,query', [
    ('general', '如何开始使用OpenRouter？'), ('general', 'Which models are supported?'),
    ('technical', 'Authorization Bearer请求头如何填写？'),
    ('technical', 'OpenAI SDK integration and streaming tool calling'),
    ('billing', '如何查看Token用量与Credits余额？'), ('billing', 'credits balance and key budget'),
])
def test_skill_role_isolation(role, query):
    skills, agents, _ = setup()
    own = skills.prompt_for(query, role)
    matches = [s for s in skills.skills if s.matches(query, role)]
    assert len(matches) == 1 and matches[0].agents == [role]
    assert own.count('### ') == 1
    for agent in agents[:3]:
        prompt = agent._build_system_prompt(Request(query, 'u', 'c'))
        assert prompt.count(SUPPORT_BOUNDARY) == 1
        assert prompt.count('[公共支持边界]') == 1
        # Other roles never receive this role's skill even if they match other terms.
        if agent.agent_type.value != role:
            assert matches[0].name not in prompt


def test_unmatched_retains_contracts_and_tool_scope():
    skills, agents, _ = setup()
    req = Request('xyzzy', 'u', 'c')
    for agent in agents[:3]:
        assert skills.prompt_for(req.message, agent.agent_type.value) == ''
        prompt = agent._build_system_prompt(req)
        assert agent.profile.mission in prompt
        assert all(step in prompt for step in agent.profile.workflow)
        # Archive-free evaluation harness has no MemoryManager; the formal chat
        # endpoint adds the optional shared read_memory tool.
        assert set(agent.profile.tool_scope) - {"read_memory"} == set(agent.get_tools())
        for stale in ('虚拟平台', '模拟知识库', 'demo-free', 'demo-pro', '订阅咨询', '查询模拟用量与方案'):
            assert stale not in prompt + agent._build_role_packet(req)


@pytest.mark.parametrize('query,intent,primary,support', [
    ('API为什么返回429？', 'TECHNICAL', 'technical', []),
    ('API error 429 rate limit', 'TECHNICAL', 'technical', []),
    ('账户还有余额为什么返回429？', 'TECHNICAL', 'technical', ['billing']),
    ('credits balance but API returns 429', 'TECHNICAL', 'technical', ['billing']),
    ('如何查询Credits余额？', 'BILLING', 'billing', []),
    ('如何查看Token用量？', 'BILLING', 'billing', []),
    ('模型选择影响窗口和费用吗？', 'QUERY', 'general', ['billing']),
    ('账户资料', 'ACCOUNT', 'general', []),
    ('账户安全', 'ACCOUNT_SECURITY', 'general', []),
    ('我要转人工', 'HUMAN_HANDOFF', 'escalation', []),
])
def test_fixed_intent_routing(query, intent, primary, support):
    _, _, router = setup()
    req = Request(query, 'u', 'c', intent=IntentCategory[intent])
    decision = router._route_decision(req)
    assert decision.primary_agent.value == primary
    assert [x.value for x in decision.supporting_agents] == support
    if query in ('API为什么返回429？', 'API error 429 rate limit'):
        assert router._domain_scores(req)[AgentType.BILLING] == 0


def test_demo_account_permission_and_schema():
    _, agents, _ = setup()
    general, technical, billing = agents[:3]
    assert 'get_account_status' in general.get_tools() and 'get_account_status' in billing.get_tools()
    assert 'get_account_status' not in technical.get_tools()
    assert 'get_subscription_info' not in billing.get_tools()
    req = Request('balance', 'real-user', 'c')
    for name in ('get_account_status', 'get_usage_statistics', 'get_rate_limit'):
        tool = account_tools()[name]
        billing._validate_tool_input(tool, {'account_id': 'demo-account'})
        result = tool.handler(req, {})
        assert result['account_id'] == 'demo-account' and result['is_simulated']
        assert result['source'] and result['as_of']
        with pytest.raises(ValueError):
            tool.handler(req, {'account_id': 'real-user'})
    assert json.loads(billing._build_role_packet(req))['verification_fields']['demo_account_id'] == 'demo-account'


def test_followup_preserves_existing_state_and_role_context(monkeypatch):
    _, agents, router = setup()
    old = {'domain': 'technical', 'entities': {'error_code': ['429']}, 'sources': {'error_code': 'old'}}
    state = merge_state(old, {}, 'technical', '那我应该怎么办？', 'new')
    req = Request('那我应该怎么办？', 'u', 'c', intent=IntentCategory.TECHNICAL,
        intent_group='technical', entities=state['entities'], context='上一轮API返回429', conversation_state=state)
    assert router._route_decision(req).primary_agent == AgentType.TECHNICAL
    packet = json.loads(agents[1]._build_role_packet(req))
    assert packet['diagnostic_fields']['error_codes'] == ['429']
    assert state['sources']['error_code'] == 'old'
    calls = []
    async def create(client, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=[{'type':'text','text':'请补充脱敏错误响应'}], stop_reason='end_turn')
    monkeypatch.setattr('agents.agent_orchestrator.create_message', create)
    asyncio.run(agents[1]._call_llm(req))
    assert '上一轮API返回429' in calls[0]['messages'][0]['content']
    assert calls[0]['messages'][-1]['content'] == '那我应该怎么办？'
    # This tests existing entity inheritance with supplied intent, not automatic intent carry-over.


def test_composer_uses_common_boundary_without_general_skill(monkeypatch):
    skills, _, _ = setup()
    captured = []
    async def create(client, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace(content=[{'type':'text','text':'合并结果'}], stop_reason='end_turn')
    monkeypatch.setattr('agents.agent_orchestrator.create_message', create)
    composer = ResponseComposer(SimpleNamespace(), 'mock', skills)
    responses = [AgentResponse(agent_type=at, content='test', success=True) for at in
                 (AgentType.GENERAL, AgentType.BILLING)]
    asyncio.run(composer.compose_result(Request('OpenRouter模型价格', 'u', 'c'), responses))
    prompt = captured[0]['messages'][0]['content']
    assert prompt.count(SUPPORT_BOUNDARY) == 1
    assert '[通用客服输出边界]' not in prompt
    assert all(s.name not in prompt for s in skills.skills)
