"""Offline, fixed-intent role snapshots. No clients, credentials or network calls."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.agent_orchestrator import (AgentOrchestrator, GeneralAgent, TechnicalAgent,
    BillingAgent, EscalationAgent, Request, IntentCategory, UrgencyLevel)
from agents.tools import build_shared_rag_tools
from core.skill_loader import SkillManager
from core.context_observation import tokenizer

CASES = [
    ('start', '如何开始使用OpenRouter？', 'QUERY'),
    ('models', '支持哪些模型？', 'QUERY'),
    ('auth', 'Authorization Bearer请求头如何填写？', 'TECHNICAL'),
    ('sdk', '如何通过OpenAI SDK接入？', 'TECHNICAL'),
    ('401', 'API为什么返回401？', 'TECHNICAL'),
    ('429', 'API为什么返回429？', 'TECHNICAL'),
    ('balance', '如何查询Credits余额？', 'BILLING'),
    ('usage', '如何查看Token用量？', 'BILLING'),
    ('mixed', '账户还有余额为什么返回429？', 'TECHNICAL'),
    ('model_cost', '模型选择影响窗口和费用吗？', 'QUERY'),
    ('followup', '那我应该怎么办？', 'TECHNICAL'),
    ('human', '我要转人工。', 'HUMAN_HANDOFF'),
    ('en_auth', 'How do I set the Authorization Bearer header?', 'TECHNICAL'),
    ('en_balance', 'How can I check my credits balance?', 'BILLING'),
    ('en_models', 'Which models are supported?', 'QUERY'),
    ('account', '账户资料在哪里查看？', 'ACCOUNT'),
    ('security', '账户安全如何保护？', 'ACCOUNT_SECURITY'),
    ('unmatched', 'xyzzy', 'OTHER'),
]

def setup():
    skills = SkillManager(str(ROOT / 'skills'))
    skills.load()
    agents = [cls(SimpleNamespace(), 'offline', skills) for cls in
              (GeneralAgent, TechnicalAgent, BillingAgent, EscalationAgent)]
    for agent in agents:
        agent.set_shared_tools(build_shared_rag_tools(SimpleNamespace()))
    router = AgentOrchestrator.__new__(AgentOrchestrator)
    router._pool = {a.agent_type: [a] for a in agents}
    return skills, agents, router

def snapshot():
    skills, agents, router = setup()
    encode = lambda text: len(tokenizer().encode(text, add_special_tokens=False))
    rows = []
    for case_id, query, intent in CASES:
        entities = {'error_code': [case_id]} if case_id in ('401', '429') else {}
        if case_id in ('mixed', 'followup'):
            entities = {'error_code': ['429']}
        req = Request(query, 'demo-account', 'offline', intent=IntentCategory[intent],
                      entities=entities, urgency=UrgencyLevel.LOW)
        if case_id == 'followup':
            req.context = '上一轮API返回429；已确认需检查频率限制。'
            req.conversation_state = {'intent': 'technical'}
        decision = router._route_decision(req)
        roles = {}
        for agent in agents[:3]:
            role = agent.agent_type.value
            injected = skills.prompt_for(query, role)
            matched = [s.name for s in skills.skills if s.matches(query, role)]
            prompt = agent._build_system_prompt(req)
            roles[role] = {'skills': matched, 'skill_count': len(matched),
                'skill_chars': len(injected), 'skill_estimated_tokens': encode(injected),
                'system_estimated_tokens': encode(prompt), 'tools': sorted(agent.get_tools())}
        rows.append({'case_id': case_id, 'query': query, 'fixed_intent': intent,
            'entities': entities, 'scores': {k.value:v for k,v in router._domain_scores(req).items()},
            'primary': decision.primary_agent.value,
            'supporting': [x.value for x in decision.supporting_agents], 'roles': roles})
    return {'kind': 'offline fixed intent; not intent accuracy or API usage',
            'token_estimator': 'cached BGE-M3 tokenizer; not billing tokens', 'cases': rows}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--before', help='Optional immutable pre-change snapshot for comparison')
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise SystemExit('Refusing to overwrite an existing snapshot')
    result = snapshot()
    if args.before:
        before = json.loads(Path(args.before).read_text(encoding='utf-8'))
        if [(c['case_id'],c['query'],c['fixed_intent'],c['entities']) for c in before['cases']] != [
                (c['case_id'],c['query'],c['fixed_intent'],c['entities']) for c in result['cases']]:
            raise SystemExit('Comparison inputs differ')
        means = {}
        for label, data in [('before', before), ('after', result)]:
            means[label] = {role: {field: sum(c['roles'][role][field] for c in data['cases']) / len(data['cases'])
                for field in ('skill_count', 'skill_chars', 'skill_estimated_tokens', 'system_estimated_tokens')}
                for role in ('general', 'technical', 'billing')}
        result['comparison'] = {'mean_per_role_over_18_fixed_cases': means,
            'routing_changes': [{'case_id': b['case_id'], 'before': [a['primary'], a['supporting']],
                'after': [b['primary'], b['supporting']]} for a,b in zip(before['cases'],result['cases'])
                if (a['primary'],a['supporting']) != (b['primary'],b['supporting'])]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'cases':len(result['cases']), 'output': str(path)}))
