"""会话中的业务字段；只继承已提取的信息，不把字段齐全视为身份核验。"""
import re


def merge_state(previous, entities, intent_group, message, request_id):
    previous = previous if isinstance(previous, dict) else {}
    domain = {"api_integration": "technical", "rate_limit": "technical", "usage_query": "billing"}.get(intent_group, intent_group)
    neutral = domain in {"greeting", "feedback", "other", "complaint", "request", "escalation"}
    old = previous.get("entities", {})
    sources = previous.get("sources", {})
    old = old if isinstance(old, dict) else {}
    sources = sources if isinstance(sources, dict) else {}
    previous_domain = previous.get('domain')
    if previous_domain == 'commerce' and domain in {'billing', 'query'}:
        # Legacy shared domain cannot prove which task its fields belonged to.
        old = {k:v for k,v in old.items() if k in {'date', 'model_id'}}
        sources = {k:v for k,v in sources.items() if k in old}
        previous_domain = domain
    changed_order = bool(entities.get("order_id") and old.get("order_id") and entities["order_id"] != old["order_id"])
    new_task = bool(re.search(r"(?:换个|新的|另一个)(?:问题|订单)|另一笔订单|(?:现在|接下来).*(?:查|看).*(?:用量|余额)|改查|switch to", message, re.I))
    if neutral:
        domain = "general" if new_task else previous_domain or "general"
    keep = not changed_order and not new_task and (neutral or domain == previous_domain)
    merged = {key: list(value) for key, value in old.items() if isinstance(value, list)} if keep else {}
    origins = dict(sources) if keep else {}
    for key, value in entities.items():
        if value:
            merged[key] = list(value)
            origins[key] = request_id
        else:
            merged.setdefault(key, [])
    return {"domain": domain,
            "entities": merged, "sources": origins}
