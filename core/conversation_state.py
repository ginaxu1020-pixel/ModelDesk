"""会话中的业务字段；只继承已提取的信息，不把字段齐全视为身份核验。"""
import re

def normalize_intent_tasks(task):
    """Read historical C2.1 state without carrying its topic/negation labels forward."""
    from core.structured_intent import VERSION
    from core.intent_recognizer import ACTIVE_INTENTS
    task = task if isinstance(task, dict) else {}
    active = task.get('active', [])
    allowed = {i.value for i in ACTIVE_INTENTS} - {'other'}
    negated = task.get('negated', []) if isinstance(task.get('negated'), list) else []
    return {'version': VERSION, 'valid': bool(task.get('valid', False)),
            'active': list(dict.fromkeys(i for i in active if isinstance(i, str) and i in allowed and i not in negated))
            if isinstance(active, list) else []}


def pure_cancellation(message):
    """Recognize only a standalone cancellation, with no accompanying new task."""
    text = re.sub(r'^请(?:你)?\s*', '', message.strip())
    if re.search(r'但是|但|不过|只(?:需|要|解释|解决|处理)|而是|另外|同时|接下来|现在|改为|请|帮我|\b(?:but|instead|also|now|then)\b', text, re.I):
        return False
    return bool(re.fullmatch(r'(?:不用|取消|不要|停止|不需要|不再)[^，,。！!？?；;]{0,60}[。！! ]*|(?:cancel|stop|do not continue|don\'t continue)\b[^,.!?;]{0,100}[.! ]*', text, re.I))


def reconcile_active_tasks(state, previous, message):
    """A cancelled category may be used again when the current request names a task."""
    task = normalize_intent_tasks(state.get('intent_tasks'))
    if pure_cancellation(message):
        task['active'] = []
    else:
        latest = {}
        for row in state.get('event_states', previous.get('event_states', {})).values():
            intent = row.get('intent')
            if row.get('version', 0) >= latest.get(intent, {}).get('version', 0):
                latest[intent] = row
        cancelled = {i for i in task['active'] if latest.get(i, {}).get('response_status') == 'cancelled'}
        if cancelled:
            from core.intent_recognizer import IntentCategory, IntentRecognizer, _DEFINITIONS
            # Evidence here only removes stale tasks; keywords never add a role.
            clauses = re.split(r'[，,。；;！!]|但是|而是|另外|同时|\b(?:but|instead|also)\b', message, flags=re.I)
            positive = ' '.join(clause for clause in clauses if not re.search(
                r'不用|取消|不要|停止|不再|不查|不需要|\b(?:don\'t|do not|cancel|stop)\b', clause, re.I)).lower()
            codes = set(IntentRecognizer._extract_entities(IntentRecognizer.__new__(IntentRecognizer), positive)['error_code'])
            explicit_codes = {'technical_login': {'401'}, 'rate_limit': {'429'},
                              'technical_crash': codes-{'401', '429'}}
            for intent in cancelled:
                patterns = _DEFINITIONS[IntentCategory(intent)]['patterns']
                named = any(word.lower() in positive for word in patterns if word not in ('?', '？'))
                named = named or bool(codes & explicit_codes.get(intent, set()))
                if not named:
                    task['active'].remove(intent)
    state['intent_tasks'] = task
    return state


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
    return {**previous, "domain": domain,
            "entities": merged, "sources": origins}


def apply_event_updates(state, updates, message, archived=()):
    """Target an existing task by stable reference or a unique intent/entity match."""
    from core.memory_protocol import history_question
    if 'intent_tasks' in state:
        state['intent_tasks'] = normalize_intent_tasks(state['intent_tasks'])
    if history_question(message):
        return state
    rows = {key: dict(value) for key, value in state.get("event_states", {}).items()}
    # Narrow deterministic recovery for explicit feedback when structured
    # classification is unavailable. Never infer success from an agent response.
    unresolved = bool(re.search(r"未解决|没解决|没有解决|尚未解决|未恢复|未完成|没完成|没有完成|not resolved|not fixed|not complete", message, re.I))
    if not unresolved and re.search(r"(?:认证|401).{0,10}(?:解决了|已解决|恢复正常)", message):
        updates = [*updates, {"intent": "technical_login", "action": "resolved", "entities": []}]
    cancel_balance = bool(re.search(r"(?:不用|取消|不要|停止|不再).{0,10}(?:余额|credits)", message, re.I))
    if cancel_balance:
        candidates = [row for row in rows.values() if row.get('intent') in {'usage_query','billing'}
                      and row.get('source_turns') and row.get('response_status') != 'cancelled'
                      and row.get('user_feedback') != 'resolved'
                      and re.search(r'余额|credits', row.get('request_hint',''), re.I)]
        if candidates:
            newest = max(row.get('version', 0) for row in candidates)
            targets = [row for row in candidates if row.get('version', 0) == newest]
            if len(targets) == 1:
                target = targets[0]
                updates = [*updates, {'source_turn': target['source_turns'][-1], 'intent': target['intent'],
                                     'action':'cancelled', 'entities':[]}]
    evidence = {
        "resolved": r"解决|成功|恢复|好了|搞定|修好|完成|正常了|resolved|fixed|completed",
        "still_failing": r"仍|还是|再次|重新出现|又|依然|失败|still|again",
        "cancelled": r"不用|取消|不要|停止|不查|不再|cancel|stop",
        "continued": r"继续|接着|重新|continue|resume",
        "corrected": r"更正|改为|实际|其实|不是.{0,18}是|应该是|说错了|correct|actually",
    }
    version = state.get("memory_turn", 0) + 1
    for update in updates:
        action = update["action"]
        if not re.search(evidence[action], message, re.I) or (action == "resolved" and unresolved):
            continue
        candidates = []
        for row in rows.values():
            if update.get("event_id"):
                if row.get("event_id") == update["event_id"]:
                    candidates.append(row)
                continue
            if update.get("source_turn") and update["source_turn"] not in row.get("source_turns", []):
                continue
            if update.get("intent") and row.get("intent") != update["intent"]:
                continue
            if (update.get("entities") and not (action == "corrected" and update.get("source_turn"))
                    and not set(update["entities"]) & set(row.get("entities", []))):
                continue
            if update.get("source_turn") or update.get("intent"):
                candidates.append(row)
        if not candidates and (update.get("event_id") or update.get("source_turn")):
            archive_matches = [e for e in archived if
                (update.get("event_id") and e["event_id"] == update["event_id"]) or
                (update.get("source_turn") and update["source_turn"] in e["source_turns"])]
            if update.get('intent'):
                archive_matches = [e for e in archive_matches if not e.get('intent') or e['intent'] == update['intent']]
            if len(archive_matches) == 1:
                event = archive_matches[0]
                intent = event.get('intent') or update.get('intent')
                # A Redis task may predate archival and have no event_id yet.
                # Link a unique compatible row, so later source-turn/intent
                # feedback still resolves to the same task after compression.
                exact = [r for r in rows.values() if r.get('event_id') == event['event_id']]
                linked = exact or [r for r in rows.values() if not r.get('event_id')
                          and set(r.get('source_turns', [])) & set(event['source_turns'])
                          and (not intent or not r.get('intent') or r['intent'] == intent)
                          and (not r.get('entities') or not event['entities'] or
                               set(r['entities'] + r.get('previous_entities', [])) & set(event['entities']))]
                if len(linked) == 1:
                    row = linked[0]
                    row['event_id'] = event['event_id']
                    row['source_turns'] = list(dict.fromkeys(row.get('source_turns', []) + event['source_turns']))[-24:]
                else:
                    from core.memory_protocol import safe_text
                    row = {k: event[k] for k in ('event_id', 'source_turns', 'entities', 'response_status', 'user_feedback')}
                    row['request_hint'] = safe_text(event.get('problem') or event.get('topic') or '', 160)
                    rows[event['event_id']] = row
                if intent:
                    row.setdefault('intent', intent)
                candidates = [row]
        if len(candidates) != 1:
            continue
        row = candidates[0]
        if action in {"resolved", "still_failing"}:
            row["user_feedback"] = action
        elif action == "cancelled":
            row["response_status"] = "cancelled"
        elif action == "continued":
            if pure_cancellation(message) or (cancel_balance and row.get('intent') in {'billing','usage_query'}):
                continue
            if row.get('response_status') == 'cancelled':
                # A continued action on a cancelled row needs an explicit
                # request naming its task, not a bare "continue".
                from core.memory_protocol import matching_terms
                target_terms = matching_terms(row.get('request_hint', '')) | set(row.get('entities', []))
                if not (matching_terms(message) & (target_terms - {'继续', '处理', '解决'})):
                    continue
            row.update(response_status="needs_information", user_feedback=None)
        elif action == "corrected":
            row["user_feedback"] = None
            from core.memory_protocol import safe_text
            row["correction"] = safe_text(message, 160)
            if update.get("entities"):
                row["previous_entities"] = row.get("entities", [])
                row["entities"] = update["entities"]
        row["version"] = version
        row["feedback_source_turn"] = str(version)
        if action == "resolved" and row.get("intent"):
            task = dict(state.get("intent_tasks", {}))
            pure_feedback = re.search(r"(?:已解决|解决了|恢复正常|搞定了|完成了|修好了|fixed|resolved|completed)[。！! ]*$", message, re.I)
            if pure_feedback and not re.search(r"但|又|继续|出现|另外|同时|and|but", message, re.I):
                task["active"] = [intent for intent in task.get("active", []) if intent != row["intent"]]
                state["intent_tasks"] = task
        if action == "cancelled" and row.get("intent"):
            task = dict(state.get("intent_tasks", {}))
            active = task.get("active", [])
            pure_cancel = pure_cancellation(message)
            if row["intent"] not in active or pure_cancel:
                task["active"] = [intent for intent in active if intent != row["intent"]]
            state["intent_tasks"] = task
    state["event_states"] = rows
    return state


def finish_memory_turn(state, turn, status, message):
    from core.memory_protocol import history_question, safe_text
    if history_question(message):
        return state
    rows = {key: dict(value) for key, value in state.get("event_states", {}).items()}
    task = state.get("intent_tasks", {})
    entities = [str(v) for values in state.get("entities", {}).values() if isinstance(values, list) for v in values][:12]
    for intent in task.get("active", []):
        if intent in {"other", "greeting", "feedback"}:
            continue
        matches = [row for row in rows.values() if row.get("intent") == intent
                   and row.get("response_status") != "cancelled" and row.get("user_feedback") != "resolved"
                   and (not entities or not row.get("entities") or set(entities) & set(row["entities"]))]
        if len(matches) == 1:
            row = matches[0]
        else:
            key = f"{turn}:{intent}"
            row = rows.setdefault(key, {"intent": intent, "source_turns": [], "entities": entities,
                                        "user_feedback": None, "request_hint":safe_text(message,160)})
        row["source_turns"] = list(dict.fromkeys(row["source_turns"] + [str(turn)]))[-24:]
        row["response_status"] = status
        if "processing_failure" in row:
            row["processing_failure"] = False
        row["version"] = turn
    state["event_states"] = dict(sorted(rows.items(), key=lambda item: item[1].get("version", 0))[-24:])
    return state


def failed_memory_state(previous, attempted, message):
    """Record a processing failure only for a previously established task."""
    from core.memory_protocol import history_question
    if history_question(message):
        return None
    active = set(attempted.get("intent_tasks", {}).get("active", []))
    rows = {key: dict(value) for key, value in previous.get("event_states", {}).items()}
    changed = False
    for row in rows.values():
        if (row.get("intent") in active and row.get("response_status") != "cancelled"
                and row.get("user_feedback") != "resolved"):
            row.update(response_status="failed", processing_failure=True,
                       version=previous.get("memory_turn", 0)+1)
            changed = True
    return {**previous, "event_states":rows} if changed else None
