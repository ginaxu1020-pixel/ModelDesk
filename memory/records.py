"""Complete chronological turns and bounded memory documents."""
from dataclasses import dataclass, replace
import hashlib
import json
import os
import re
import time

from core.memory_protocol import RESPONSE_STATUSES, FEEDBACK, safe_text, matching_terms


def setting(name, default, minimum=1):
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def text_of(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def stats(value):
    text = text_of(value)
    cjk = len(re.findall(r'[\u3400-\u9fff]', text))
    return {'chars': len(text), 'estimated_tokens': cjk + (len(text) - cjk + 3) // 4}


def estimate(text):
    return stats(text)["estimated_tokens"]


@dataclass
class Turn:
    ref: str
    user: object
    assistant: object

    @property
    def text(self):
        return f"user: {self.user.content}\nassistant: {self.assistant.content}"

    def record(self, limit=None):
        size = limit or 12000
        return {"turn": self.ref, "user": safe_text(self.user.content, size),
                "assistant": safe_text(self.assistant.content, size),
                "response_status": self.assistant.metadata.get("response_status", "answered"),
                "tools": self.assistant.metadata.get("tools", []),
                "tool_facts": self.assistant.metadata.get("tool_facts", [])}


def complete_turns(messages):
    """Pair only adjacent user/assistant messages with compatible request IDs."""
    turns, fragments = [], []
    index = 0
    while index < len(messages):
        user = messages[index]
        assistant = messages[index+1] if index+1 < len(messages) else None
        first = user.metadata.get("request_id")
        second = assistant.metadata.get("request_id") if assistant else None
        if (user.role.value == "user" and assistant and assistant.role.value == "assistant"
                and (not first or not second or first == second)):
            ref = user.metadata.get("turn") or "legacy-" + hashlib.sha256(
                f"{user.timestamp.isoformat()}:{first or user.content}".encode()).hexdigest()[:16]
            turns.append(Turn(str(ref), user, assistant))
            index += 2
        else:
            fragments.append(user)
            index += 1
    return turns, fragments


def select_turns(turns, count=4, budget=4000):
    """Prefer latest complete pairs; shorten a long assistant before user input."""
    selected, remaining = [], budget
    for turn in reversed(turns[-count:]):
        user, assistant = turn.user, turn.assistant
        if estimate(turn.text) > remaining:
            if selected and estimate(user.content) + 48 > remaining:
                break
            allowance = max(16, remaining - estimate(user.content) - 16)
            if estimate(assistant.content) > allowance:
                assistant = replace(assistant, content=bounded(assistant.content, allowance))
            if estimate(user.content) + estimate(assistant.content) + 8 > remaining:
                user = replace(user, content=bounded(user.content, max(16, remaining - estimate(assistant.content) - 8)))
        selected.append(Turn(turn.ref, user, assistant))
        remaining -= estimate(selected[-1].text) + 2
        if remaining <= 48:
            break
    return list(reversed(selected))


def bounded(text, budget):
    if estimate(text) <= budget:
        return text
    marker = "…[节选]…"
    # Binary search the longest prefix fitting the estimated budget.
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate(text[:mid] + marker) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low] + marker


def event_document(event):
    return safe_text(
        f"{event['topic']} | 处理:{event['response_status']} 用户反馈:{event.get('user_feedback') or '未反馈'} | "
        + (f"更正:{event['correction'][:100]} | " if event.get("correction") else "") +
        f"{' '.join(event['entities'])[:65]} | {event['problem'][:90]} | {event['solution']}",
        300)


class ArchiveValidationError(ValueError):
    """Stable, content-free diagnostic for an invalid archive field."""
    def __init__(self, path, code):
        self.path, self.code = path, code
        super().__init__(code)


def validate_archive(data, archived, existing, retained=(), warnings=None):
    """Normalize bounded text and known retained references; reject unknown sources."""
    warnings = warnings if warnings is not None else []
    archived, retained = set(archived), set(retained)
    if not isinstance(data, dict):
        raise ArchiveValidationError('$', 'invalid_archive')
    if not isinstance(data.get('rolling_summary'), str):
        raise ArchiveValidationError('$.rolling_summary', 'expected_text')
    summary = safe_text(data["rolling_summary"], 800)
    if not summary:
        raise ArchiveValidationError('$.rolling_summary', 'empty_summary')
    if len(data['rolling_summary']) > 800:
        warnings.append({'path': '$.rolling_summary', 'code': 'bounded_summary'})
    rows = data.get("episode_updates")
    if not isinstance(rows, list) or len(rows) > 10:
        raise ArchiveValidationError('$.episode_updates', 'invalid_episode_count')
    output = []
    seen_ids = set()
    for index, row in enumerate(rows):
        path = f'$.episode_updates[{index}]'
        if not isinstance(row, dict):
            raise ArchiveValidationError(path, 'invalid_episode')
        event_id = row.get("event_id")
        if event_id is not None and (not isinstance(event_id, str) or event_id not in existing):
            raise ArchiveValidationError(path+'.event_id', 'unknown_event')
        if event_id is not None and event_id in seen_ids:
            raise ArchiveValidationError(path+'.event_id', 'duplicate_event_update')
        sources = row.get("source_turns")
        permitted = archived | set(existing.get(event_id, {}).get("source_turns", []))
        if (not isinstance(sources, list) or not sources or len(sources) > 24
                or any(type(i) not in (str, int) or str(i) not in permitted | retained for i in sources)):
            raise ArchiveValidationError(path+'.source_turns', 'invalid_source_turns')
        eligible = list(dict.fromkeys(str(i) for i in sources if str(i) in permitted))
        if any(str(i) in retained and str(i) not in permitted for i in sources):
            warnings.append({'path': path+'.source_turns', 'code': 'retained_sources_excluded'})
        if not eligible:
            if event_id is None:
                # This experience is still in working memory; archive it later.
                warnings.append({'path': path, 'code': 'retained_event_deferred'})
                continue
            eligible = list(existing[event_id]['source_turns'])
        if event_id is None and not any(i in archived for i in eligible):
            raise ArchiveValidationError(path+'.source_turns', 'not_archived')
        entities = row.get("entities")
        if not isinstance(entities, list) or len(entities) > 12 or any(not isinstance(v, str) for v in entities):
            raise ArchiveValidationError(path+'.entities', 'invalid_entities')
        status, feedback = row.get("response_status"), row.get("user_feedback")
        if not isinstance(status, str) or status not in RESPONSE_STATUSES:
            raise ArchiveValidationError(path+'.response_status', 'invalid_response_status')
        if feedback is not None and (not isinstance(feedback, str) or feedback not in FEEDBACK):
            raise ArchiveValidationError(path+'.user_feedback', 'invalid_user_feedback')
        for field in ('topic', 'problem', 'solution'):
            if not isinstance(row.get(field), str):
                raise ArchiveValidationError(path+'.'+field, 'expected_text')
        event = {"topic": safe_text(row.get("topic"), 80),
                 "entities": [safe_text(v, 60) for v in entities],
                 "problem": safe_text(row.get("problem"), 160),
                 "solution": safe_text(row.get("solution"), 220),
                 "response_status": status, "user_feedback": feedback,
                 "source_turns": eligible}
        for field in ('topic', 'problem'):
            if not event[field]:
                raise ArchiveValidationError(path+'.'+field, 'empty_event')
        feedback_turn = row.get('feedback_source_turn')
        if feedback_turn is not None:
            prior = existing.get(event_id, {}).get('feedback_source_turn')
            if type(feedback_turn) not in (str, int) or str(feedback_turn) not in permitted | retained | ({str(prior)} if prior else set()):
                raise ArchiveValidationError(path+'.feedback_source_turn', 'invalid_feedback_source')
            event['feedback_source_turn'] = str(feedback_turn)
        intent = row.get('intent')
        if intent is not None:
            from core.intent_recognizer import ACTIVE_INTENTS
            if not isinstance(intent, str) or intent not in {i.value for i in ACTIVE_INTENTS}:
                raise ArchiveValidationError(path+'.intent', 'invalid_intent')
            event['intent'] = intent
        if event_id:
            event["event_id"] = event_id
            seen_ids.add(event_id)
        output.append(event)
    return summary, output


def event_matches(event, query):
    terms = matching_terms(query)
    text = " ".join([event["topic"], *event["entities"], event["problem"],
                     event["solution"], event.get("correction", "")])
    code_pattern = r"(?<!\d)[1-5]\d{2}(?![\da-zA-Z])"
    code_query = re.search(r"api|http|error|错误|报错|认证|限流", query, re.I) or re.fullmatch(r"[\d\s、,，/和及]+", query)
    codes = set(re.findall(code_pattern, query)) if code_query else set()
    if codes and not codes & set(re.findall(code_pattern, text)):
        return False
    return bool(terms & matching_terms(text))


def read_event(document, metadata):
    event = json.loads(metadata["event"])
    if metadata.get("expires_at", 0) <= time.time():
        return None
    event["document"] = document
    return event
