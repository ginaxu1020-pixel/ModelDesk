"""Local, opt-in memory observation with request and background-job ownership.

No data sources are called here. Only snapshots supplied by existing execution
paths are recorded. Prompt bindings are verified at the actual SDK boundary.
"""
import contextvars
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from core.evidence_trace import clean
from memory.records import stats, text_of

DIRECTORY = Path(__file__).resolve().parents[1] / 'data/agent_demo/memory_trace'
_record = contextvars.ContextVar('memory_observation', default=None)
_skills = contextvars.ContextVar('memory_observed_skills', default=())


def enabled(user_id):
    from core.access import trace_demo_user
    return trace_demo_user(user_id) and all(
        os.getenv(k, 'false').lower() in {'true', '1', 'yes', 'on'}
        for k in ('MODELDESK_EVIDENCE_TRACE', 'MODELDESK_MEMORY_TRACE'))


def current():
    return _record.get()


def active():
    return current() is not None


def ref(value):
    if value is None:
        return None
    return hashlib.sha256(str(value).encode('utf-8', errors='replace')).hexdigest()


def part(source, value, **fields):
    return {'source': source, 'value': value, **stats(value), **fields}


class Observation:
    def __init__(self, request_id, client_id=None, conv_id=None, *, background=False):
        self.request_id = request_id
        self.record_id = ref(request_id)
        self.client_ref = ref(client_id)
        self.identifiers = tuple(str(x) for x in (request_id, client_id, conv_id) if x)
        self.background = background
        self.events = []
        self.bindings = {}
        self.context = None
        self.read_count = 0
        self.previous_state = None
        self.key = os.urandom(32)
        self.calls = 0
        self.started = time.monotonic()
        self.size = 0
        self.dropped = 0
        self.truncated = 0
        self.status = 'pending'
        self.job_ref = None

    def fingerprint(self, value):
        return hmac.new(self.key, text_of(value).encode('utf-8', errors='replace'), hashlib.sha256).hexdigest()

    def sanitize(self, value):
        value = clean(value)
        def walk(obj):
            if isinstance(obj, dict):
                return {walk(str(k)): ({walk(str(name)): ref(origin) for name, origin in v.items()}
                                      if k == 'sources' and isinstance(v, dict) else walk(v))
                        for k, v in obj.items()
                        if k not in {'request_id', 'conv_id', 'user_id', 'client_request_id', 'metadata'}}
            if isinstance(obj, list):
                if len(obj) > 100:
                    self.truncated += 1
                return [walk(v) for v in obj[:100]]
            if isinstance(obj, str):
                for identifier in self.identifiers:
                    if len(identifier) >= 8:
                        obj = obj.replace(identifier, '[ID_REMOVED]')
                    else:
                        obj = re.sub(r'(?<!\w)' + re.escape(identifier) + r'(?!\w)', '[ID_REMOVED]', obj)
                obj = re.sub(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', '[ID_REMOVED]', obj)
                obj = re.sub(r'(?i)\b(?:sk-[A-Za-z0-9_-]{6,}|gh[pousr]_[A-Za-z0-9_-]+|github_pat_[A-Za-z0-9_-]+)\b', '[REDACTED]', obj)
                obj = re.sub(r'(?i)(["\x27]?(?:api[_ -]?key|password|secret|authorization|credential|cookie|access[_ -]?token|session[_ -]?token)["\x27]?\s*[:=]\s*)(?:["\x27][^"\x27\r\n]*["\x27]|[^\s;,]+)', r'\1[REDACTED]', obj)
                obj = re.sub(r'(?i)(["\x27]?(?:request_id|client_request_id|conversation_id|conv_id|user_id|account_id)["\x27]?\s*[:=]\s*)(?:["\x27][^"\x27\r\n]*["\x27]|[^\s;,]+)', r'\1[ID_REMOVED]', obj)
                if len(obj) > 12000:
                    self.truncated += 1
                    return obj[:12000] + '[TRUNCATED]'
                return obj
            return obj
        return walk(value)

    def emit(self, event, **fields):
        try:
            item = {'event': event, 'seq': len(self.events) + 1,
                    'elapsed_ms': round((time.monotonic() - self.started)*1000, 2),
                    **self.sanitize(fields)}
            size = len(json.dumps(item, ensure_ascii=False).encode('utf-8'))
            if self.size + size > 1_500_000 or len(self.events) >= 300:
                self.dropped += 1
                return
            self.size += size
            self.events.append(item)
        except Exception:
            self.dropped += 1

    def save(self):
        try:
            DIRECTORY.mkdir(parents=True, exist_ok=True)
            suffix = '.background.json' if self.background else '.json'
            path = DIRECTORY / (self.record_id + suffix)
            payload = {'version': 'memory-trace-v1', 'record_id': self.record_id,
                       'origin_client_ref': self.client_ref, 'job_ref': self.job_ref,
                       'kind': 'background' if self.background else 'request',
                       'status': self.status, 'events': self.events,
                       'dropped': self.dropped, 'truncated': self.truncated}
            tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(path)
        except Exception:
            self.dropped += 1


@asynccontextmanager
async def request(user_id, client_id, conv_id):
    if not enabled(user_id):
        yield None
        return
    try:
        record = Observation(str(uuid.uuid4()), client_id, conv_id)
    except Exception:
        yield None
        return
    token = _record.set(record)
    try:
        yield record
        record.status = 'complete'
    except BaseException as exc:
        record.status = 'failed'
        record.emit('request_failed', error_type=type(exc).__name__)
        raise
    finally:
        if record.events:
            record.save()
        _record.reset(token)


def emit(event, **fields):
    if active():
        current().emit(event, **fields)


def messages(rows):
    try:
        return [{'index': i+1, 'role': m.role.value, 'content': m.content,
                 'timestamp': m.timestamp.isoformat(),
                 'turn': m.metadata.get('turn') if isinstance(m.metadata, dict) else None,
                 **({k:m.metadata[k] for k in ('response_status','tools','tool_facts') if k in m.metadata}
                    if isinstance(m.metadata, dict) else {}),
                 'origin_turn_ref': ref(m.metadata.get('request_id')) if isinstance(m.metadata, dict) else None,
                 **stats(m.content)} for i, m in enumerate(rows)]
    except Exception:
        if active():
            current().dropped += 1
        return None


def read_snapshot(context, read_limit, summary_present=None):
    if not active():
        return
    try:
        current().read_count = len(context.recent_messages)
        current().previous_state = context.state
        emit('memory_read', working={'read_count': len(context.recent_messages), 'total_count': len(context.recent_messages),
                                    'read_limit': read_limit, 'order': 'oldest_first', 'rows': messages(context.recent_messages)},
             summary={'exists': summary_present, 'text': context.summary, **stats(context.summary)},
             episodic={'count': len(context.relevant_history), 'rows': context.relevant_history},
             profile=context.user_profile, state=context.state)
    except Exception:
        current().dropped += 1


def difference(before, after):
    before, after = before or {}, after or {}
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    return {'added': {k: v for k, v in after.items() if k not in before},
            'removed': {k: v for k, v in before.items() if k not in after},
            'changed': {k: {'before': before[k], 'after': v} for k, v in after.items()
                        if k in before and before[k] != v},
            'inherited': [k for k, v in after.items() if k in before and before[k] == v]}


def commit_result(rows, state, trace, status):
    if active():
        try:
            old = current().previous_state
            emit('memory_commit', status=status, new_messages=messages(rows),
                 state_before=old, state_after=state,
                 state_diff=difference(old, state) if state is not None else None,
                 entity_diff=difference((old or {}).get('entities'), state.get('entities')) if state is not None else None,
                 working_ttl_s=86400 if rows else None, state_ttl_s=86400 if state is not None else None,
                 receipt_committed=True, trace_committed=bool(trace), trace_ttl_s=604800 if trace else None)
        except Exception:
            current().dropped += 1


def bind_intent(stage, prompt, message, history, clean_text, natural=None):
    if not active():
        return
    try:
        history = history or []
        offset = current().read_count - len(history)
        rows = [part('working_history', f"  {clean_text(m.get('role', 'user'))}: {clean_text(m.get('content', ''))}",
                     indices=[offset+i+1], representation='classification_recent_three')
                for i, m in enumerate(history) if i >= len(history)-3]
        rows.append(part('current_user', clean_text(message), representation='classification_text'))
        if natural:
            for i, row in enumerate(natural['messages']):
                source = 'working_history' if i < len(history) else 'current_user'
                extra = {'indices': [offset+i+1]} if i < len(history) else {}
                rows.append(part(source, json.dumps(row, ensure_ascii=False),
                                 representation='structured_json', **extra))
            if 'current_memory_state' in natural:
                rows.append(part('role_state', json.dumps(natural['current_memory_state'], ensure_ascii=False),
                                 representation='structured_json'))
        bind(stage, prompt, [row for row in rows if row['value'] in prompt])
    except Exception:
        current().dropped += 1


def bind_agent_input(stage, text, source, value):
    if active():
        try:
            bind(stage, text, [part(source, value)])
        except Exception:
            current().dropped += 1


def bind_role(stage, text, packet):
    if active():
        try:
            value = json.loads(packet)
            dynamic = {k: value[k] for k in ('intent', 'intent_group', 'urgency',
                                            'intent_confidence', 'available_entities', 'current_tasks',
                                            'historical_task_status') if k in value}
            diagnostics = value.get('diagnostic_fields', {})
            if 'error_codes' in diagnostics:
                dynamic['diagnostic_error_codes'] = diagnostics['error_codes']
            bind(stage, text, [part('role_state', dynamic, representation='dynamic_fields_only')])
        except Exception:
            current().dropped += 1


def episodic_result(query, batches, selected, conv_id, status):
    if not active():
        return
    try:
        rows = []
        for scope, result in batches:
            def first_batch(key):
                values = result.get(key) or []
                return values[0] if values and isinstance(values[0], list) else values
            docs = first_batch('documents')
            meta = first_batch('metadatas')
            distances = first_batch('distances')
            for i, doc in enumerate(docs):
                if not isinstance(doc, str) or not doc.strip():
                    continue
                m = meta[i] if i < len(meta) and isinstance(meta[i], dict) else {}
                relation = 'same_session' if scope == 'same_session' or m.get('conv_id') == conv_id else (
                    'cross_session' if m.get('conv_id') is not None else 'user_scope_unknown_session')
                duplicate = any(r['text'].strip() == doc.strip() for r in rows)
                rows.append({'query_scope': scope, 'source_scope': relation, 'branch_rank': i+1,
                             'text': doc, 'distance': distances[i] if i < len(distances) else None,
                             'duplicate': duplicate, 'selected_rank': selected.index(doc.strip())+1
                             if not duplicate and doc.strip() in selected else None})
        emit('episodic_search', query=query, status=status, candidates=rows, candidate_count=len(rows),
             completed_query_count=len(batches), selected_count=len(selected),
             duplicate_count=sum(r['duplicate'] for r in rows))
    except Exception:
        current().dropped += 1


def selected_context(text, parts):
    if active():
        try:
            current().context = (current().fingerprint(text), parts)
            emit('context_selected', parts=parts, **stats(text))
        except Exception:
            current().dropped += 1


def bind(stage, text, parts):
    if active():
        try:
            current().bindings[(stage, current().fingerprint(text))] = parts
        except Exception:
            current().dropped += 1


def bind_background(stage, context, text):
    if active():
        try:
            saved = current().context
            if saved and saved[0] == current().fingerprint(context):
                bind(stage, text, saved[1])
        except Exception:
            current().dropped += 1


def reset_skills():
    if active():
        _skills.set(())


def skill(name, block):
    if active():
        _skills.set((*_skills.get(), (name, block)))


def model_start(stage, kwargs):
    record = current()
    if record is None:
        return None
    try:
        record.calls += 1
        call = record.calls
        stage_call = 1 + sum(e.get('event') == 'model_input' and e.get('stage') == stage for e in record.events)
        sources, layout = [], []
        for index, message in enumerate(kwargs.get('messages', [])):
            content = message.get('content')
            if isinstance(content, str):
                fp = record.fingerprint(content)
                matched = record.bindings.get((stage, fp))
                layout.append({'index': index, 'role': message.get('role'), **stats(content),
                               'fingerprint': fp, 'dynamic_binding_confirmed': matched is not None})
                if matched is not None:
                    sources.extend({**p, 'message_index': index} for p in matched)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get('type') == 'tool_result':
                        sources.append(part('tool_result', block.get('content'), message_index=index,
                                            tool_ref=ref(block.get('tool_use_id')), is_error=block.get('is_error')))
                        layout.append({'index': index, 'role': message.get('role'), 'type': 'tool_result',
                                       'tool_ref': ref(block.get('tool_use_id')), **stats(block.get('content'))})
                    elif isinstance(block, dict) and block.get('type') == 'tool_use':
                        layout.append({'index': index, 'role': message.get('role'), 'type': 'tool_use',
                                       'tool_ref': ref(block.get('id')), 'name': block.get('name')})
                    elif getattr(block, 'type', None) == 'tool_use':
                        layout.append({'index': index, 'role': message.get('role'), 'type': 'tool_use',
                                       'tool_ref': ref(getattr(block, 'id', None)), 'name': getattr(block, 'name', None)})
                    elif isinstance(block, dict) and block.get('type') == 'text':
                        layout.append({'index': index, 'role': message.get('role'), 'type': 'text',
                                       **stats(block.get('text', ''))})
                    elif getattr(block, 'type', None) == 'text':
                        layout.append({'index': index, 'role': message.get('role'), 'type': 'text',
                                       **stats(getattr(block, 'text', ''))})
        system = kwargs.get('system', '')
        for name, block in _skills.get() if stage.startswith('agent.') else ():
            if isinstance(system, str) and block in system:
                sources.append({'source': 'skill', 'name': name, 'content_fingerprint': ref(block), **stats(block)})
        emit('model_input', stage=stage, call=call, stage_call=stage_call, message_count=len(kwargs.get('messages', [])),
             sources=sources, messages_layout=layout,
             system_stats=stats(system), tools_schema_stats=stats(kwargs.get('tools', [])),
             tool_names=[tool['name'] for tool in kwargs.get('tools', []) if isinstance(tool, dict) and isinstance(tool.get('name'), str)],
             tool_choice=kwargs.get('tool_choice', 'provider_default'),
             estimator='CJK=1 token; other characters / 4, rounded up; approximate only')
        return call
    except Exception:
        record.dropped += 1
        return None


def model_end(stage, call, status, response, elapsed_ms):
    if not active() or call is None:
        return
    try:
        usage = getattr(response, 'usage', None)
        emit('model_usage', stage=stage, call=call, status=status, latency_ms=elapsed_ms,
             stop_reason=getattr(response, 'stop_reason', None),
             usage={k: usage.get(k) if isinstance(usage, dict) else getattr(usage, k, None)
                    for k in ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')})
    except Exception:
        current().dropped += 1


def background_job():
    parent = current()
    if parent is None:
        return None
    try:
        job = Observation(parent.request_id, background=True)
        job.client_ref = parent.client_ref
        job.identifiers = parent.identifiers
        job.job_ref = uuid.uuid4().hex
        emit('background_link', job_ref=job.job_ref)
        return job
    except Exception:
        parent.dropped += 1
        return None


def job_status(job, status, reason=None):
    if job is not None:
        if status == 'complete' and any(e.get('status') == 'failed' for e in job.events):
            status = 'partial'
        job.status = status
        job.emit('background_status', status=status, reason=reason)
        job.save()


@contextmanager
def background_scope(job):
    token = _record.set(job)
    try:
        yield
    finally:
        _record.reset(token)
