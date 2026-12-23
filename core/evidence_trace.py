"""Opt-in evaluation records, separate from public Trace and production logs.

Only controlled demo-account requests are eligible. Contents are sanitized before
hashing/storage. Never stores full prompts, user histories or hidden reasoning.
"""
import contextvars
import functools
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

from core.redaction import redact

_current = contextvars.ContextVar('modeldesk_evidence', default=None)
_scope = contextvars.ContextVar('modeldesk_evidence_scope', default={})
DIRECTORY = Path(__file__).resolve().parents[1] / 'data/eval/modeldesk/evidence_trace/records'


def clean(value, simulated=False):
    if isinstance(value, dict):
        if str(value.get('type', '')).lower() in {'thinking', 'redacted_thinking', 'analysis', 'reasoning'}:
            return {'type': 'hidden_content_removed'}
        simulated = simulated or value.get('is_simulated') is True or value.get('simulated') is True
        result = {}
        for key, val in value.items():
            if re.search(r'reasoning|thinking|analysis|chain.of.thought|password|secret|api.?key|authorization|credential|access.?token|cookie', str(key), re.I):
                result[key] = '[REDACTED]'
            elif re.search(r'email|phone|address|user_id|customer|account_id|account_number|account_name|full_name|balance|budget|spent|billing_details', str(key), re.I) and not simulated:
                result[key] = '[PRIVATE_FIELD_REMOVED]'
            else:
                result[key] = clean(val, simulated)
        return result
    if isinstance(value, (list, tuple)):
        return [clean(v, simulated) for v in value]
    if isinstance(value, str):
        value = re.sub(r'<(think|thinking|analysis|reasoning)\b[^>]*>.*?(?:</\1\s*>|\Z)',
                       '[HIDDEN_CONTENT_REMOVED]', value, flags=re.I | re.S)
        value = re.sub(r'```(?:thinking|analysis|reasoning)\b.*?(?:```|\Z)', '[HIDDEN_CONTENT_REMOVED]', value, flags=re.I | re.S)
        # Preserve tool JSON as text, but sanitize its structured private fields.
        if value.lstrip().startswith(('{', '[')):
            try:
                return json.dumps(clean(json.loads(value), simulated), ensure_ascii=False)
            except (ValueError, TypeError):
                pass
        value = redact(value)
        value = re.sub(r'(?i)\bBasic\s+[A-Za-z0-9+/=]+', 'Basic [REDACTED]', value)
        value = re.sub(r'(?i)((?:api[_ -]?key|password|secret|token|authorization)\s*[=:]\s*)[^\s,;"\x27<>]+', r'\1[REDACTED]', value)
        value = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', '[EMAIL_REMOVED]', value)
        value = re.sub(r'(?<=://)[^\s/@:]+:[^\s/@]+@', '[CREDENTIAL_REMOVED]@', value)
        value = re.sub(r'\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+', '[TOKEN_REMOVED]', value)
        value = re.sub(r'([?&](?:key|api_key|token|access_token|auth|password)=)[^&\s]+', r'\1[REDACTED]', value, flags=re.I)
        value = re.sub(r'(?<![A-Za-z0-9])(?:\+?86[- ]?)?1[3-9]\d{9}(?![A-Za-z0-9])', '[PHONE_REMOVED]', value)
        value = re.sub(r'(?<![A-Za-z0-9])\d{16,19}(?![A-Za-z0-9])', '[ACCOUNT_NUMBER_REMOVED]', value)
        return value
    if value is None or type(value) in (bool, int, float):
        return value
    return '[UNSUPPORTED_VALUE]'


class Recorder:
    def __init__(self, request_id, directory=None, blob_limit=60000, budget=1500000):
        self.request_id = str(request_id)
        self.record_id = hashlib.sha256(self.request_id.encode()).hexdigest()
        self.directory = directory or DIRECTORY
        self.blob_limit, self.budget = blob_limit, budget
        self.size = 0; self.closed = False; self.dropped = 0; self.unavailable = 0
        self.events = []; self.blobs = {}; self.calls = {}
        self._fingerprint_key = os.urandom(32)  # Per-request; never persisted.
        self.started = time.monotonic()

    def blob(self, value):
        safe = clean(value)
        encoded = json.dumps(safe, ensure_ascii=False, sort_keys=True)
        if '[UNSUPPORTED_VALUE]' in encoded:
            self.unavailable += 1
        digest = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
        if digest not in self.blobs:
            truncated = len(encoded) > self.blob_limit
            stored = {'truncated': truncated, 'sanitized_chars': len(encoded),
                      'content': encoded[:self.blob_limit] if truncated else safe,
                      'representation': 'canonical_json_preview' if truncated else 'sanitized_value'}
            size = len(json.dumps(stored, ensure_ascii=False).encode('utf-8'))
            if self.size + size > self.budget:
                self.dropped += 1
                return {'available': False, 'reason': 'record_capacity', 'sanitized_sha256': digest}
            self.blobs[digest] = stored; self.size += size
        return {'available': True, 'ref': digest, 'truncated': self.blobs[digest]['truncated']}

    def emit(self, event, **fields):
        if self.closed:
            return
        if len(self.events) >= 200:
            self.dropped += 1
            return
        self.events.append({'event': event, 'seq': len(self.events)+1,
            'elapsed_ms': round((time.monotonic()-self.started)*1000, 2),
            **clean(_scope.get()), **clean(fields)})

    def save(self):
        self.closed = True
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (self.record_id + '.json')
            payload = {'version': 'evidence-v1', 'request_id': self.request_id,
                'scope': 'orchestrator_before_memory_commit',
                'coverage': {'full_history_profile': 'not_captured',
                    'classification_model_request': 'existing_summary_only',
                    'http_response_after_memory_commit': 'acceptance_file_only'},
                'events': self.events, 'blobs': self.blobs, 'dropped': self.dropped,
                'unavailable': self.unavailable,
                'truncated_blobs': sum(v['truncated'] for v in self.blobs.values()),
                'complete': not self.dropped and not self.unavailable and not any(v['truncated'] for v in self.blobs.values()),
                'note': 'Sanitized evaluation data, not raw prompts or hidden reasoning'}
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
        except Exception:
            self.unavailable += 1  # Observation must never change request success.


def emit(event, **fields):
    recorder = _current.get()
    if recorder is not None and not recorder.closed:
        try:
            recorder.emit(event, **fields)
        except Exception:
            recorder.unavailable += 1


def blob(value):
    recorder = _current.get()
    if recorder is None or recorder.closed:
        return None
    try:
        return recorder.blob(value)
    except Exception:
        recorder.unavailable += 1
        return {'available': False, 'reason': 'serialization_unavailable'}


def active():
    return _current.get() is not None and not _current.get().closed


def fingerprint(value):
    if not active():
        return None
    try:
        data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()
        return hmac.new(_current.get()._fingerprint_key, data, hashlib.sha256).hexdigest()
    except Exception:
        return None


def set_scope(**fields):
    return _scope.set({**_scope.get(), **fields})


def reset_scope(token):
    _scope.reset(token)


def observe_request(method):
    @functools.wraps(method)
    async def wrapped(self, req, *args, **kwargs):
        enabled = os.getenv('MODELDESK_EVIDENCE_TRACE', 'false').lower() in {'1', 'true', 'yes', 'on'}
        if not enabled or _current.get() is not None:
            return await method(self, req, *args, **kwargs)
        from core.access import trace_demo_user
        if not trace_demo_user(req.user_id):
            req.evidence_observation = {'status': 'unavailable', 'reason': 'controlled_demo_only'}
            return await method(self, req, *args, **kwargs)
        try:
            recorder = Recorder(req.request_id)
        except Exception:
            req.evidence_observation = {'status':'unavailable', 'reason':'initialization_failed'}
            return await method(self, req, *args, **kwargs)
        token = _current.set(recorder); scope = _scope.set({})
        req.evidence_observation = {'status': 'pending', 'record_id': recorder.record_id}
        try:
            result = await method(self, req, *args, **kwargs)
            emit('final_answer', answer=blob(result.response), status=result.status)
            classified = getattr(req, 'intent_result', None)
            if classified is not None:
                emit('classification_summary', strategy=classified.intent_strategy,
                    source=classified.classification_source, primary=classified.intent.value,
                    protocol_version=getattr(classified, 'protocol_version', None),
                    classification_status=getattr(classified, 'classification_status', None),
                    clarification_required=getattr(classified, 'clarification_required', False),
                    effective_active_intents=getattr(req, 'effective_intents', None),
                    routing_reason=result.routing_reason,
                    model_calls=classified.model_calls, usage=classified.usage, cache_hit=classified.cache_hit,
                    latency_ms=classified.latency_ms)
            return result
        except BaseException as exc:
            emit('request_terminated', error_type=type(exc).__name__)
            raise
        finally:
            recorder.save()
            req.evidence_observation['status'] = 'saved' if not recorder.unavailable else 'unavailable'
            req.evidence_observation['dropped'] = recorder.dropped
            try:
                trace = self.get_tool_trace(req.request_id)
                if trace is not None:
                    trace['evidence_observation'] = dict(req.evidence_observation)
            except Exception:
                pass
            _scope.reset(scope); _current.reset(token)
    return wrapped


def observe_agent(method):
    @functools.wraps(method)
    async def wrapped(self, req, *args, **kwargs):
        token = _scope.set({'agent_type': self.agent_type.value})
        try:
            result = await method(self, req, *args, **kwargs)
            emit('agent_answer', answer=blob(result.content), status=result.status)
            return result
        except BaseException as exc:
            emit('agent_failure', error_type=type(exc).__name__)
            raise
        finally:
            _scope.reset(token)
    return wrapped


def model_start(stage, kwargs):
    if not active():
        return None
    recorder = _current.get()
    recorder.calls[stage] = recorder.calls.get(stage, 0)+1
    call_id = f'{stage}:{recorder.calls[stage]}'
    evidence = []
    for message in kwargs.get('messages', []):
        content = message.get('content')
        if not isinstance(content, list):
            continue  # Never capture arbitrary history/profile messages.
        for block in content:
            if isinstance(block, dict) and block.get('type') == 'tool_result':
                evidence.append({'tool_use_id': block.get('tool_use_id'),
                    'content': blob(block.get('content')), 'is_error': block.get('is_error')})
    emit('model_input', stage=stage, call_id=call_id, evidence=evidence,
         tool_names=[tool['name'] for tool in kwargs.get('tools', []) if isinstance(tool, dict) and isinstance(tool.get('name'), str)],
         tool_choice=kwargs.get('tool_choice', 'provider_default'))
    return call_id


def model_end(stage, call_id, status, response, elapsed_ms):
    if not active():
        return
    usage = getattr(response, 'usage', None)
    fields = ['input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens']
    emit('model_usage', stage=stage, call_id=call_id, status=status, latency_ms=elapsed_ms,
         usage={k:usage.get(k) if isinstance(usage, dict) else getattr(usage, k, None) for k in fields},
         stop_reason=getattr(response, 'stop_reason', None))
