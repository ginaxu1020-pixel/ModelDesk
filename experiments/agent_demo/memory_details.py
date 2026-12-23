"""Read request-owned local sidecars; no HTTP or database access."""
import hashlib
import json
import time
from pathlib import Path

from trace_parser import mapping, sanitize


def record_ref(request_id):
    return hashlib.sha256(request_id.encode('utf-8')).hexdigest()


def _load(path, record_id, kind):
    try:
        if path.stat().st_size > 4_000_000:
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('version') == 'memory-trace-v1' and value.get('record_id') == record_id
                and value.get('kind') == kind and isinstance(value.get('events'), list)):
            return value
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def _projection(record, identifiers):
    # Files already contain server-side sanitized fields. Apply the existing
    # client sanitizer to individual values without discarding schema names
    # such as messages_layout, new_messages, and content_fingerprint.
    if not record:
        return None
    def walk(value):
        if isinstance(value, list):
            return [walk(row) for row in value]
        if isinstance(value, dict):
            return {key: walk(val) for key, val in value.items()
                    if key not in {'request_id', 'client_request_id', 'conv_id', 'user_id',
                                   'system', 'prompt', 'thinking', 'reasoning'}}
        return sanitize(value, identifiers)
    return walk(record)


def read_memory(directory, request_id, client_id, identifiers=(), wait_seconds=0):
    if not isinstance(request_id, str) or not isinstance(client_id, str):
        return {'status': 'unrecorded', 'background_status': 'unrecorded'}
    record_id = record_ref(request_id)
    directory = Path(directory)
    parent = _load(directory / f'{record_id}.json', record_id, 'request')
    if parent is None or parent.get('origin_client_ref') != record_ref(client_id):
        return {'status': 'unrecorded', 'background_status': 'unrecorded'}
    links = [e.get('job_ref') for e in parent['events'] if e.get('event') == 'background_link']
    background, status = None, 'unrecorded'
    if len(links) == 1 and links[0]:
        end = time.monotonic() + max(0, wait_seconds)
        while True:
            candidate = _load(directory / f'{record_id}.background.json', record_id, 'background')
            if candidate and candidate.get('job_ref') == links[0] and candidate.get('origin_client_ref') == parent.get('origin_client_ref'):
                background = candidate
                status = candidate.get('status', 'pending')
            else:
                status = 'pending'
            if status in {'complete', 'partial', 'failed', 'skipped'} or time.monotonic() >= end:
                break
            time.sleep(min(.25, max(0, end-time.monotonic())))
    elif any(e.get('event') == 'background_not_triggered' for e in parent['events']):
        status = 'not_triggered'
    return {'status': 'recorded', 'background_status': status,
            'request': _projection(parent, identifiers), 'background': _projection(background, identifiers)}


def refresh_session(directory, memory_directory, write_json, *, wait_seconds=0):
    """Only an explicitly requested refresh accesses the private ID mapping."""
    directory = Path(directory)
    local = json.loads((directory / 'local_state.json').read_text(encoding='utf-8'))
    for item in local.get('requests', []):
        ordinal = item.get('ordinal')
        if type(ordinal) is not int or ordinal <= 0 or not item.get('request_id'):
            continue
        path = directory / 'turns' / f'{ordinal:02d}.json'
        if not path.exists():
            continue
        row = json.loads(path.read_text(encoding='utf-8'))
        if row.get('ordinal') != ordinal:
            raise ValueError('轮次关联不一致')
        record_id = record_ref(item['request_id'])
        if row.get('memory_record_ref') != record_id:
            # No association persisted by this version for a legacy report.
            continue
        details = read_memory(memory_directory, item['request_id'], item.get('client_request_id'),
            (local.get('user_id'), item.get('conv_id'), item.get('client_request_id'), item['request_id']), wait_seconds)
        previous = mapping(row.get('memory_details'))
        if details.get('status') == 'recorded':
            row['memory_details'] = details
        elif previous.get('status') == 'recorded':
            previous['refresh_status'] = 'source_unavailable_saved_snapshot_retained'
        else:
            row['memory_details'] = details
        write_json(path, row)
