"""Project only selected observations. Never persist raw Execution/Evidence records."""

import hashlib
import json
import math
import re
import time
from urllib.parse import urlsplit

from core.evidence_trace import clean as evidence_clean
from core.redaction import redact as credential_redact


TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
TOOL_FLAGS = ("success", "result_success", "latency_ms", "cached", "cache_hit", "reranked", "reused", "timeout",
              "circuit_state", "failure_type", "degraded", "fallback_reason", "singleflight_shared", "retrieval_executions",
              "retrieval_status", "matched", "deduplicated_count", "new_result_count")
LOOP_FIELDS = ("agent_type", "model_requests", "tool_requests", "tool_executions", "duplicate_reuses", "final_only",
               "termination_reason", "elapsed_ms", "input_tokens", "output_tokens", "usage_reported_calls")
INTENT_FIELDS = ("intent_strategy", "primary_intent", "secondary_intents", "context_intents", "negated_intents", "confidence",
                 "structured_valid", "classification_source", "cache_hit", "fallback", "fallback_reason", "fallback_attempts",
                 "embedding_source", "urgency", "latency_ms", "model_calls", "blocked_roles", "protocol_version",
                 "classification_status", "clarification_required", "classification_stop_reason", "validation_diagnostic",
                 "effective_active_intents", "effective_primary_intent")
HEX = re.compile(r"[0-9a-f]{64}")
PRIVATE_KEY = re.compile(r"(?:^|[_ -])(?:request_id|conv_id|conversation_id|user_id|client_request_id|record_id|tool_use_id|fingerprint|sha256|prompt|system|history|authorization|cookie|exception|stacktrace|traceback)(?:$|[_ -])", re.I)

# These are literal documentation names/references, never environment values.
PUBLIC_ENV_NAMES = {"API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SILICONFLOW_API_KEY"}
PUBLIC_PLACEHOLDERS = {
    "your_api_key", "your_openrouter_api_key", "your-api-key", "your-openrouter-api-key",
    "<key>", "<api_key>", "<your_api_key>", "<your-api-key>", "<your-openrouter-api-key>",
    "<你的openrouter api key>", "<你的api key>", "[redacted]", "<redacted>",
    "[private_field_removed]", "[token_removed]",
}
PUBLIC_ERROR_TEXT = "Invalid API key: this is not an OpenRouter API key"


def public_credential_example(value):
    if value in PUBLIC_ENV_NAMES or value.casefold() in PUBLIC_PLACEHOLDERS:
        return True
    for name in PUBLIC_ENV_NAMES:
        if value in (f"${name}", f"${{{name}}}", f"$env:{name}", f"process.env.{name}",
                     f'os.getenv("{name}")', f"os.getenv('{name}')", f'os.environ["{name}"]', f"os.environ['{name}']"):
            return True
    return False


def redact_credential_value(raw, replacement="[REDACTED]", allow_scheme=True):
    """Keep proven reference syntax and surrounding delimiters, never a secret value."""
    if public_credential_example(raw):
        return raw
    # Quotes and inline code can contain whitespace; preserve the paired delimiters.
    if len(raw) >= 2 and raw[0] in "\"'`" and raw[-1] == raw[0]:
        return raw[0] + redact_credential_value(raw[1:-1], replacement, allow_scheme) + raw[-1]
    if allow_scheme:
        scheme = re.fullmatch(r"(Bearer|Basic)([ \t]+)(.*)", raw, re.I)
        if scheme:
            return scheme[1] + scheme[2] + redact_credential_value(scheme[3], "<REDACTED>", False)
    # The source may already be redacted. The full-match checks above retain such
    # markers as written; no attempt is made to reconstruct their original values.
    if raw.startswith(("<", "[")) and raw.endswith((">", "]")):
        return replacement
    end = len(raw)
    while end and raw[end - 1] in ")]}|":
        end -= 1
        candidate = raw[:end]
        if public_credential_example(candidate):
            return candidate + raw[end:]
        if candidate.startswith(("<", "[")) and candidate.endswith((">", "]")):
            return replacement + raw[end:]
    value, suffix = raw[:end], raw[end:]
    # An unquoted value may contain a pipe. Retain the separator but redact each
    # unknown part, so a credential suffix cannot survive as a table cell.
    if "|" in value:
        return "|".join(redact_credential_value(part, replacement, False) if part else "" for part in value.split("|")) + suffix
    if raw.startswith("`"):
        return "`" + replacement + suffix
    return replacement + suffix


def mapping(value):
    return value if isinstance(value, dict) else {}


def items(value):
    return value if isinstance(value, list) else []


def subset(value, keys):
    return {key: mapping(value)[key] for key in keys if key in mapping(value)}


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def safe_url(value, official=False):
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not host or parsed.username or parsed.password or parsed.query:
            return None
        if not re.fullmatch(r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", host) or host.endswith((".localhost", ".local", ".internal")):
            return None
        if official and (host != "openrouter.ai" or not parsed.path.startswith("/docs/") or parsed.port is not None):
            return None
        return value
    except ValueError:
        return None


def sanitize(value, identifiers=()):
    """Use existing evidence redaction, then remove internal IDs and prompt fields.

    Retain simulated numeric tool facts, redact non-simulated private fields.
    A bounded preview is sufficient for arbitrary tool payloads.
    """
    identities = sorted({str(x) for x in identifiers if x and len(str(x)) >= 3}, key=len, reverse=True)

    # Pre-redact credential assignments with Markdown-aware token boundaries,
    # then shield ONLY the safe projection from the shared broad text regexes.
    # In particular, a closing backtick or table pipe is not a credential value.
    env_call = r"os\.(?:getenv\(\s*[\"'][^\"'\r\n]*[\"']\s*\)|environ\[\s*[\"'][^\"'\r\n]*[\"']\s*\])"
    quoted = r"(?:\"(?:\\.|[^\"\\\r\n])*\"|'(?:\\.|[^'\\\r\n])*'|`[^`\r\n]*`)"
    boundary = r"(?=$|[\s,;|`\"')\]}])"
    atom = rf"(?:{env_call}{boundary}|<[^>\r\n]*>{boundary}|\[[^\]\r\n]*\]{boundary}|{quoted}|`?[^\s,;`\"']+)"
    assignment = re.compile(
        rf"(?P<prefix>(?<!\w)(?:[A-Za-z0-9_-]+[_-])?(?:api[_ -]?key|password|secret|token|authorization|cookie|credential|request_id|conv_id|user_id|account[_ -]?id|account[_ -]?number)\b[\"']?[ \t]*[=:][ \t]*)"
        rf"(?P<value>(?:Bearer|Basic)[ \t]+{atom}|{atom})", re.I
    )
    replacements = {}

    def shield(safe_text):
        marker = f"\ue000MD_SAFE_{len(replacements)}\ue001"
        replacements[marker] = safe_text
        return marker

    def protect_assignment(match):
        prefix = credential_redact(match["prefix"])
        prefix = re.sub(r"(?i)\b(?:sk-[A-Za-z0-9_-]{6,}|gh[pousr]_[A-Za-z0-9_-]+|github_pat_[A-Za-z0-9_-]+)\b", "[REDACTED]", prefix)
        is_auth_header = bool(re.search(r"authorization\b[\"']?[ \t]*[=:][ \t]*$", prefix, re.I))
        raw = match["value"]
        if is_auth_header and raw.lower() in ("bearer", "basic"):
            return shield(prefix + raw)
        return shield(prefix + redact_credential_value(raw, allow_scheme=is_auth_header))

    def protect_text(obj):
        if isinstance(obj, dict):
            return {key: protect_text(val) for key, val in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [protect_text(x) for x in obj]
        if isinstance(obj, str):
            # Preserve structured key-based redaction for JSON-encoded tool data.
            if obj.lstrip().startswith(("{", "[")):
                try:
                    decoded = json.loads(obj)
                    if isinstance(decoded, (dict, list)):
                        return json.dumps(protect_text(decoded), ensure_ascii=False)
                except ValueError:
                    pass
            if PUBLIC_ERROR_TEXT in obj:
                obj = obj.replace(PUBLIC_ERROR_TEXT, shield(PUBLIC_ERROR_TEXT))
            return assignment.sub(protect_assignment, obj)
        return obj

    def scrub(obj):
        if isinstance(obj, dict):
            result = {}
            for key, val in obj.items():
                if PRIVATE_KEY.search(str(key)) or re.search(r"thinking|reasoning|chain.of.thought|systemprompt|developerprompt|hidden.content|^(?:messages|requestId|convId|conversationId|userId|clientRequestId|recordId|toolUseId)$", str(key), re.I):
                    continue
                result[scrub(str(key))] = scrub(val)
            return result
        if isinstance(obj, list):
            return [scrub(x) for x in obj]
        if isinstance(obj, str):
            if obj.lstrip().startswith(("{", "[")):
                try:
                    decoded = json.loads(obj)
                    if isinstance(decoded, (dict, list)):
                        return json.dumps(scrub(decoded), ensure_ascii=False)
                except ValueError:
                    pass
            for identity in identities:
                if len(identity) >= 8:
                    obj = obj.replace(identity, "[本地标识]")
                else:
                    obj = re.sub(r"(?<![\w-])" + re.escape(identity) + r"(?![\w-])", "[本地标识]", obj)
            obj = re.sub(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", "[标识已脱敏]", obj)
            obj = re.sub(r"\b(?:e2e|a8-accept)-[0-9a-fA-F-]{16,}(?:-[A-Za-z0-9]+)?\b", "[标识已脱敏]", obj)
            obj = re.sub(r"(?i)\b(?:sk-[A-Za-z0-9_-]{6,}|gh[pousr]_[A-Za-z0-9_-]+|github_pat_[A-Za-z0-9_-]+)\b", "[REDACTED]", obj)
            obj = re.sub(r"(?is)-----BEGIN [^-\r\n]*PRIVATE KEY-----.*?(?:-----END [^-\r\n]*PRIVATE KEY-----|\Z)", "[私钥已脱敏]", obj)
            obj = re.sub(r"(?i)(\b(?:api[_ -]?key|password|secret|authorization|access[_ -]?token|session[_ -]?token|cookie|request_id|conv_id|user_id|account[_ -]?id|account[_ -]?number)\b\s*[=:]\s*[\"']?)[^\s,;|`\"'}<>]+", r"\1[REDACTED]", obj)
            obj = re.sub(r"(?i)(?:[A-Z]:[\\/](?:Users|AgentProjects)[\\/])[^\r\n\"'<>]+", "[本机路径已脱敏]", obj)
            obj = re.sub(r"(?is)<(?:system|system_prompt|developer|developer_prompt)\b[^>]*>.*?(?:</(?:system|system_prompt|developer|developer_prompt)\s*>|\Z)", "[内部指令已隐藏]", obj)
            obj = re.sub(r"(?is)```(?:system_prompt|developer_prompt|system|thinking|reasoning|analysis)\b.*?(?:```|\Z)", "[内部指令已隐藏]", obj)
            for marker, safe_text in replacements.items():
                if marker in obj:
                    obj = obj.replace(marker, safe_text)
            for identity in identities:
                if len(identity) >= 8:
                    obj = obj.replace(identity, "[本地标识]")
                else:
                    obj = re.sub(r"(?<![\w-])" + re.escape(identity) + r"(?![\w-])", "[本地标识]", obj)
            return obj
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj if obj is None or isinstance(obj, (int, float, bool)) else None

    return scrub(evidence_clean(protect_text(value)))


def blob(record, reference):
    """A complete, content-hash-verified blob or None. No truncated previews."""
    ref = mapping(reference)
    digest = ref.get("ref")
    if not ref.get("available") or ref.get("truncated") or not isinstance(digest, str) or not HEX.fullmatch(digest):
        return None
    obj = mapping(mapping(record.get("blobs")).get(digest))
    if obj.get("truncated") or "content" not in obj:
        return None
    content = obj["content"]
    actual = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return content if actual == digest else None


def read_evidence(directory, request_id, pointer=None, expected_sha=None, enabled=True, wait_seconds=2):
    if not enabled:
        return None, "客户端未读取 Evidence"
    if not isinstance(request_id, str) or not request_id:
        return None, "缺少 request_id"
    expected_id = hashlib.sha256(request_id.encode()).hexdigest()
    pointer = mapping(pointer)
    if pointer.get("record_id") and pointer["record_id"] != expected_id:
        return None, "Evidence 指针与请求哈希不一致"
    if pointer.get("status") == "unavailable" and not pointer.get("record_id"):
        return None, "服务端未采集 Evidence（受控身份或初始化限制）"
    path = directory / (expected_id + ".json")
    if path.resolve().parent != directory.resolve():
        return None, "Evidence 路径越界"
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            raw = path.read_bytes()
            if expected_sha is not None and hashlib.sha256(raw).hexdigest() != expected_sha:
                return None, "Evidence 文件 SHA-256 与已保存验收记录不一致"
            record = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(record, dict) or record.get("request_id") != request_id or record.get("version") != "evidence-v1":
                return None, "Evidence 内容标识或版本不一致"
            if not isinstance(record.get("events"), list) or not isinstance(record.get("blobs"), dict):
                return None, "Evidence 结构不完整"
            integrity = "请求及文件引用一致" + ("，历史文件 SHA-256 一致" if expected_sha else "，服务无独立文件 SHA-256")
            return record, ("完整记录" if record.get("complete") else "部分记录") + " · " + integrity
        except (OSError, ValueError, UnicodeError):
            if time.monotonic() >= deadline:
                return None, "未采集或本地 Evidence 文件不可读（已有限轮询）"
            time.sleep(min(0.15, max(0, deadline - time.monotonic())))


def parse_json_object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return mapping(value)


def performance_data(chat):
    performance = mapping(chat.get("performance"))
    calls = [mapping(c) for c in items(performance.get("llm_calls")) if isinstance(c, dict)]
    aggregate = mapping(performance.get("llm"))
    count = len(calls) if "llm_calls" in performance and isinstance(performance["llm_calls"], list) else number(aggregate.get("calls"))
    totals, coverage = {}, {}
    for key in TOKEN_FIELDS:
        if calls:
            values = [number(c.get(key)) for c in calls]
            known = [v for v in values if v is not None]
            totals[key] = sum(known) if known else None
            coverage[key] = len(known)
        elif count == 0:
            totals[key], coverage[key] = 0, 0
        else:
            totals[key] = number(aggregate.get(key))
            coverage[key] = None  # Aggregate usage_reported_calls is not field-specific coverage.
    return {"calls": [subset(c, ("stage", "model", "status", "latency_ms", *TOKEN_FIELDS)) for c in calls],
            "count": count, "tokens": totals, "coverage": coverage,
            "stages_ms": {key: number(val) for key, val in mapping(performance.get("stages_ms")).items()},
            "events": {key: number(val) for key, val in mapping(performance.get("events")).items()},
            "http_status": chat.get("status")}


def summarize_tool_counts(trace, tools, loops):
    def counter(key):
        values = [number(loop.get(key)) for loop in loops]
        if loops and all(value is not None for value in values):
            return sum(values)
        if trace is not None and not tools and not loops and trace.get("status") == "success":
            return 0
        return None
    return {"tool_requests": counter("tool_requests"), "tool_executions": counter("tool_executions"),
            "duplicate_reuses": counter("duplicate_reuses"), "tool_records": len(tools) if trace is not None or tools else None,
            "rag_calls": sum(t.get("tool_name") == "search_knowledge_base" for t in tools) if trace is not None or tools else None}


def parse_turn(chat, trace, evidence, *, question, ordinal, session_alias, same_session, identifiers=(),
               http_status=None, http_ms=None, trace_status="未获取", evidence_status="未获取", status=None, error=None, label=None):
    """Trace and evidence inputs are already bound to the same request by the caller."""
    trace_fields = mapping(trace)
    classification = subset(trace_fields.get("intent_classification"), INTENT_FIELDS)
    if not classification.get("primary_intent") and chat.get("intent"):
        classification["primary_intent"] = chat["intent"]
    if "confidence" not in classification and "intent_confidence" in chat:
        classification["confidence"] = chat["intent_confidence"]
    perf = performance_data(chat)
    call_rows = items(trace_fields.get("tool_calls"))
    loops = [subset(t, LOOP_FIELDS) for t in call_rows if mapping(t).get("event") == "agent_loop_control"]
    trace_tools = [t for t in call_rows if isinstance(t, dict) and t.get("tool_name") and not t.get("event")]
    events = sorted([e for e in items(mapping(evidence).get("events")) if isinstance(e, dict) and type(e.get("seq")) is int], key=lambda e: e["seq"])
    captured_classification = next((e for e in events if e.get("event") == "classification_summary"), {})
    for target, source in (("intent_strategy", "strategy"), ("classification_source", "source"), ("primary_intent", "primary"), ("cache_hit", "cache_hit"), ("latency_ms", "latency_ms"), ("model_calls", "model_calls")):
        if target not in classification and source in captured_classification:
            classification[target] = captured_classification[source]
    for name in ('protocol_version', 'classification_status', 'clarification_required', 'effective_active_intents'):
        if name not in classification and name in captured_classification:
            classification[name] = captured_classification[name]
    model_input = [e for e in events if e.get("event") == "model_input"]
    model_usage = [e for e in events if e.get("event") == "model_usage"]
    evidence_tools = [e for e in events if e.get("event") == "tool_result"]
    rag_events = [e for e in events if e.get("event") == "rag_return"]
    key = lambda event: (event.get("agent_type"), event.get("tool_use_id"))
    matched = set()
    tools, associations, rag = [], {}, []

    # Merge by confident role + tool-use identity. Retain unmatched Trace or Evidence rows.
    for row in trace_tools:
        matches = [e for e in evidence_tools if key(e) == key(row) and e.get("tool_use_id") and e.get("seq") not in matched]
        event = matches[0] if len(matches) == 1 else None
        if event:
            matched.add(event["seq"])
        tools.append((row, event))
    tools.extend(({}, event) for event in evidence_tools if event["seq"] not in matched)
    recorded_keys = {key(event or row) for row, event in tools}
    for event in rag_events:
        if key(event) not in recorded_keys and event.get("tool_use_id"):
            tools.append((subset(event, ("agent_type", "tool_name", "tool_use_id")), None))
            recorded_keys.add(key(event))
    projected_tools = []
    for index, (row, event) in enumerate(tools, 1):
        event = event or {}
        alias = f"T{index:02d}"
        role = event.get("agent_type", row.get("agent_type"))
        name = event.get("tool_name", row.get("tool_name"))
        result = blob(evidence, event.get("result")) if evidence and event else None
        params = blob(evidence, event.get("parameters")) if evidence and event else None
        if params is None:
            params = row.get("input")
        wire = blob(evidence, event.get("wire_content")) if evidence and event else None
        wire_ref = mapping(event.get("wire_content")).get("ref")
        confirmed = []
        if wire is not None and wire_ref and event.get("tool_use_id"):
            for call in model_input:
                if call.get("agent_type") != role or call["seq"] <= event["seq"]:
                    continue
                for item in items(call.get("evidence")):
                    ref = mapping(item).get("content")
                    if item.get("tool_use_id") == event.get("tool_use_id") and mapping(ref).get("ref") == wire_ref and blob(evidence, ref) is not None:
                        confirmed.append({"call_id": call.get("call_id"), "model_round": call.get("model_round"), "is_error": item.get("is_error")})
                        associations.setdefault(call["seq"], []).append(alias)
                        break
        record = {"alias": alias, "agent_type": role, "tool_name": name, "model_round": event.get("model_round"),
                  "seq": event.get("seq"), "parameters": params, "result": result,
                  "input_links": confirmed, "association_observed": bool(event and wire is not None),
                  "observation": "Execution + Evidence" if row and event else "Evidence" if event else "Execution Trace",
                  **subset(row, TOOL_FLAGS), **subset(event, TOOL_FLAGS)}
        if name == "search_knowledge_base":
            matching_rag = [e for e in rag_events if key(e) == key(event or row) and (not event or e["seq"] < event["seq"])]
            returned = matching_rag[-1] if matching_rag else {}
            if not event and returned:
                record["observation"] = "RAG return 已记录；工具结果/后续模型关联未确认"
            ranked = blob(evidence, returned.get("ranked_items")) if returned and evidence else None
            query = blob(evidence, returned.get("query")) if returned and evidence else None
            result_data = parse_json_object(result)
            rank_source = "rag_return" if ranked is not None else "未捕获检索结果"
            if ranked is None and isinstance(result_data.get("results"), list):
                ranked = [{"rank": i, "item": doc} for i, doc in enumerate(result_data["results"], 1)]
                rank_source = "tool_result 列表实际顺序"
            wire_docs = items(parse_json_object(wire).get("results")) if confirmed else []
            documents = []
            for ranked_item in items(ranked):
                item = mapping(mapping(ranked_item).get("item"))
                document = subset(item, ("title", "section_path", "chunk_id", "source_document_id", "rrf_score", "branches", "content"))
                document["rank"] = mapping(ranked_item).get("rank")
                document["source_url"] = safe_url(item.get("source_url") or item.get("source"), official=True)
                document["in_model_input"] = (any(isinstance(d, dict) and d.get("chunk_id") == item.get("chunk_id") and d.get("content") == item.get("content") for d in wire_docs) if confirmed and item.get("chunk_id") else None)
                documents.append(document)
            rag.append({"tool": alias, "agent_type": role, "model_round": event.get("model_round"),
                        "query": query if query is not None else result_data.get("query", mapping(params).get("query")),
                        "top_k": returned.get("top_k", result_data.get("top_k", mapping(params).get("top_k"))),
                        "retrieval_mode": returned.get("retrieval_mode", result_data.get("retrieval_mode")),
                        "latency_ms": record.get("latency_ms"), "cached": returned.get("cached", record.get("cached")),
                        "reranked": returned.get("reranked", record.get("reranked")), "degraded": returned.get("degraded", record.get("degraded")),
                        "success": returned.get("success", record.get("result_success")), "source": rank_source,
                        "result_count": len(documents) if ranked is not None else None, "documents": documents})
            # Avoid storing the same full retrieved text twice.
            record["result"] = {k: v for k, v in result_data.items() if k != "results"} if result_data else None
        projected_tools.append(record)

    # Model steps are joined by observed call_id; no fabricated inter-agent ordering.
    model_steps = []
    for event in model_input:
        matches = [u for u in model_usage if u.get("call_id") == event.get("call_id") and u.get("stage") == event.get("stage") and u["seq"] > event["seq"]]
        usage = matches[0] if len(matches) == 1 else {}
        stage_models = {c.get("model") for c in perf["calls"] if c.get("stage") == event.get("stage") and c.get("model")}
        model_steps.append({**subset(event, ("agent_type", "model_round", "stage", "call_id", "seq", "elapsed_ms", "tool_names", "tool_choice")),
                            **subset(usage, ("status", "latency_ms", "usage", "stop_reason")),
                            "model": next(iter(stage_models)) if len(stage_models) == 1 else None,
                            "input_tools": list(dict.fromkeys(associations.get(event["seq"], [])))})
    skills = [subset(e, ("agent_type", "model_round", "name", "truncated", "seq", "status")) for e in events if e.get("event") in ("skill_injected", "skills_status")]
    answers = [{**subset(e, ("agent_type", "model_round", "status", "seq")), "answer": blob(evidence, e.get("answer"))} for e in events if e.get("event") == "agent_answer"]
    composer_input = next((e for e in events if e.get("event") == "composer_input"), {})
    prompt = blob(evidence, composer_input.get("prompt")) if evidence and composer_input else None
    composer_candidates = next((e for e in events if e.get("event") == "composer_candidates"), {})
    candidates = []
    for candidate in items(composer_candidates.get("agents")):
        answer = blob(evidence, candidate.get("answer"))
        included = candidate.get("agent_type") in items(composer_input.get("agents"))
        candidates.append({**subset(candidate, ("agent_type", "success", "status")), "answer": answer,
                           "received_by_composer": (bool(included and answer and answer in prompt) if isinstance(prompt, str) and isinstance(answer, str) else None)})
    composer = None
    if composer_candidates or composer_input or chat.get("supporting_agents") or any(c.get("stage") == "composer" for c in perf["calls"]):
        composer = {"candidates": candidates, "input_agents": composer_input.get("agents"),
                    "events": [{**subset(e, ("event", "reason", "fallback", "output_truncated", "seq")),
                                "answer": blob(evidence, e.get("answer"))} for e in events if e.get("event") in ("composer_output", "composer_skipped", "composer_fallback")],
                    "calls": [c for c in perf["calls"] if c.get("stage") == "composer"]}
    final_links = list(dict.fromkeys(url for raw in re.findall(r"https://[^\s<>\]\)\"']+", str(chat.get("response", ""))) if (url := safe_url(raw.rstrip(".,，。；;"), official=True))))

    agent = subset(chat, ("primary_agent", "supporting_agents", "agent_types", "agent_type", "escalated", "routing_reason", "routing_confidence"))
    if "escalated" not in agent:
        agent["escalated"] = trace_fields.get("escalated")
    agent["reported_tool_names"] = chat.get("tools_used", trace_fields.get("tools_used"))
    agent["observed_executing_roles"] = list(dict.fromkeys(r.get("agent_type") for r in loops + model_steps + projected_tools if r.get("agent_type")))
    agent["fallback_events"] = [subset(r, ("from_agent", "to_agent", "success")) for r in call_rows if mapping(r).get("event") == "agent_fallback"]
    all_ids = list(identifiers) + [chat.get("request_id"), chat.get("conv_id")] + [e.get("tool_use_id") for e in trace_tools + evidence_tools + rag_events]
    return sanitize({"ordinal": ordinal, "case_label": label, "session_alias": session_alias, "same_session": same_session,
                     "question": question, "answer": chat.get("response"), "status": status or chat.get("status") or "unknown",
                     "error": error, "http_status": http_status, "http_ms": http_ms, "server_ms": chat.get("latency_ms"),
                     "agent": agent,
                     "intent": classification, "deadline": subset(trace_fields.get("request_budget"), ("total_ms", "remaining_work_ms", "finalization_reserve_ms", "exhausted_stages", "exhausted")),
                     "trace_status": trace_status, "evidence_status": evidence_status, "evidence_complete": mapping(evidence).get("complete"),
                     "tools": projected_tools, "loops": loops, "counts": summarize_tool_counts(trace, projected_tools, loops),
                     "performance": perf, "skills": skills, "model_steps": model_steps, "agent_answers": answers, "rag": rag,
                     "final_links": final_links, "composer": composer, "retryable": chat.get("retryable"),
                     "error_code": chat.get("error_code"), "profile_update_status": chat.get("profile_update_status")}, all_ids)
