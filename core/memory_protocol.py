"""Bounded, independently validated additions to structured request understanding."""
import re

PROFILE_FIELDS = (
    "operating_system", "programming_language", "sdk", "code_language",
    "response_language", "answer_style", "answer_format",
)
RESPONSE_STATUSES = {"answered", "needs_information", "failed", "cancelled", "escalated"}
FEEDBACK = {"resolved", "still_failing"}
EVENT_ACTIONS = FEEDBACK | {"cancelled", "continued", "corrected"}


def safe_text(value, limit):
    if not isinstance(value, str):
        raise ValueError("expected_text")
    from core.redaction import redact
    value = redact(value).strip()
    value = re.sub(r'(?i)(api[_ -]?key|password|secret|authorization|access[_ -]?token|密码|密钥|验证码)(["\']?\s*[:=：]\s*)[^\s,;]+',
                   r'\1\2[REDACTED]', value)
    value = re.sub(r'(?i)\b(?:sk-[a-z0-9_-]{6,}|gh[pousr]_[a-z0-9_-]{8,}|github_pat_[a-z0-9_-]+)\b',
                   '[REDACTED]', value)
    return value.encode("utf-8", errors="ignore").decode("utf-8")[:limit]


def profile_patch(value, message):
    """Validate only this user's explicit statements. Invalid fields are ignored."""
    value = value if isinstance(value, dict) else {}
    stable = bool(re.search(r"以后|今后|长期|总是|请记住|偏好|我(?:更)?喜欢|我(?:正在|一直|主要|平时)?(?:使用|用|写)|我的.{0,8}(?:是|为)|\b(?:always|prefer|remember|I use|I am using)\b", message, re.I))
    temporary = bool(re.search(r"这次|本次|仅此次|只在这次|for this (?:request|answer)|this time", message, re.I))
    forget = bool(re.search(r"忘记|删除.{0,8}(?:偏好|记忆)|不再记|forget|clear.{0,12}preference", message, re.I))
    if temporary or not (stable or forget):
        return {}
    result = {}
    field_hints = {
        "operating_system": r"系统|windows|linux|macos|ubuntu|operating system",
        "programming_language": r"开发|编程|语言|python|javascript|java|typescript|language",
        "sdk": r"sdk",
        "code_language": r"代码|示例|code|example",
        "response_language": r"中文|英文|英语|回答语言|chinese|english|language",
        "answer_style": r"简洁|详细|简短|风格|concise|detail|style",
        "answer_format": r"格式|列表|分点|表格|format|bullet|table",
    }
    aliases = {"concise": r"简洁|简短|concise|brief", "detailed": r"详细|detailed",
               "structured": r"结构化|分点|structured", "chinese": r"中文|chinese",
               "english": r"英文|英语|english", "bullets": r"分点|列表|bullets", "table": r"表格|table"}
    for field in PROFILE_FIELDS:
        shorthand_code_preference = field == "code_language" and re.search(
            r"(?:以后|今后|优先|prefer|always).{0,20}(?:python|javascript|typescript|java\b|c\+\+|c#|golang|rust|ruby|php|swift|kotlin|matlab|sql|powershell|bash|scala|\bgo\b|\br\b)",
            message, re.I)
        if field not in value or not (re.search(field_hints[field], message, re.I) or shorthand_code_preference):
            continue
        item = value[field]
        if item is None:
            if forget:
                result[field] = None
            continue
        if not isinstance(item, str) or not item.strip() or len(item) > 80:
            continue
        if field == 'sdk':
            name = re.escape(item.strip())
            if not (re.search(r'SDK|客户端|client', item, re.I) and re.search(name, message, re.I)) and not re.search(
                    name + r'\s*(?:SDK|客户端|client)|(?:SDK|客户端|client)\s*(?:为|是|[:：])?\s*' + name, message, re.I):
                continue
        if re.search(aliases.get(item.strip().lower(), re.escape(item.strip())), message, re.I):
            result[field] = safe_text(item, 80)
    # Narrow evidence-based recovery for explicit named example languages and
    # SDK names. A platform mentioned elsewhere in the sentence is not an SDK.
    languages = r'Python|JavaScript|TypeScript|Java|C\+\+|C#|Golang|Rust|Ruby|PHP|Swift|Kotlin|MATLAB|SQL|PowerShell|Bash|Scala|Go|R'
    if not forget and not re.search(r'不要|不用|不再|不使用|don\'t|do not|never', message, re.I):
        explicit = [match.group(1) or match.group(2) for match in re.finditer(
            r'(?<![A-Za-z0-9_])(' + languages + r')(?=\s*(?:代码|示例|例子|code|example))|(?:代码|示例|例子|code|example)(?:\s*(?:用|使用|为|in|using))?\s*(' + languages + r')(?![A-Za-z0-9_])', message, re.I)]
        if len({x.casefold() for x in explicit}) == 1:
            result['code_language'] = safe_text(explicit[0], 80)
            if not re.search(r'我(?:平时|目前|主要|正在|一直)?(?:用|使用|写|开发)|编程语言|开发语言|\bI (?:use|program|write)\b', message, re.I):
                result.pop('programming_language', None)
        sdk_names = re.findall(r'(?<![A-Za-z0-9_])(OpenAI|Anthropic|Azure|Google|Python|JavaScript|TypeScript|Node\.js|Java|Go|Ruby|PHP|C#|\.NET)\s+SDK(?![A-Za-z0-9_])', message, re.I)
        if len({x.casefold() for x in sdk_names}) == 1:
            result['sdk'] = safe_text(sdk_names[0] + ' SDK', 80)
    return result


def apply_profile(current, patch):
    result = {key: value for key, value in (current or {}).items()
              if key in PROFILE_FIELDS and isinstance(value, str)}
    for key, value in patch.items():
        if key not in PROFILE_FIELDS or (value is not None and (not isinstance(value, str) or len(value)>80)):
            continue
        if value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


def event_updates(value):
    if not isinstance(value, list):
        return []
    result = []
    for row in value[:8]:
        if (not isinstance(row, dict) or not isinstance(row.get("action"), str)
                or row["action"] not in EVENT_ACTIONS):
            continue
        target = {k: safe_text(row[k], 100) for k in ("event_id", "source_turn", "intent")
                  if isinstance(row.get(k), str) and row[k].strip()}
        if type(row.get("source_turn")) is int:
            target["source_turn"] = str(row["source_turn"])
        if not target:
            continue
        entities = row.get("entities", [])
        if not isinstance(entities, list) or any(not isinstance(v, str) for v in entities):
            continue
        result.append({**target, "action": row["action"], "entities": [safe_text(v, 80) for v in entities[:8]]})
    return result


def history_question(message):
    """Narrow fallback for explicit questions about the user's own history/profile."""
    reference = re.search(
        r"(?:我|我们|之前|此前|刚才).{0,18}(?:遇到过|讨论过|说过|提到过|提过|使用的是什么|用的是什么|回答偏好|记得|回顾)|"
        r"(?:what|which).{0,45}(?:did I|my previous|my preference|my operating system)",
        message, re.I)
    # A reference alone may be an explicit correction or feedback, which must
    # reach event_updates. Only a question or request to recall is read-only.
    return bool(reference and re.search(
        r"[?？]|什么|哪些|哪[个种些]|多少|是否|吗[。！!\s]*$|回顾|告诉我|列出|"
        r"\b(?:what|which|recap|remind me|tell me|list)\b", message, re.I))


def matching_terms(text):
    """Literal words, codes and Chinese character bigrams for local recall."""
    text = text.lower()
    terms = set(re.findall(r"[a-z][a-z0-9_.+-]{1,}|\b\d{2,}\b", text))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        terms.update(run[i:i+2] for i in range(len(run)-1))
    return terms - {"之前", "此前", "我的", "一下", "什么", "哪些", "问题", "用户", "回答", "已经", "请问", "需要"}
