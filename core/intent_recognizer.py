"""ModelDesk S2 意图识别，默认结构化分类并在失败时依次使用本地 BGE 与 Pattern。兼容可选 legacy 融合策略。"""
import asyncio
import math
import hashlib
import json
import logging
import os
import re
import time
import copy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.llm_utils import create_message, extract_text_content
from core import memory_trace

logger = logging.getLogger(__name__)


class IntentCategory(Enum):
    QUERY      = "query"       # 查询信息
    COMPLAINT  = "complaint"   # 投诉不满
    REQUEST    = "request"     # 请求操作
    GREETING   = "greeting"    # 问候
    ESCALATION = "escalation"  # 要求升级/转人工
    TECHNICAL  = "technical"   # 技术问题
    BILLING    = "billing"     # Credits、预算及费用
    ACCOUNT    = "account"     # 账户管理
    FEEDBACK   = "feedback"    # 正面反馈
    ORDER_STATUS = "order_status"        # 历史意图兼容
    LOGISTICS = "logistics"              # 历史意图兼容
    REFUND = "refund"                    # 历史意图兼容
    INVOICE = "invoice"                  # 发票
    PAYMENT_ISSUE = "payment_issue"      # 支付/扣款异常
    ACCOUNT_SECURITY = "account_security" # 账户安全
    TECHNICAL_LOGIN = "technical_login"  # API认证；保留历史值
    TECHNICAL_CRASH = "technical_crash"  # API错误；保留历史值
    HUMAN_HANDOFF = "human_handoff"      # 转人工
    API_INTEGRATION = "api_integration"
    RATE_LIMIT = "rate_limit"
    USAGE_QUERY = "usage_query"
    OTHER      = "other"


class UrgencyLevel(Enum):
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4


@dataclass
class IntentResult:
    intent:     IntentCategory
    confidence: float
    urgency:    UrgencyLevel
    intent_group: str
    entities:   Dict[str, List[str]]   # 从消息中提取的实体
    reasoning:  str
    latency_ms: float
    source_scores: Dict[str, float] = field(default_factory=dict)
    embedding_source: str = "local-ngram"
    intent_strategy: str = "legacy"
    structured_valid: bool = False
    secondary_intents: List[str] = field(default_factory=list)
    protocol_version: Optional[str] = None
    classification_status: str = "legacy"
    clarification_required: bool = False
    classification_stop_reason: Optional[str] = None
    validation_diagnostic: Dict[str, Any] = field(default_factory=dict)
    classification_source: str = "legacy_fusion"
    fallback: bool = False
    fallback_reason: Optional[str] = None
    cache_hit: bool = False
    model_calls: int = 0
    usage: Dict[str, Any] = field(default_factory=dict)
    embedding_similarity: Optional[float] = None
    fallback_attempts: List[Dict[str, Any]] = field(default_factory=list)
    profile_patch: Dict[str, Any] = field(default_factory=dict)
    event_updates: List[Dict[str, Any]] = field(default_factory=list)
    memory_routing_adjustment: Optional[str] = None


# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────
def _load_definitions():
    path = Path(__file__).resolve().parents[1] / 'config' / 'intents.json'
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    definitions = {}
    for row in config['intents']:
        category = IntentCategory(row['value'])
        IntentCategory(row['group'])
        if category in definitions or not isinstance(row['active'], bool):
            raise ValueError('Invalid or duplicate intent definition')
        if row['few_shot'] is not None and row['few_shot'] not in row['examples']:
            raise ValueError('Few-shot must explicitly reference a representative example')
        if not row['active'] and (row['examples'] or row['patterns'] or row['few_shot']):
            raise ValueError('Historical intents cannot supply classifier candidates')
        definitions[category] = row
    if set(definitions) != set(IntentCategory):
        raise ValueError('Every current and historical enum requires a definition')
    return config, definitions


_INTENT_CONFIG, _DEFINITIONS = _load_definitions()
ONTOLOGY_VERSION = _INTENT_CONFIG['version']
ACTIVE_INTENTS = frozenset(cat for cat, row in _DEFINITIONS.items() if row['active'])
HISTORICAL_INTENTS = frozenset(IntentCategory) - ACTIVE_INTENTS
_TEMPLATES = {cat: list(row['examples']) for cat, row in _DEFINITIONS.items()
              if cat in ACTIVE_INTENTS and row['examples']}
_SPECIFIC_INTENTS = {cat for cat, row in _DEFINITIONS.items() if cat in ACTIVE_INTENTS and row['specific']}

_GENERIC_INTENTS = {
    IntentCategory.QUERY,
    IntentCategory.BILLING,
    IntentCategory.TECHNICAL,
    IntentCategory.ACCOUNT,
    IntentCategory.ESCALATION,
}

_INTENT_GROUPS = {cat: IntentCategory(row['group']) for cat, row in _DEFINITIONS.items()}


def _active_category(value):
    try:
        category = value if isinstance(value, IntentCategory) else IntentCategory(value)
    except (ValueError, TypeError):
        return IntentCategory.OTHER
    return category if category in ACTIVE_INTENTS else IntentCategory.OTHER

# 紧急关键词
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["紧急", "emergency", "urgent", "asap", "立刻"],
    UrgencyLevel.HIGH:     ["今天", "马上", "尽快", "hurry", "now"],
    UrgencyLevel.MEDIUM:   ["这周", "soon", "快点"],
}


def _cosine(a: List[float], b: List[float]) -> float:
    """纯 Python 余弦相似度，不依赖 numpy。"""
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class IntentRecognizer:
    """结构化识别当前有效任务，使用 Anthropic Messages 兼容客户端。
    发布配置共享本地 BGE 模型用于分类后备；可选 legacy 策略使用融合投票。
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        confidence_threshold: float = 0.5,
        strategy: Optional[str] = None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client    = AsyncAnthropic(**kwargs)
        self.model     = model
        self.strategy = strategy or os.getenv('MODELDESK_INTENT_STRATEGY', 'structured')
        if self.strategy not in {'legacy', 'structured'}:
            raise ValueError('MODELDESK_INTENT_STRATEGY must be legacy/structured')
        self._fallback_embedding = None
        self.threshold = confidence_threshold
        from core.intent_embedding import IntentEmbedding
        self._embedding = IntentEmbedding()
        embedding_enabled = os.getenv('INTENT_EMBEDDING_ENABLED', 'true').strip().lower()
        if embedding_enabled not in {'true', 'false', '1', '0', 'yes', 'no', 'on', 'off'}:
            raise ValueError('INTENT_EMBEDDING_ENABLED 必须为 true/false')
        self._embedding_enabled = embedding_enabled in {'true', '1', 'yes', 'on'}
        self._cache: Dict[str, IntentResult] = {}
        self._cache_expiries: Dict[str, float] = {}
        self.cache_hits   = 0
        self.cache_misses = 0

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    async def recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        state: Optional[Dict[str, Any]] = None,
    ) -> IntentResult:
        """
        识别用户意图。

        history 格式：[{"role": "user"/"assistant", "content": "..."}]
        """
        key = self._cache_key(message, history, state)
        if key in self._cache and time.monotonic() < self._cache_expiries.get(key, 0):
            self.cache_hits += 1
            cached = copy.deepcopy(self._cache[key])
            cached.cache_hit = True
            cached.model_calls = 0
            cached.usage = {}
            cached.latency_ms = 0.
            # Cached routing may be reused; don't replay historical mutations.
            cached.profile_patch = {}
            cached.event_updates = []
            return cached
        self.cache_misses += 1

        t0 = time.monotonic()
        if getattr(self, 'strategy', 'legacy') == 'structured':
            result = await self._recognize_structured(message, history, state)
            # Do not let degraded predictions conceal provider recovery.
            if not result.fallback and not result.profile_patch and not result.event_updates:
                self._save_cache(key, result, 300)
            return result

        # LLM 和向量分支并行；provider=local 仍参与向量投票。
        llm_task = asyncio.create_task(self._llm_recognize(message, history))
        emb_task = asyncio.create_task(self._embedding_recognize(message)) if self._embedding_enabled else None
        pat      = self._pattern_recognize(message)

        if emb_task:
            llm, emb = await asyncio.gather(llm_task, emb_task)
        else:
            llm = await llm_task
            emb = {"intent": IntentCategory.OTHER, "confidence": 0.0, "source": "disabled"}

        intent, confidence, source_scores = self._vote(llm, emb, pat)
        entities = self._extract_entities(message)
        urgency  = self._urgency(message, intent)

        result = IntentResult(
            intent=intent,
            confidence=confidence,
            urgency=urgency,
            intent_group=self._intent_group(intent),
            entities=entities,
            reasoning=llm.get("reasoning", ""),
            latency_ms=(time.monotonic() - t0) * 1000,
            source_scores=source_scores,
            embedding_source=emb.get("source", "unavailable"),
            model_calls=1,
        )

        # LRU 缓存
        if len(self._cache) >= 1000:
            for k in list(self._cache)[:500]:
                del self._cache[k]
                self._cache_expiries.pop(k, None)
        self._cache[key] = result
        self._cache_expiries[key] = time.monotonic() + (60 if result.embedding_source == "local-ngram" and self._embedding.enabled else 300)
        return result

    def _save_cache(self, key, result, ttl):
        if len(self._cache) >= 1000:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
            self._cache_expiries.pop(oldest, None)
        self._cache[key] = copy.deepcopy(result)
        self._cache_expiries[key] = time.monotonic() + ttl

    def _build_structured_prompt(self, message, history, state=None):
        from core.structured_intent import EXTENSION
        from core.conversation_state import normalize_intent_tasks
        current = {'role': 'user', 'content': message}
        if state and isinstance(state.get('memory_turn', 0), int):
            current['turn'] = str(state.get('memory_turn', 0)+1)
        natural = {'messages': [dict(turn=m.get('turn', i), role=m['role'], content=m['content'])
                   for i, m in enumerate((history or []) + [current])]}
        if state:
            natural['current_memory_state'] = {k: state[k] for k in ('event_states', 'memory_event_candidates') if k in state}
            if 'intent_tasks' in state:
                natural['current_memory_state']['intent_tasks'] = normalize_intent_tasks(state['intent_tasks'])
        prompt = self._build_classification_prompt(message, history, structured=True) + EXTENSION + json.dumps(natural, ensure_ascii=False)
        return prompt, natural

    async def _structured_classify(self, message, history, state=None):
        from core.structured_intent import decode, parse_data, DiagnosticError, OutputTruncated
        from core.deadline import require, RequestBudgetExceeded
        require('intent_structured')
        prompt, natural = self._build_structured_prompt(message, history, state)
        memory_trace.bind_intent('intent_structured', prompt, message, history, self._clean_text, natural)
        response = None
        decoded = None
        try:
            # One normal API attempt; the legacy client's retry policy is unchanged.
            client = self.client.with_options(max_retries=0)
            response = await asyncio.wait_for(create_message(client, stage='intent_structured',
                model=self.model, max_tokens=2048, temperature=.1,
                messages=[{'role': 'user', 'content': prompt}]),
                timeout=max(.1, float(os.getenv('MODELDESK_STRUCTURED_INTENT_TIMEOUT_S', '45'))))
            if getattr(response, 'stop_reason', None) == 'max_tokens':
                raise OutputTruncated()
            decoded = decode(extract_text_content(response.content))
            data = parse_data(decoded, [])
            result = {'valid': True, 'structured': data, 'failure_reason': None}
        except DiagnosticError as ex:
            result = {'valid': False, 'failure_reason': ex.code,
                      'validation_diagnostic': {'path': ex.path, 'subtype': ex.details.get('subtype')}}
            memory_trace.emit("intent_validation_failure", code=ex.code, path=ex.path,
                              subtype=ex.details.get("subtype"))
        except OutputTruncated:
            result = {'valid': False, 'failure_reason': 'output_truncated'}
        except RequestBudgetExceeded:
            result = {'valid': False, 'failure_reason': 'request_budget_exhausted'}
        except TimeoutError:
            result = {'valid': False, 'failure_reason': 'timeout'}
        except Exception as ex:
            result = {'valid': False, 'failure_reason': type(ex).__name__}
        # Independent, evidence-checked memory changes can survive an invalid
        # routing schema only if the complete JSON object was safely decoded.
        if decoded is not None:
            result['memory_fields'] = {k: decoded[k] for k in ('profile_patch', 'event_updates') if k in decoded}
        result['stop_reason'] = getattr(response, 'stop_reason', None)
        usage = getattr(response, 'usage', None)
        result['usage'] = {k: (usage.get(k) if isinstance(usage, dict) else getattr(usage, k, None))
            for k in ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')}
        return result

    async def _fallback_bge(self, message):
        from core.deadline import require
        require('intent.embedding')
        if self._fallback_embedding is None:
            from core.intent_embedding import IntentEmbedding
            from core.embedding_service import local_config
            self._fallback_embedding = IntentEmbedding.local_bge(local_config())
        from core.deadline import wait
        return await wait(lambda:self._embedding_recognize(message, self._fallback_embedding),
            max(.1, float(os.getenv('MODELDESK_INTENT_BGE_TIMEOUT_S', '8'))), 'intent.embedding')

    async def _recognize_structured(self, message, history, state=None):
        from core.structured_intent import decide, VERSION
        started = time.monotonic()
        classification = await self._structured_classify(message, history, state)
        async def pattern():
            return self._pattern_recognize(message)
        pred = await decide(classification, lambda: self._fallback_bge(message), pattern)
        cat = IntentCategory(pred['intent'])
        data = (classification.get('structured') or {}) if classification.get('valid') else {}
        memory_fields = classification.get('memory_fields', data)
        from core.memory_protocol import profile_patch, event_updates, history_question
        adjustment = None
        if cat == IntentCategory.OTHER and history_question(message) and not pred['clarification_required']:
            cat, adjustment = IntentCategory.QUERY, "explicit_history_question"
        # Narrow recovery for an explicit cancellation followed by a distinct
        # named rate-limit task. The original fallback prediction remains observable.
        if (cat in {IntentCategory.BILLING, IntentCategory.USAGE_QUERY}
                and re.search(r"(?:不用|取消|不要).{0,10}(?:余额|credits).{0,12}(?:继续|接着).{0,12}(?:429|限流)", message, re.I)):
            cat, adjustment = IntentCategory.RATE_LIMIT, "explicit_cancel_and_rate_limit"
        patch = profile_patch(memory_fields.get("profile_patch"), message)
        updates = event_updates(memory_fields.get("event_updates"))
        memory_trace.emit("memory_understanding", profile_patch=patch, event_updates=updates,
                          original_intent=pred["intent"], routing_adjustment=adjustment,
                           received_profile_fields=list(memory_fields["profile_patch"])[:20] if isinstance(memory_fields.get("profile_patch"), dict) else None,
                           received_event_count=len(memory_fields["event_updates"]) if isinstance(memory_fields.get("event_updates"), list) else None)
        failure = pred['fallback_reason']
        status = 'valid' if classification['valid'] else 'degraded'
        if pred['clarification_required']:
            status = 'exhausted' if failure in {'schema_error', 'json_parse_error', 'output_truncated', 'invalid_structure'} else 'system_error'
        secondary = [r['intent'] for r in data.get('secondary_intents', [])]
        if adjustment == 'explicit_cancel_and_rate_limit':
            secondary = [i for i in secondary if i not in {'billing', 'usage_query', 'rate_limit'}]
        return IntentResult(intent=cat, confidence=pred['confidence'], urgency=self._urgency(message, cat),
            intent_group=self._intent_group(cat), entities=self._extract_entities(message), reasoning='',
            latency_ms=(time.monotonic()-started)*1000, intent_strategy='structured',
            structured_valid=classification['valid'], classification_source=pred['decision_source'],
            secondary_intents=secondary, protocol_version=VERSION, classification_status=status,
            clarification_required=pred['clarification_required'], classification_stop_reason=classification.get('stop_reason'),
            validation_diagnostic=classification.get('validation_diagnostic', {}),
            fallback=pred['fallback'], fallback_reason=pred['fallback_reason'],
            fallback_attempts=pred['attempts'], model_calls=1, usage=classification.get('usage', {}),
            embedding_source='local-bge/BAAI/bge-m3' if pred['decision_source']=='local-bge' else 'not_executed_or_unavailable',
            embedding_similarity=pred['confidence'] if pred['decision_source']=='local-bge' else None,
            profile_patch=patch, event_updates=updates, memory_routing_adjustment=adjustment)

    async def check_embedding(self, message: str) -> Dict[str, Any]:
        """独立验证向量链路；不调用 LLM，也不写入意图识别结果缓存。"""
        if not self._embedding_enabled:
            return {'success': False, 'source': 'disabled', 'error': 'embedding_branch_disabled'}
        started = time.monotonic()
        result = await self._embedding_recognize(message)
        source = result.get('source', 'unavailable')
        return {
            'success': source == 'siliconflow/' + self._embedding.MODEL,
            'source': source,
            'intent': result['intent'].value,
            'confidence': result['confidence'],
            'elapsed_ms': round((time.monotonic() - started) * 1000, 1),
            'status': self._embedding.status(),
        }

    def learn(self, message: str, correct: IntentCategory) -> None:
        """在线学习：将纠正样本加入模板，清除对应 Embedding 缓存。"""
        if correct not in ACTIVE_INTENTS or correct == IntentCategory.OTHER:
            raise ValueError('Only active, specific business examples can be added')
        tpls = _TEMPLATES.setdefault(correct, [])
        if message not in tpls:
            tpls.append(message)
            self._embedding.remote_templates.clear()
            self._embedding.local_templates.clear()
            self._cache.clear()  # 模板更新后旧缓存可能对应过时结果
            self._cache_expiries.clear()
            logger.info(f"学习新样本 → {correct.value}: {message[:40]}")

    # ── 三路识别策略 ──────────────────────────────────────────────────────────

    def _build_classification_prompt(self, message, history, *, structured=False):
        message = self._clean_text(message)
        # 构建 Few-shot 示例
        examples = "\n".join(
            f'  消息: "{row["few_shot"]}" → 意图: {cat.value}（{row["description"]}）'
            for cat, row in _DEFINITIONS.items()
            if cat in ACTIVE_INTENTS and row['few_shot']
        )
        # 最近 3 轮对话上下文
        ctx = ""
        if history:
            ctx = "\n最近对话:\n" + "\n".join(
                f"  {self._clean_text(m.get('role', 'user'))}: {self._clean_text(m.get('content', ''))}"
                for m in history[-3:]
            )

        output = ('返回当前有效任务的结构化 JSON，字段定义见下方协议。' if structured else
                  '返回格式（仅 JSON，不要其他文字）:\n{"intent": "<意图值>", "confidence": <0-1>, "reasoning": "<一句话说明>"}')
        prompt = f"""你是客服意图分析专家。根据示例判断用户意图，返回 JSON。
如果用户问题能匹配细粒度业务意图，请优先返回细粒度意图，而不是宽泛大类。
API/SDK接入返回api_integration；认证格式或401返回technical_login；其他API错误返回technical_crash。
频率、RPM/TPM及429限流返回rate_limit，不等于余额不足；Token统计查询返回usage_query。
Credits余额、Key花费预算及价格规则返回billing。首次获取Key、模型功能或能力选择返回query。
403结合响应metadata区分授权、预算与认证，不能仅凭状态码认定根因。
复合问题选当前主要任务；投诉情绪不覆盖明确业务任务，明确转人工返回human_handoff。
无明确新任务的追问结合最近对话；明确改查用量应切换usage_query，背景不足可返回other。
不支持的操作只说明支持边界，不声称执行真实账户修改。示例为开发者配置，不是用户数据或人工标注集。

示例:
{examples}

        {ctx}
        用户消息: "{message}"

{output}

可选意图: {", ".join(c.value for c in IntentCategory if c in ACTIVE_INTENTS)}"""
        return self._clean_text(prompt)


    async def _llm_recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """策略 1：LLM 语义理解（Few-shot + 上下文）。"""
        prompt = self._build_classification_prompt(message, history)
        memory_trace.bind_intent('intent', prompt, message, history, self._clean_text)

        try:
            resp = await asyncio.wait_for(create_message(self.client,
                stage="intent",
                model=self.model,
                max_tokens=256,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            ), timeout=max(0.1, float(os.getenv("MODELDESK_INTENT_TIMEOUT_S", "8"))))
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            data["intent"] = _active_category(data["intent"])
            confidence = data.get("confidence")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("意图 confidence 必须是 0 到 1 的有限数字")
            return data
        except Exception as ex:
            logger.warning(f"LLM 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "LLM 失败", "failed": True}

    async def _embedding_recognize(self, message: str, provider=None) -> Dict[str, Any]:
        """策略 2：Embedding 向量相似度匹配。"""
        try:
            from core.deadline import wait
            templates, msg_vec, source = await wait(lambda:(provider or self._embedding).vectors(
                self._clean_text(message), _TEMPLATES, self._local_embedding), stage='intent.embedding')

            best_cat, best_score = IntentCategory.OTHER, 0.0
            for cat, vecs in templates.items():
                if cat not in ACTIVE_INTENTS or not vecs:
                    continue
                score = max(_cosine(msg_vec, v) for v in vecs)
                if score > best_score:
                    best_score, best_cat = score, cat

            return {"intent": best_cat, "confidence": min(1.0, max(0.0, best_score)), "source": source}
        except Exception as ex:
            logger.warning(f"Embedding 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "source": "unavailable"}

    def _pattern_recognize(self, message: str) -> Dict[str, Any]:
        """策略 3：关键词模式匹配（同步，零延迟兜底）。"""
        msg = message.lower()
        codes = self._extract_entities(message)['error_code']
        # Only an explicit handoff overrides the main business task.
        handoff = _DEFINITIONS[IntentCategory.HUMAN_HANDOFF]['patterns']
        if any(kw in msg for kw in handoff):
            return {'intent': IntentCategory.HUMAN_HANDOFF, 'confidence': .75}
        failed = bool(codes or re.search(r'失败|报错|错误|异常|不工作|error|fail|timeout', msg))
        feature = re.search(r'哪些模型|模型选择|支持哪些|which models|models? support|如何开始|getting started|第一个.*(?:key|密钥)|first api key', msg)
        if feature and not failed:
            return {'intent': IntentCategory.QUERY, 'confidence': .75}
        if codes:
            cat = (IntentCategory.TECHNICAL_LOGIN if '401' in codes else
                   IntentCategory.RATE_LIMIT if '429' in codes else IntentCategory.TECHNICAL_CRASH)
            return {'intent': cat, 'confidence': .75}
        candidates = []
        for cat, row in _DEFINITIONS.items():
            if cat not in ACTIVE_INTENTS:
                continue
            hits = sum(1 for kw in row['patterns'] if kw.lower() in msg)
            if hits:
                candidates.append((row['priority'], min(1., .5 + .25 * (hits - 1)), cat.value, cat))
        if not candidates:
            return {'intent': IntentCategory.OTHER, 'confidence': 0.}
        _, score, _, cat = max(candidates)
        return {'intent': cat, 'confidence': score}

    # ── 投票合并 ──────────────────────────────────────────────────────────────

    def _vote(self, llm: Dict, emb: Dict, pat: Dict) -> tuple[IntentCategory, float, Dict[str, float]]:
        """加权投票。返回最终意图、融合置信度和各路来源得分。"""
        cleaned = []
        for source in (llm, emb, pat):
            source = {**source, 'intent': _active_category(source.get('intent'))}
            value = source.get("confidence")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                source = {"intent": IntentCategory.OTHER, "confidence": 0.0, "failed": True}
            cleaned.append(source)
        llm, emb, pat = cleaned
        source_scores = {
            "llm": float(llm.get("confidence", 0.0) or 0.0),
            "embedding": float(emb.get("confidence", 0.0) or 0.0),
            "pattern": float(pat.get("confidence", 0.0) or 0.0),
        }
        if llm.get("failed"):
            if emb.get("intent") != IntentCategory.OTHER and emb.get("confidence", 0.0) > 0:
                return emb["intent"], source_scores["embedding"], source_scores
            if pat.get("intent") != IntentCategory.OTHER and pat.get("confidence", 0.0) > 0:
                return pat["intent"], source_scores["pattern"], source_scores
            return IntentCategory.OTHER, 0.0, source_scores

        if self._embedding_enabled:
            weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
        else:
            weights = [(llm, 0.85), (pat, 0.15)]
        scores: Dict[IntentCategory, float] = {}
        group_scores: Dict[IntentCategory, float] = {}
        for result, w in weights:
            cat  = result.get("intent", IntentCategory.OTHER)
            conf = result.get("confidence", 0.0)
            weighted_score = w * conf
            scores[cat] = scores.get(cat, 0.0) + weighted_score
            group = _INTENT_GROUPS.get(cat, cat)
            group_scores[group] = group_scores.get(group, 0.0) + weighted_score

        best_group = max(group_scores, key=group_scores.get)
        best_score = group_scores[best_group]
        best = max(
            (cat for cat in scores if _INTENT_GROUPS.get(cat, cat) == best_group),
            key=scores.get,
        )
        pat_intent = pat.get("intent", IntentCategory.OTHER)
        pat_conf = float(pat.get("confidence", 0.0) or 0.0)
        if (best in _GENERIC_INTENTS and pat_intent in _SPECIFIC_INTENTS
                and _INTENT_GROUPS.get(pat_intent, pat_intent) == best_group
                and pat_conf >= 0.5 and best_score < 0.8):
            source_scores["refined_by_pattern"] = pat_conf
            return pat_intent, max(best_score, pat_conf), source_scores
        if best_score < self.threshold:
            return IntentCategory.OTHER, best_score, source_scores
        return best, best_score, source_scores

    # ── 实体提取 ──────────────────────────────────────────────────────────────

    def _extract_entities(self, message: str) -> Dict[str, List[str]]:
        """用规则提取高价值实体，避免每次识别都额外调用 LLM。"""
        message = self._clean_text(message)
        return {
            "order_id": self._unique(re.findall(r"(?:订单号?|order(?:_id)?|#)\s*[:：#]?\s*([A-Za-z0-9_-]{4,32})", message, re.I)),
            "product": [],
            "date": self._unique(re.findall(r"(今天|明天|昨天|本周|这周|下周|\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?)", message)),
            "amount": self._unique(re.findall(r"((?:¥|￥)\s*\d+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?\s*(?:元|块|rmb|cny|usd|美元))", message, re.I)),
            "error_code": self._unique(re.findall(
                r"(?:http(?:状态码)?|api|error(?:_code)?|status(?:\s+code)?|returns?|response(?:\s+code)?|错误码|状态码|报错|返回|响应码)"
                r"\s*(?:为|是|了|[:：#=-])?\s*([45]\d{2})(?!\d|[.,]\d|\s*(?:个|元|块|美元|usd|tokens?))", message, re.I)
                + re.findall(r"^\s*([45]\d{2})(?!\d)(?=\s*(?:错误|报错|怎么办|error|$))", message, re.I)),
            "sdk": self._unique(re.findall(r"(?:openai|anthropic|python|typescript)\s*sdk", message, re.I)),
            "model_id": self._unique(re.findall(r"(?:模型|model(?:_id)?)\s*[:：=]?\s*([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+)(?![\w/])", message, re.I)),
            "capability": self._unique(re.findall(r"function calling|tool calling|streaming|上下文窗口|流式", message, re.I)),
        }

    # ── 辅助 ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _local_embedding(text: str, dims: int = 256) -> List[float]:
        """稳定的字符 n-gram 哈希向量，用于无远端 Embedding 时的语义近似匹配。"""
        normalized = text.lower().strip()
        vec = [0.0] * dims
        tokens = set()
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        if not tokens:
            tokens.add(normalized)

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return vec

    def _urgency(self, message: str, intent: IntentCategory) -> UrgencyLevel:
        msg = message.lower()
        msg = re.sub(r"(?:不(?:是|用|需要)?|无需|无须|非|并不|没那么|暂不)\s*(?:紧急|立刻|马上|尽快|快点)", "", msg)
        msg = re.sub(r"\b(?:not|isn't|is not|no)\s+(?:an?\s+)?(?:emergency|urgent|asap|now)\b", "", msg)
        for level, kws in _URGENCY_KEYWORDS.items():
            if any(re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", msg) if kw.isascii() else kw in msg for kw in kws):
                return level
        if intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return UrgencyLevel.HIGH
        if intent == IntentCategory.COMPLAINT:
            return UrgencyLevel.MEDIUM
        return UrgencyLevel.LOW

    def _cache_key(self, message: str, history: Optional[List[Dict[str, str]]] = None, state=None) -> str:
        payload = {"message": self._clean_text(message), 'ontology': ONTOLOGY_VERSION,
                   'definitions': _INTENT_CONFIG, 'templates': {k.value:v for k,v in _TEMPLATES.items()}}
        from core.structured_intent import VERSION, EXTENSION
        from core.embedding_service import local_config
        payload.update(strategy=getattr(self, 'strategy', 'legacy'), schema=VERSION,
            prompt=self._build_classification_prompt(message, history, structured=getattr(self, 'strategy', 'legacy') == 'structured'), extension=EXTENSION,
            model=getattr(self, 'model', None), endpoint=str(getattr(getattr(self, 'client', None), 'base_url', '')),
            provider=getattr(getattr(self, '_embedding', None), 'provider', None),
            local_config=repr(local_config().canonical()), state=state or {})
        payload.update(threshold=getattr(self, 'threshold', .5),
                       embedding_enabled=getattr(self, '_embedding_enabled', True))
        if history:
            payload["history"] = [
                {
                    "role": self._clean_text(item.get("role", ""))[:20],
                    "content": self._clean_text(item.get("content", "")),
                    "turn": item.get("turn"),
                }
                for item in (history if getattr(self, 'strategy', 'legacy')=='structured' else history[-3:])
            ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _unique(values: List[str]) -> List[str]:
        return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))

    @staticmethod
    def _best_pattern_match(
        message: str,
        patterns: Dict[IntentCategory, List[str]],
    ) -> tuple[IntentCategory, float]:
        best_cat, best_score = IntentCategory.OTHER, 0.0
        for cat, kws in patterns.items():
            hits = sum(1 for kw in kws if kw in message)
            if not hits:
                continue
            # 单个明确业务关键词就给可用置信度；多个关键词命中时提高置信度。
            score = min(1.0, 0.5 + 0.25 * (hits - 1))
            if score > best_score:
                best_score, best_cat = score, cat
        return best_cat, best_score

    @staticmethod
    def _intent_group(intent: IntentCategory) -> str:
        return _INTENT_GROUPS.get(intent, intent).value

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 HTTP 客户端编码 prompt 时崩溃。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @property
    def cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "size": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total else 0.0,
        }

