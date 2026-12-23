"""Agent 工具定义与实现。

所有 Agent 工具集中在这里，编排器只负责：
  1. 根据 Agent 类型暴露工具白名单
  2. 执行 LLM 返回的 tool_use
  3. 将工具结果回传给 LLM

工具本身保持确定性、可测试，并明确区分：
  - 当前请求分析
  - 技术排障建议
  - 账单字段核验
  - 人工升级摘要
  - 共享知识库 RAG

真实账户修改、充值退款和密钥操作需要业务系统授权；本项目仅提供模拟数据与只读支持。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Tuple

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request


AgentToolHandler = Callable[["Request", Dict[str, Any]], Union[Any, Awaitable[Any]]]


@dataclass(frozen=True)
class AgentToolSpec:
    """Agent 可见工具的定义和执行函数。"""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: AgentToolHandler
    allowed_agents: Optional[Tuple[str, ...]] = None
    retry_safe: bool = True
    read_only: bool = False


def make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    handler: AgentToolHandler,
    required: Optional[List[str]] = None,
    read_only: bool = False,
) -> AgentToolSpec:
    """创建带 JSON Schema 的 Agent 工具。"""
    return AgentToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
        handler=handler,
        read_only=read_only or name in {"search_knowledge_base", "get_account_status", "get_usage_statistics", "get_rate_limit", "get_subscription_info", "get_api_error_details", "lookup_error_code", "inspect_request_context"},
    )


def build_memory_tool(memory):
    async def read(req, args):
        result = await memory.read_memory(req.user_id, req.conv_id, req.memory_context,
                                          args["query"], args.get("scope", "all"), args.get("limit", 3))
        return {**result, "memory_handler_executed": True}

    return AgentToolSpec(
        name="read_memory",
        description="只读回顾用户此前提供的普通事实、项目代号、环境、偏好、讨论、步骤、决定或反馈。初始历史窗口有限；未展示或节选轮次仍可能可读。若当前证据不足，先用原问题的具体关键词查询，再说明查询结果。conversation查本会话轮次，episodic查已归档事件，all先查本会话再查归档。matched表示有效匹配（去重前），results只返回需新增的记忆，deduplicated_count为已注入而省略的数量。matched=true且results为空、提示已全部去重时，直接使用当前上下文；retrieval_status为partial或failed时按实际查询限制回答。历史证据不能激活旧任务或代替实时查询。",
        input_schema={"type": "object", "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 400},
            "scope": {"type": "string", "enum": ["conversation", "episodic", "all"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 3},
        }, "required": ["query"], "additionalProperties": False},
        handler=read, allowed_agents=("general", "technical", "billing"),
        retry_safe=True, read_only=True,
    )


def inspect_request_context(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：返回脱敏后的当前请求快照。"""
    return {
        "success": True,
        "intent": req.intent.value if req.intent else None,
        "intent_group": req.intent_group,
        "urgency": req.urgency.name if req.urgency else None,
        "intent_confidence": round(req.intent_confidence, 4),
        "entities": req.entities or {},
        "context_available": bool(req.context),
        "requested_focus": str(args.get("focus", "general"))[:40],
    }


def suggest_required_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：按业务类型计算下一轮只需询问的字段。"""
    intent = req.intent.value if req.intent else "other"
    fields: List[str] = []
    if intent in {"account", "account_security"}:
        fields = ["模拟账户 ID（demo-account，与真实账户无关联）"]
    elif intent == "api_integration":
        fields = ["SDK 名称与版本", "模型 ID 与脱敏最小请求"]
    elif intent == "rate_limit":
        fields = ["脱敏错误响应或 request_id", "请求频率、发生时间及重试方式"]
    elif intent in {"technical", "technical_login", "technical_crash"}:
        fields = ["HTTP 错误码或请求 ID", "SDK 版本与发生时间"]
    elif intent == "usage_query":
        fields = ["模拟账户 ID（demo-account）", "统计周期与用量单位"]
    elif intent == "billing":
        fields = ["余额、Key预算或价格诉求", "模拟账户 ID（demo-account）"]
    elif intent in {"complaint", "request"}:
        fields = ["事件时间", "期望处理方式"]
    elif intent == "other":
        fields = ["希望解决的具体问题"]
    return {
        "success": True,
        "intent": intent,
        "required_fields": fields,
        "known_entities": req.entities or {},
    }


def lookup_error_code(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：解释常见错误码的排查方向，不声称读取了服务端日志。"""
    code = str(args.get("error_code", "")).upper().strip()
    meanings = {"401":"认证失败", "402":"Credits或Key credit限制不足", "403":"禁止访问，需检查预算、权限及错误metadata", "429":"请求频率限制，不等于余额不足"}
    if code in meanings:
        return {"success":True,"error_code":code,"meaning":meanings[code],
                "source":"https://openrouter.ai/docs/api_reference/authentication.md" if code=="401" else "https://openrouter.ai/docs/api_reference/limits",
                "cause_confirmed":False,
                "next_steps":["核对官方错误说明及响应metadata；不要提供完整API Key"],"server_logs_accessed":False}
    mapping = {
        "401": ("认证失败", ["确认 Token/API Key 是否过期", "确认请求时间戳和签名", "确认账号登录状态"]),
        "403": ("权限不足", ["确认账号或套餐权限", "确认资源权限和 IP 白名单"]),
        "404": ("资源或路径不存在", ["确认接口路径和环境", "确认资源标识是否正确"]),
        "500": ("服务端处理异常", ["记录 request_id 和发生时间", "检查依赖服务、参数格式和服务端日志"]),
    }
    meaning, steps = mapping.get(
        code,
        ("暂未识别的错误码", ["补充完整错误信息、发生时间和运行环境"]),
    )
    return {
        "success": code in mapping,
        "error_code": code,
        "meaning": meaning,
        "next_steps": steps,
        "server_log_checked": False,
    }


def build_diagnostic_plan(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：生成低风险排障顺序。"""
    environment = str(args.get("environment", "unknown"))[:80]
    reproduced = bool(args.get("reproduced", False))
    steps = [
        "复现并记录完整错误信息",
        "确认网络、DNS、代理和证书",
        "确认版本、配置和权限",
    ]
    if reproduced:
        steps.append("用最小请求复现并记录 request_id")
    return {
        "success": True,
        "environment": environment,
        "reproduced": reproduced,
        "diagnostic_steps": steps,
    }


def check_billing_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：检查必要核验字段是否齐全。"""
    fields = {
        "order_id": bool(req.entities.get("order_id")),
        "amount": bool(req.entities.get("amount")),
        "date": bool(req.entities.get("date")),
        "payment_channel": bool(args.get("payment_channel")),
    }
    return {
        "fields": fields,
        "missing_fields": [name for name, present in fields.items() if not present],
        "can_confirm_refund": False,
        "reason": "当前工具只做字段检查，不连接订单或支付系统",
    }


def compare_amounts(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：只做用户明确提供金额之间的算术。"""
    try:
        first = float(args["amount_a"])
        second = float(args["amount_b"])
    except (KeyError, TypeError, ValueError):
        return {"success": False, "error": "amount_a 和 amount_b 必须是数字"}
    return {
        "success": True,
        "amount_a": first,
        "amount_b": second,
        "difference": round(first - second, 2),
        "interpretation": "仅表示金额差值，不代表重复扣款或退款结论",
    }


def create_handoff_summary(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """升级工具：生成可交给人工客服的结构化摘要。"""
    return {
        "success": True,
        "request_id": req.request_id,
        "reason": str(args.get("reason", "需要人工客服继续核验"))[:120],
        "intent": req.intent.value if req.intent else "unknown",
        "urgency": req.urgency.name if req.urgency else "UNKNOWN",
        "entities": req.entities or {},
        "sensitive_data_required": False,
    }


def build_shared_rag_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """构建所有 Agent 可共享的 RAG 工具。"""

    async def search_knowledge_base(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or req.message or "").strip()
        top_k = args.get("top_k", 5)
        if not query:
            return {"success": False, "error": "query 不能为空", "results": []}
        if tool_manager is None:
            return {"success": False, "error": "RAG 工具未初始化", "results": []}

        retriever = getattr(tool_manager, "_modeldesk_retriever", None)
        result = (await retriever.search(query, top_k=top_k, manager=tool_manager)
                  if retriever is not None else
                  await tool_manager.search_with_rewrite("knowledge_search", query, top_k=top_k))
        from core import evidence_trace as evidence
        if evidence.active():
            evidence.emit('rag_return', query=evidence.blob(query), top_k=top_k,
                retrieval_mode=getattr(result, 'retrieval_mode', 'legacy'),
                ranked_items=evidence.blob([{'rank':i+1,'item':item} for i,item in enumerate(getattr(result,'data',[]) or [])]),
                success=getattr(result,'success',False), cached=getattr(result,'cached',None),
                cache_hit=getattr(result,'cache_hit',None), reranked=getattr(result,'reranked',None),
                degraded=getattr(result,'degraded',None))
        if not getattr(result, "success", False):
            return {
                "success": False,
                "query": query,
                "error": getattr(result, "error", "知识库检索失败"),
                "results": [],
                "reranked": False,
                "degraded": bool(getattr(result, "degraded", False)),
            }

        return {
            "success": True,
            "query": query,
            "top_k": top_k,
            "results": result.data,
            "cached": bool(getattr(result, "cached", False)),
            "reranked": bool(getattr(result, "reranked", False)),
            "degraded": bool(getattr(result, "degraded", False)),
            "degradation_reason": getattr(result, "degradation_reason", None),
            "retrieval_mode": getattr(result, "retrieval_mode", "legacy"),
            **{key:getattr(result,key,None) for key in ("cache_hit","singleflight_shared","singleflight_wait_ms","retrieval_executions")},
        }

    return {
        "search_knowledge_base": make_tool(
            "search_knowledge_base",
            "检索知识库并返回最相关的文档片段；可用于通用、技术、账单和升级场景。",
            {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "用户问题或检索关键词"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回结果条数"},
            },
            search_knowledge_base,
            required=["query"],
        )
    }


def general_tools() -> Dict[str, AgentToolSpec]:
    return {
        "inspect_request_context": make_tool(
            "inspect_request_context",
            "查看当前请求的意图、紧急度、实体和上下文可用性；不查询外部业务系统。",
            {"focus": {"type": "string", "description": "希望关注的业务方向"}},
            inspect_request_context,
        ),
        "suggest_required_fields": make_tool(
            "suggest_required_fields",
            "根据当前意图建议下一轮只需向用户补充的字段。",
            {},
            suggest_required_fields,
        ),
    }


def technical_tools() -> Dict[str, AgentToolSpec]:
    return {
        "lookup_error_code": make_tool(
            "lookup_error_code",
            "解释常见 HTTP 错误码的可能含义和低风险排查方向；不会读取服务端日志。",
            {"error_code": {"type": "string", "description": "例如 401、403、500"}},
            lookup_error_code,
            required=["error_code"],
        ),
        "build_diagnostic_plan": make_tool(
            "build_diagnostic_plan",
            "根据运行环境和是否可复现生成排障顺序，不执行修改配置等操作。",
            {
                "environment": {"type": "string", "description": "App、浏览器、服务端或 Docker 等"},
                "reproduced": {"type": "boolean", "description": "问题是否可以稳定复现"},
            },
            build_diagnostic_plan,
            required=["environment", "reproduced"],
        ),
    }


def billing_tools() -> Dict[str, AgentToolSpec]:
    return {
        "check_billing_fields": make_tool(
            "check_billing_fields",
            "检查账单核验字段是否齐全；不连接订单、支付或退款系统。",
            {"payment_channel": {"type": "string", "description": "支付渠道，例如微信、支付宝、银行卡"}},
            check_billing_fields,
        ),
        "compare_amounts": make_tool(
            "compare_amounts",
            "计算用户明确提供的两笔金额差值；不判断是否重复扣款，也不执行退款。",
            {
                "amount_a": {"type": "number", "description": "第一笔金额"},
                "amount_b": {"type": "number", "description": "第二笔金额"},
            },
            compare_amounts,
            required=["amount_a", "amount_b"],
        ),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {
        "create_handoff_summary": make_tool(
            "create_handoff_summary",
            "生成交给人工客服的结构化交接摘要，不会创建真实工单。",
            {"reason": {"type": "string", "description": "需要升级的原因"}},
            create_handoff_summary,
        ),
    }
