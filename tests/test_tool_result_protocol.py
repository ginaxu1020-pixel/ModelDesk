"""Offline regression coverage for explicit local tool result status."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents import tools
from agents.agent_orchestrator import Request, TechnicalAgent
from agents.modeldesk_tools import get_api_error_details, get_rate_limit
from core.intent_recognizer import IntentCategory


@pytest.mark.parametrize("code", ["401", "402", "403", "429", "404", "500", " 401 "])
def test_known_error_code_has_success_and_preserves_business_fields(code):
    result = tools.lookup_error_code(None, {"error_code": code})
    assert result["success"] is True
    assert result["error_code"] == code.strip()
    assert result["meaning"] and result["next_steps"]
    if code.strip() in {"401", "402", "403", "429"}:
        assert set(result) == {"success", "error_code", "meaning", "source",
                               "cause_confirmed", "next_steps", "server_logs_accessed"}
        assert result["cause_confirmed"] is False
        assert result["server_logs_accessed"] is False
    else:
        assert set(result) == {"success", "error_code", "meaning", "next_steps", "server_log_checked"}
        assert result["server_log_checked"] is False
    if code.strip() == "401":
        assert result["meaning"] == "认证失败"


@pytest.mark.parametrize("code", ["999", "", "  "])
def test_unrecognized_error_code_retains_guidance_but_reports_failure(code):
    result = tools.lookup_error_code(None, {"error_code": code})
    assert result == {
        "success": False, "error_code": code.strip(), "meaning": "暂未识别的错误码",
        "next_steps": ["补充完整错误信息、发生时间和运行环境"], "server_log_checked": False,
    }


def test_local_snapshot_and_plans_report_their_own_success():
    req = Request("test", "u", "c", intent=IntentCategory.QUERY, request_id="mock")
    assert tools.inspect_request_context(req, {}) == {
        "success": True, "intent": "query", "intent_group": None, "urgency": None,
        "intent_confidence": 1.0, "entities": {}, "context_available": False, "requested_focus": "general",
    }
    # No additional fields for this intent is a valid result.
    assert tools.suggest_required_fields(req, {}) == {
        "success": True, "intent": "query", "required_fields": [], "known_entities": {},
    }
    plan = tools.build_diagnostic_plan(req, {"environment": "SDK", "reproduced": False})
    assert plan["success"] is True and plan["reproduced"] is False
    assert plan["environment"] == "SDK" and len(plan["diagnostic_steps"]) == 3
    assert tools.create_handoff_summary(req, {"reason": "test"}) == {
        "success": True, "request_id": "mock", "reason": "test", "intent": "query",
        "urgency": "UNKNOWN", "entities": {}, "sensitive_data_required": False,
    }
    assert get_rate_limit(req, {})["success"] is True
    assert get_rate_limit(req, {})["observed_limit"] is None
    assert get_api_error_details(req, {"error_code": "999"})["success"] is False


@pytest.mark.parametrize("args,handler_error,call_success,result_success,failure_type,executions", [
    ({"error_code": "401"}, None, True, True, None, 1),
    ({"error_code": "999"}, None, True, False, "business", 2),
    ({"error_code": ""}, None, True, False, "business", 2),
    ({}, None, False, None, None, 0),
    ({"error_code": 401}, None, False, None, None, 0),
    ({"error_code": "401"}, ValueError, True, False, "parameter", 2),
    ({"error_code": "401"}, ConnectionError, True, False, "connection", 2),
])
def test_real_lookup_loop_trace_reuse_and_demo(
    monkeypatch, args, handler_error, call_success, result_success, failure_type, executions,
):
    handler = Mock(wraps=tools.lookup_error_code, side_effect=handler_error)
    monkeypatch.setattr(tools, "lookup_error_code", handler)
    monkeypatch.setenv("MODELDESK_AGENT_MAX_MODEL_REQUESTS", "3")
    feedback = []
    replies = iter([
        [{"type": "tool_use", "id": "first", "name": "lookup_error_code", "input": args}],
        [{"type": "tool_use", "id": "second", "name": "lookup_error_code", "input": args}],
        [{"type": "text", "text": "Mock answer"}],
    ])

    async def create(client, **kwargs):
        last = kwargs["messages"][-1]["content"]
        if isinstance(last, list):
            feedback.append(last[0])
        return SimpleNamespace(content=next(replies), stop_reason="end_turn")

    monkeypatch.setattr("agents.agent_orchestrator.create_message", create)
    agent = TechnicalAgent(SimpleNamespace(), "mock")
    response = asyncio.run(agent._call_llm(Request("test", "u", "c")))
    traces = [row for row in response.tool_traces if row.get("tool_name")]
    assert len(traces) == 2 and handler.call_count == executions
    assert all(row["success"] is call_success for row in traces)
    assert all(row["result_success"] is result_success for row in traces)
    assert all(row.get("failure_type") == failure_type for row in traces)
    assert traces[0]["reused"] is False
    assert traces[1]["reused"] is (executions == 1)
    assert response.tool_traces[-1]["duplicate_reuses"] == int(executions == 1)
    assert len(feedback) == 2
    for item, tool_id in zip(feedback, ("first", "second")):
        assert item["tool_use_id"] == tool_id
        assert item["is_error"] is (not call_success or result_success is False)
        assert json.loads(item["content"])["success"] is (result_success is True)
    if executions:
        state = agent._tool_guard.states["lookup_error_code"]
        assert state["breaker"].fail_count == (2 if handler_error is ConnectionError else 0)

    # Render the actual new Trace through the existing Agent Demo parser.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/agent_demo"))
    from trace_parser import parse_turn
    from report_builder import section_tools, tool_status

    turn = parse_turn({}, {"status": "success", "tool_calls": response.tool_traces}, None,
                      question="test", ordinal=1, session_alias="mock", same_session=False)
    page = section_tools(turn)
    assert [tool["result_success"] for tool in turn["tools"]] == [result_success, result_success]
    if result_success is True:
        assert "执行成功、业务成功" in page
        assert "调用成功（复用，未重新执行）、业务成功" in page
    elif failure_type == "business":
        assert "执行成功、业务失败" in page
    else:
        assert all(tool_status(tool)[3] == "未确认" for tool in turn["tools"])
