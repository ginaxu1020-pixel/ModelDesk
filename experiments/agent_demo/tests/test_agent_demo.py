"""Offline regression tests. No real HTTP requests, even on failure paths."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))

import run_demo as demo
from client import NoRedirect
from report_builder import markdown, render_directory, summarize, tool_status, section_tools
from trace_parser import blob, parse_turn, read_evidence, sanitize


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.posts = []
        self.trace_calls = []

    def health(self):
        return {"http_status": 200, "data": {"status": "ok", "startup": {"ready": True}, "rag": {"ready": True, "mode": "fast"}}}

    def chat(self, payload):
        self.posts.append(payload.copy())
        return next(self.responses)

    def trace(self, request_id):
        self.trace_calls.append(request_id)
        return {"request_id": request_id, "status": "success", "tool_calls": []}, "Mock Trace"


def response(n=1, status="success", conv="private-conversation", http=200):
    return {"http_status": http, "http_ms": 100, "data": {"conv_id": conv, "request_id": f"private-request-{n}",
            "response": "中文回答。\n\n```python\nprint('你好')\n```", "intent": "technical", "primary_agent": "technical", "supporting_agents": [],
            "status": status, "latency_ms": 80, "performance": {"stages_ms": {"memory_read": 10}, "llm_calls": [{"stage": "agent.technical", "input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 0}]}}}


class DemoTest(unittest.TestCase):
    def setUp(self):
        root = demo.ROOT / "data/agent_demo"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="mock-test-", dir=root)
        self.directory = Path(self.temp.name)
        (self.directory / "turns").mkdir()
        self.evidence = self.directory / "evidence"
        self.evidence.mkdir()
        self.network = patch("client.HTTPClient.request", side_effect=AssertionError("no HTTP allowed in tests"))
        self.network.start()

    def tearDown(self):
        self.network.stop()
        self.temp.cleanup()

    def execute(self, responses, messages=None, **kwargs):
        client = FakeClient(responses)
        messages = messages or ["中文问题", "后续问题"]
        rows = demo.run_session(self.directory, messages, "private-user", kwargs.pop("conv_id", None), client,
                                evidence_enabled=False, evidence_dir=self.evidence, **kwargs)
        return client, rows

    def test_one_turn(self):
        client, rows = self.execute([response()], ["你好"])
        self.assertEqual(len(client.posts), 1)
        self.assertIsNone(client.posts[0]["conv_id"])
        self.assertEqual(rows[0]["status"], "success")
        self.assertEqual(rows[0]["counts"]["tool_executions"], 0)
        self.assertIn("中文回答", rows[0]["answer"])
        self.assertIn("未读取", rows[0]["evidence_status"])
        html = (self.directory / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("private-conversation", html)
        self.assertNotIn("private-request-1", html)
        self.assertNotIn("private-user", html)
        self.assertIn("private-conversation", (self.directory / "local_state.json").read_text(encoding="utf-8"))

    def test_isolated_v2_requires_confirmed_service(self):
        client = FakeClient([response()])
        rows = demo.run_session(self.directory, ["历史问题"], "demo-account", None, client,
                                evidence_enabled=False, evidence_dir=self.evidence, demo_namespace="a"*32)
        self.assertEqual(rows, [])
        self.assertEqual(client.posts, [])
        original = client.health
        def health():
            result = original()
            result["data"]["memory"] = {"version":2, "isolated_demo_supported":True,
                                        "intent_strategy":"structured", "read_memory_available":True}
            return result
        client.health = health
        rows = demo.run_session(self.directory, ["历史问题"], "demo-account", None, client,
                                evidence_enabled=False, evidence_dir=self.evidence, demo_namespace="b"*32, resume=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(client.posts[0]["demo_memory_namespace"], "a"*32)

    def test_pause_resume_reuses_session_without_reposting(self):
        messages=['第一轮','第二轮','第三轮']
        first=FakeClient([response(1)])
        rows=demo.run_session(self.directory,messages,'private-user',None,first,evidence_enabled=False,max_turns=1)
        self.assertEqual(len(rows),1)
        self.assertEqual(json.loads((self.directory/'session.json').read_text(encoding='utf-8'))['status'],'paused')
        second=FakeClient([response(2),response(3)])
        rows=demo.run_session(self.directory,messages,'private-user',None,second,evidence_enabled=False,resume=True)
        self.assertEqual(len(rows),3)
        self.assertEqual([p['message'] for p in second.posts],messages[1:])
        self.assertTrue(all(p['conv_id']=='private-conversation' for p in second.posts))

    def test_builtin_demo_scenarios(self):
        self.assertEqual(len(demo.MESSAGES), 10)
        self.assertEqual(len(demo.RECALL_MESSAGES), 6)
        self.assertIn("Atlas-74", demo.RECALL_MESSAGES[0])
        self.assertIn("不用查余额", demo.MESSAGES[6])

    def test_continuous_messages_unique_ids(self):
        client, rows = self.execute([response(1), response(2, status="partial"), response(3)], ["第一轮", "第二轮", "第三轮"])
        self.assertEqual([p["message"] for p in client.posts], ["第一轮", "第二轮", "第三轮"])
        self.assertEqual([p["conv_id"] for p in client.posts], [None, "private-conversation", "private-conversation"])
        self.assertEqual({p["user_id"] for p in client.posts}, {"private-user"})
        self.assertEqual(len({p["client_request_id"] for p in client.posts}), 3)
        self.assertEqual([r["status"] for r in rows], ["success", "partial", "success"])
        self.assertEqual(summarize(rows)["input_tokens"], 21)

    def test_explicit_session(self):
        client, rows = self.execute([response()], ["继续"], conv_id="private-conversation")
        self.assertEqual(client.posts[0]["conv_id"], "private-conversation")
        self.assertEqual(rows[0]["status"], "success")

    def test_timeout_stops_even_when_continue_requested(self):
        client, rows = self.execute([response(), {"http_status": None, "data": None, "timeout": True, "error": "网络超时", "http_ms": 75000}], ["一", "二", "三"], stop_on_error=False)
        self.assertEqual(len(client.posts), 2)
        self.assertEqual(len(client.trace_calls), 1)
        self.assertEqual(rows[1]["status"], "timeout")
        self.assertEqual(len(list((self.directory / "turns").glob("*.json"))), 2)
        self.assertTrue((self.directory / "report.html").exists())

    def test_failed_business_response_continue(self):
        client, rows = self.execute([response(1, "failed", http=503), response(2)], stop_on_error=False)
        self.assertEqual(len(client.posts), 2)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[1]["status"], "success")

    def test_failed_business_response_stop(self):
        client, rows = self.execute([response(1, "failed", http=503)], stop_on_error=True)
        self.assertEqual(len(client.posts), 1)
        self.assertEqual(rows[0]["status"], "failed")

    def test_mismatched_conv_never_queries_trace(self):
        client, rows = self.execute([response(1), response(2, conv="other-conversation")], ["一", "二", "三"], stop_on_error=False)
        self.assertEqual(len(client.posts), 2)
        self.assertEqual(len(client.trace_calls), 1)
        self.assertEqual(rows[1]["status"], "failed")
        self.assertIn("不一致", rows[1]["error"])

    def test_health_failure_no_chat(self):
        client = FakeClient([])
        client.health = lambda: {"http_status": 503, "data": {"status": "not-ready"}}
        rows = demo.run_session(self.directory, ["一"], "private-user", None, client, evidence_enabled=False)
        self.assertEqual(rows, [])
        self.assertEqual(client.posts, [])
        self.assertTrue((self.directory / "report.html").is_file())

    def test_observation_failure_preserves_answer(self):
        client = FakeClient([response()])
        client.trace = lambda request_id: (None, "Trace 不可用")
        with patch("run_demo.read_evidence", return_value=(None, "Evidence 未采集")):
            rows = demo.run_session(self.directory, ["单轮"], "private-user", None, client, evidence_enabled=True)
        self.assertEqual(len(client.posts), 1)
        self.assertIn("中文回答", rows[0]["answer"])
        self.assertEqual(rows[0]["evidence_status"], "Evidence 未采集")

    def test_unknown_tool_outcome_stops(self):
        failed = response(1, "failed", http=503)
        failed["data"]["error_code"] = "tool_outcome_unknown"
        client, rows = self.execute([failed], stop_on_error=False)
        self.assertEqual(len(client.posts), 1)
        self.assertEqual(rows[0]["error_code"], "tool_outcome_unknown")

    def test_validation_error_known_conv_can_continue(self):
        client, rows = self.execute([response(1), {"http_status": 422, "data": {"detail": "validation error"}, "http_ms": 12}, response(3)], ["第一", "第二", "第三"], stop_on_error=False)
        self.assertEqual(len(client.posts), 3)
        self.assertEqual([r["status"] for r in rows], ["success", "failed", "success"])
        self.assertEqual(client.posts[2]["conv_id"], "private-conversation")

    def test_evidence_missing_and_wrong_hash(self):
        record, reason = read_evidence(self.evidence, "req-test", wait_seconds=0)
        self.assertIsNone(record)
        self.assertIn("不可读", reason)
        record, reason = read_evidence(self.evidence, "req-test", {"record_id": "0" * 64}, wait_seconds=0)
        self.assertIsNone(record)
        self.assertIn("不一致", reason)
        name = hashlib.sha256(b"req-test").hexdigest()
        path = self.evidence / (name + ".json")
        path.write_text(json.dumps({"version": "evidence-v1", "request_id": "other", "events": [], "blobs": {}}), encoding="utf-8")
        self.assertIsNone(read_evidence(self.evidence, "req-test", wait_seconds=0)[0])
        self.assertIsNone(read_evidence(self.evidence, "req-test", expected_sha="0" * 64, wait_seconds=0)[0])

    def test_blob_hash_and_truncation(self):
        v = {"hello": "中文"}
        digest = hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        ref = {"available": True, "ref": digest, "truncated": False}
        record = {"blobs": {digest: {"truncated": False, "content": v}}}
        self.assertEqual(blob(record, ref), v)
        record["blobs"][digest]["content"] = "different"
        self.assertIsNone(blob(record, ref))
        ref["truncated"] = True
        self.assertIsNone(blob(record, ref))

    def test_redirect_not_replayed(self):
        self.assertIsNone(NoRedirect().redirect_request(None, None, 307, "redirect", {}, "http://localhost/other"))

    def test_escape_and_redaction(self):
        value = sanitize({"question": "私密ID private-user", "response": "Authorization: Bearer opaque-token-value\n<analysis>hidden-thought</analysis>\n<script>alert('evil')</script>",
                          "result": {"account_id": "private-real-account", "balance": 40, "password": "magic-password", "system_prompt": "secret-system-prompt"},
                          "extra": '{"system_prompt":"hidden-prompt-value","api_key":"sk-test-supersecret"}'}, ["private-user"])
        encoded = json.dumps(value, ensure_ascii=False)
        for marker in ("private-user", "opaque-token-value", "hidden-thought", "private-real-account", "magic-password", "secret-system-prompt", "hidden-prompt-value", "sk-test-supersecret"):
            self.assertNotIn(marker, encoded)
        self.assertIn("Authorization: Bearer <REDACTED>", value["response"])
        page = markdown("<script>alert('evil')</script>\n\n# 标题\n\n**粗体**，`行内`\n\n1. 编号\n2. 下一条\n\n- 列表\n\n| A | B |\n|---|---|\n|1|2|\n\n```python\nprint('<script>')\n```\n\n[安全](https://openrouter.ai/docs/quickstart.md) [恶意](javascript:alert(1)) ![图](https://example.com/a.png)")
        self.assertNotIn("<script>", page)
        self.assertNotIn("href=\"javascript:", page)
        self.assertNotIn("<img", page)
        for expected in ("<h3>", "<strong>", "<ol", "<ul>", "<table", "<code>", "copy-code", 'href="https://openrouter.ai/docs/quickstart.md"'):
            self.assertIn(expected, page)

    def test_tool_execution_and_business_status_are_independent(self):
        cases = [
            ({"success": True, "result_success": True}, "执行成功、业务成功"),
            ({"success": True, "result_success": None}, "执行成功、业务状态未声明"),
            ({"success": True, "result_success": False, "failure_type": "business"}, "执行成功、业务失败"),
            ({"success": False, "result_success": None}, "执行异常、业务状态未确认"),
            ({"success": True, "result_success": False, "failure_type": "execution_error"}, "执行异常、业务状态未确认"),
            ({"success": True, "result_success": False, "timeout": True}, "超时/预算耗尽、业务状态未确认"),
            ({"success": True, "result_success": False, "failure_type": "circuit_open", "circuit_state": "open"}, "熔断拦截、业务状态未确认"),
            ({"success": True, "result_success": True, "reused": True}, "调用成功（复用，未重新执行）、业务成功"),
            ({"success": True, "result_success": True, "degraded": True}, "执行成功、业务成功 · 降级"),
            ({"success": True, "result_success": None, "circuit_state": "open"}, "执行成功、业务状态未声明 · 熔断器开启"),
            ({"success": True}, "执行成功、业务状态未记录"),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                self.assertEqual(tool_status(flags)[0], expected)
        missing_business = {"alias": "T02", "agent_type": "technical", "tool_name": "lookup_error_code",
                            "success": True, "result_success": None, "timeout": False,
                            "input_links": [{"call_id": "agent.technical:2", "is_error": False}]}
        page = section_tools({"ordinal": 1, "tools": [missing_business]})
        self.assertIn("执行成功、业务状态未声明", page)
        self.assertIn("null（未声明）", page)
        self.assertIn("is_error=否", page)

    def test_credential_references_and_markdown_delimiters(self):
        examples = [
            '`Authorization: Bearer <你的OpenRouter API Key>`',
            '-H "Authorization: Bearer $OPENROUTER_API_KEY" \\',
            '| `Missing Authentication header` | 严格写 `Authorization: Bearer <key>` |',
            '| `Invalid API key: this is not an OpenRouter API key` | 显式传 `apiKey: process.env.OPENROUTER_API_KEY` |',
            '`apiKey: os.getenv("OPENROUTER_API_KEY")`',
            '`apiKey: os.environ["OPENROUTER_API_KEY"]`',
            '`apiKey: "YOUR_API_KEY"`',
            '`apiKey: ${OPENROUTER_API_KEY}`',
            '`Authorization: [REDACTED] <key>`',
            '显式传 `apiKey: [REDACTED] |',
            'apiKey: [REDACTED])',
        ]
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(sanitize(example), example)
        redactions = [
            ('`apiKey: opaque-credential-123` |', '`apiKey: [REDACTED]` |'),
            ('`Authorization: Bearer opaque-credential-123` |', '`Authorization: Bearer <REDACTED>` |'),
            ('`apiKey: "unknown value with spaces"` |', '`apiKey: "[REDACTED]"` |'),
            ('`apiKey: process.env.OPENROUTER_API_KEY.secret-tail` |', '`apiKey: [REDACTED]` |'),
            ('`apiKey: <unknown credential>` |', '`apiKey: [REDACTED]` |'),
            ('apiKey: opaque-part|opaque-tail', 'apiKey: [REDACTED]|[REDACTED]'),
            ('OPENROUTER_API_KEY=opaque-credential-123', 'OPENROUTER_API_KEY=[REDACTED]'),
        ]
        for raw, expected in redactions:
            with self.subTest(raw=raw):
                self.assertEqual(sanitize(raw), expected)
        self.assertNotIn("sk-abcdefghijklmno", sanitize("sk-abcdefghijklmno-apiKey: opaque-value"))

    def test_missing_usage_partial_statistics(self):
        data = response()["data"]
        del data["performance"]["llm_calls"][0]["input_tokens"]
        turn = parse_turn(data, None, None, question="测试", ordinal=1, session_alias="会话", same_session=False)
        self.assertEqual(turn["performance"]["count"], 1)
        self.assertIsNone(turn["performance"]["tokens"]["input_tokens"])
        self.assertEqual(turn["performance"]["coverage"]["input_tokens"], 0)

    def test_missing_trace_preserves_http_tool_names(self):
        data = response()["data"]
        data["tools_used"] = ["search_knowledge_base"]
        turn = parse_turn(data, None, None, question="测试", ordinal=1, session_alias="会话", same_session=False)
        self.assertEqual(turn["agent"]["reported_tool_names"], ["search_knowledge_base"])
        self.assertIsNone(turn["counts"]["tool_executions"])

    def test_render_only_from_locally_generated_mock_session(self):
        client, rows = self.execute([response(1), response(2)], ["第一轮", "第二轮"])
        report = self.directory / "report.html"
        original = report.read_bytes()
        again, reloaded = render_directory(self.directory)
        self.assertEqual(again.read_bytes(), original)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(reloaded), 2)
        self.assertEqual(len(client.posts), 2)
        text = original.decode("utf-8")
        self.assertNotIn("private-conversation", text)
        self.assertNotIn("private-request-1", text)


if __name__ == "__main__":
    unittest.main()
