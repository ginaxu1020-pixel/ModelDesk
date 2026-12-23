"""Offline memory V2 tests: fake Redis protocol and deterministic Chroma/LLM."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import pytest

from agents.agent_orchestrator import GeneralAgent, Request
from agents.tools import build_memory_tool, make_tool
from core.concurrency import KeyedLocks
from core.conversation_state import apply_event_updates
from core.memory_protocol import profile_patch, matching_terms
from memory.conversation_memory import MemoryManager
from memory.records import complete_turns


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.fail_write = False
        self.fail_query = False
        self.upserts = 0

    @staticmethod
    def matches(meta, where):
        if not where:
            return True
        if "$and" in where:
            return all(FakeCollection.matches(meta, part) for part in where["$and"])
        for key, value in where.items():
            actual = meta.get(key)
            if isinstance(value, dict):
                if actual is None:
                    return False
                if "$gt" in value and actual <= value["$gt"]:
                    return False
                if "$lte" in value and actual > value["$lte"]:
                    return False
            elif actual != value:
                return False
        return True

    def get(self, ids=None, where=None, include=None):
        rows = [(ident, doc, dict(meta)) for ident, (doc, meta) in list(self.rows.items())
                if (ids is None or ident in ids) and self.matches(meta, where)]
        return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows], "metadatas": [r[2] for r in rows]}

    def upsert(self, ids, documents, metadatas):
        if self.fail_write:
            raise RuntimeError("mock storage failure")
        self.upserts += 1
        for ident, doc, meta in zip(ids, documents, metadatas):
            self.rows[ident] = (doc, dict(meta))

    def update(self, ids, metadatas):
        for ident, meta in zip(ids, metadatas):
            self.rows[ident] = (self.rows[ident][0], dict(meta))

    def delete(self, ids=None, where=None):
        for ident in self.get(ids, where)["ids"]:
            self.rows.pop(ident)

    def query(self, query_texts, n_results, where):
        if self.fail_query:
            raise RuntimeError("mock query failure")
        result = self.get(where=where)
        ranked = sorted(zip(result["documents"], result["metadatas"]),
                        key=lambda row: len(matching_terms(row[0]) & matching_terms(query_texts[0])),
                        reverse=True)[:n_results]
        return {"documents": [[r[0] for r in ranked]], "metadatas": [[r[1] for r in ranked]],
                "distances": [[0.1+i for i in range(len(ranked))]]}


def response(text=None, blocks=None, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks or [{"type": "text", "text": text}], stop_reason=stop_reason)


def make_archive(**kwargs):
    payload = json.loads(kwargs["messages"][0]["content"].splitlines()[-1])
    archived = payload["archive_turns"]
    sources = [row["turn"] for row in archived]
    return response(json.dumps({"rolling_summary": payload["old_summary"] + f"归档{sources[0]}-{sources[-1]}。",
        "episode_updates": [{"topic": f"独立API经历{sources[0]}", "entities": ["API"],
                             "problem": archived[0]["user"], "solution": archived[0]["assistant"],
                             "response_status": "answered", "user_feedback": None, "source_turns": sources}]}))


def manager():
    memory = MemoryManager.__new__(MemoryManager)
    memory._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    memory._request_locks = KeyedLocks()
    memory._episodic, memory._profile = FakeCollection(), FakeCollection()
    memory._model = "mock"
    memory._client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=make_archive)))
    return memory


async def commit(memory, number, user="u", conv="c", message=None, answer=None, state=None):
    async with memory.conversation(user, conv):
        await memory.commit_turn(user, conv, f"request-{number}",
            message or f"第{number}轮 API Atlas-{number}",
            {"status": "success", "response": answer or f"第{number}轮回答", "request_id": f"r{number}"},
            state=state)


@pytest.mark.asyncio
async def test_twenty_turn_archive_once_per_compression_and_pairing(monkeypatch):
    monkeypatch.setenv("MODELDESK_HISTORY_TOKEN_BUDGET", "4000")
    memory = manager()
    compressed = []
    for number in range(1, 21):
        await commit(memory, number)
        before = memory._client.messages.create.await_count
        await memory.maintain("u", "c")
        if memory._client.messages.create.await_count > before:
            compressed.append(number)
        turns, fragments = complete_turns(await memory._get_working_memory("u", "c"))
        assert not fragments
        assert all(t.user.metadata["request_id"] == t.assistant.metadata["request_id"] for t in turns)
        assert len(turns) <= 8
    assert compressed == [8, 12, 16, 20]
    assert memory._client.messages.create.await_count == 4
    assert len(memory._episodic.rows) == 4
    summary = await memory._redis.get(memory._summary_key("u", "c"))
    assert summary == "归档1-4。归档5-8。归档9-12。归档13-16。"
    assert all(doc != summary for doc, _ in memory._episodic.rows.values())
    assert [t.ref for t in turns] == ["17", "18", "19", "20"]
    await memory._redis.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid_json", "invalid_source", "chroma", "truncated"])
async def test_archive_failure_preserves_complete_history(failure):
    memory = manager()
    for i in range(1, 9):
        await commit(memory, i)
    before = await memory._redis.lrange(memory._wm_key("u", "c"), 0, -1)
    if failure == "chroma":
        memory._episodic.fail_write = True
    else:
        memory._client.messages.create = AsyncMock(return_value=response(
            "not JSON" if failure == "invalid_json" else json.dumps({
                "rolling_summary": "valid", "episode_updates": [{
                    "topic": "x", "entities": [], "problem": "x", "solution": "x",
                    "response_status": "answered", "user_feedback": None, "source_turns": ["999"]}]}),
            stop_reason="max_tokens" if failure == "truncated" else "end_turn"))
    await memory._compress("u", "c")
    assert await memory._redis.lrange(memory._wm_key("u", "c"), 0, -1) == before
    assert await memory._redis.get(memory._summary_key("u", "c")) is None
    if failure == "chroma":
        memory._episodic.fail_write = False
        await memory._compress("u", "c")
        assert memory._client.messages.create.await_count == 1
        assert await memory._redis.llen(memory._wm_key("u","c")) == 8
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_archive_diagnostics_backoff_and_recovery(monkeypatch):
    events = []
    from core import memory_trace
    monkeypatch.setattr(memory_trace, 'emit', lambda name, **fields: events.append((name, fields)))
    memory = manager()
    for i in range(1, 9):
        await commit(memory, i)
    memory._client.messages.create = AsyncMock(return_value=response(json.dumps({
        'rolling_summary':'summary', 'episode_updates':[{**event(1), 'source_turns':['999']}]})))
    await memory._compress('u','c')
    await commit(memory, 9)
    await memory._compress('u','c')
    await memory._compress('u','c')
    assert memory._client.messages.create.await_count == 2
    failures = [details for name, details in events if name == 'compression' and details.get('status') == 'failed']
    assert failures[-1]['phase'] == 'validate' and failures[-1]['field_path'] == '$.episode_updates[0].source_turns'
    assert failures[-1]['error_code'] == 'invalid_source_turns' and failures[-1]['retry_after_s'] > 0
    assert await memory._redis.llen(memory._wm_key('u','c')) == 18
    assert await memory._redis.get(memory._summary_key('u','c')) is None
    key = memory._archive_failure_key('u','c')
    await memory._redis.setex(key, 86400, json.dumps({'count':2,'retry_at':0}))
    memory._client.messages.create = AsyncMock(side_effect=make_archive)
    await memory._compress('u','c')
    assert memory._client.messages.create.await_count == 1
    assert await memory._redis.get(key) is None
    ctx = await memory.get_context('u','c','Atlas-1 API')
    assert ctx.summary == '归档1-5。' and [t.ref for t in ctx.turns] == ['6','7','8','9']
    assert ctx.episodes and ctx.episodes[0]['source_turns'] == ['1','2','3','4','5']
    recalled = await memory.read_memory('u','c',ctx,'Atlas-1',scope='episodic')
    # Initial semantic evidence may be deduplicated by read_memory. Search
    # directly and then read from a context without the injected episode.
    assert recalled['success']
    ctx.episodes = []
    recalled = await memory.read_memory('u','c',ctx,'Atlas-1',scope='episodic')
    assert recalled['matched'] and recalled['results'][0]['source'] == 'episodic'
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_pending_plan_survives_append_and_partial_episode_write(monkeypatch):
    memory = manager()
    for i in range(1,9):
        await commit(memory,i)
    def two_events(**kwargs):
        return response(json.dumps({'rolling_summary':'归档1-4。','episode_updates':[event(1), event(2)]}))
    memory._client.messages.create = AsyncMock(side_effect=two_events)
    original = memory._episodic.upsert
    fail_second = True
    def fail_once(ids, documents, metadatas):
        nonlocal fail_second
        if fail_second and memory._episodic.upserts == 1:
            fail_second = False
            raise RuntimeError('mock partial write')
        original(ids,documents,metadatas)
    monkeypatch.setattr(memory._episodic,'upsert',fail_once)
    await memory._compress('u','c')
    first = next(iter(memory._episodic.rows))
    assert await memory._redis.llen(memory._wm_key('u','c')) == 16
    await commit(memory,9)
    await memory._compress('u','c')
    assert memory._client.messages.create.await_count == 1
    assert first in memory._episodic.rows and len(memory._episodic.rows) == 2
    turns,_=complete_turns(await memory._get_working_memory('u','c'))
    assert [t.ref for t in turns] == ['5','6','7','8','9']
    assert await memory._redis.get(memory._summary_key('u','c')) == '归档1-4。'
    await memory._redis.aclose()


def test_archive_source_and_feedback_are_distinct_and_safe():
    from memory.records import validate_archive, ArchiveValidationError
    warnings=[]
    data={'rolling_summary':'摘要' * 450,'episode_updates':[
        {**event(1), 'source_turns':[1,5], 'feedback_source_turn':'5', 'user_feedback':'resolved'},
        event(6),
    ]}
    summary, episodes=validate_archive(data, {'1','2','3','4'}, {}, {'5','6','7','8'}, warnings)
    assert len(summary) == 800 and len(episodes) == 1
    assert episodes[0]['source_turns'] == ['1'] and episodes[0]['feedback_source_turn'] == '5'
    assert {w['code'] for w in warnings} == {'bounded_summary','retained_sources_excluded','retained_event_deferred'}
    data['episode_updates'][0]['user_feedback'] = ['resolved']
    with pytest.raises(ArchiveValidationError) as exc:
        validate_archive(data, {'1'}, {}, {'5','6'})
    assert exc.value.path == '$.episode_updates[0].user_feedback'


def test_profile_projection_explicit_sdk_and_example_language():
    patch=profile_patch({'sdk':'OpenRouter','operating_system':'Windows'},'我使用Windows系统，想通过Python SDK接入OpenRouter。')
    assert patch['sdk']=='Python SDK' and patch['operating_system']=='Windows'
    patch=profile_patch({'programming_language':'Python','answer_style':'concise'},'请记住，以后优先给我Python代码示例，回答尽量简洁。')
    assert patch['code_language']=='Python' and patch['answer_style']=='concise'
    assert 'programming_language' not in patch
    assert profile_patch({},'以后请给我Java代码示例。')['code_language']=='Java'
    assert profile_patch({'sdk':'OpenRouter'},'我使用OpenRouter平台，没有确定SDK。') == {}
    assert profile_patch({},'本次使用Python代码示例。') == {}


@pytest.mark.asyncio
async def test_concurrent_append_and_archive_stale_feedback():
    memory = manager()
    for i in range(1, 9):
        await commit(memory, i)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(**kwargs):
        entered.set()
        await release.wait()
        return make_archive(**kwargs)

    memory._client.messages.create.side_effect = delayed
    task = asyncio.create_task(memory._compress("u", "c"))
    await entered.wait()
    state = {"event_states": {"task": {"source_turns": ["1"], "entities": ["API"],
        "response_status": "answered", "user_feedback": "resolved", "version": 9, "feedback_source_turn": "9"}}}
    await commit(memory, 9, state=state)
    release.set()
    await task
    turns, fragments = complete_turns(await memory._get_working_memory("u", "c"))
    assert not fragments and [t.ref for t in turns] == ["5", "6", "7", "8", "9"]
    stored = json.loads(next(iter(memory._episodic.rows.values()))[1]["event"])
    assert stored["user_feedback"] == "resolved"
    await memory._redis.aclose()


def event(source, topic=None):
    return {"topic": topic or f"API事件{source}", "entities": ["API"], "problem": "API故障",
            "solution": "建议检查配置", "response_status": "answered", "user_feedback": None,
            "source_turns": [str(source)]}


@pytest.mark.asyncio
async def test_event_stable_identity_limit_expiry_and_targeted_status():
    memory = manager()
    await memory._store_episodic("u", "c", [event(1)], {})
    event_id = next(iter(memory._episodic.rows))
    await memory._store_episodic("u", "c", [event(1)], {})
    assert list(memory._episodic.rows) == [event_id]
    candidates = list((await memory._session_events("u", "c")).values())
    state = apply_event_updates({"memory_turn": 5}, [{"event_id": event_id, "action": "resolved", "entities": []}],
                                "这个问题已经解决了", candidates)
    await memory._refresh_archived_status("u", "c", state)
    stored = json.loads(memory._episodic.rows[event_id][1]["event"])
    assert stored["user_feedback"] == "resolved"
    await memory._store_episodic("u", "other", [event(i) for i in range(2, 14)], {})
    assert len(memory._episodic.rows) == 10
    await memory._store_episodic("other", "c", [event(1)], {})
    assert len(memory._episodic.rows) == 11
    doc, meta = next(iter(memory._episodic.rows.values()))
    meta["expires_at"] = time.time()-1
    await memory._prune_memory("u")
    assert len(memory._episodic.rows) == 10
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_profile_patch_validation_version_and_expiry():
    memory = manager()
    patch = profile_patch({"code_language": "Python", "answer_style": "concise", "sdk": "invented"},
                          "请记住，以后优先给我Python代码示例，回答尽量简洁。")
    assert patch == {"code_language": "Python", "answer_style": "concise"}
    assert profile_patch({"code_language": "JavaScript"}, "以后优先用JavaScript") == {"code_language": "JavaScript"}
    assert profile_patch({"code_language": "JavaScript"}, "这次用JavaScript") == {}
    await memory.apply_profile_patch("u", patch, 10)
    await memory.apply_profile_patch("u", {"code_language": "JavaScript"}, 20)
    await memory.apply_profile_patch("u", {"code_language": "Python"}, 15)
    assert (await memory._get_profile("u"))["code_language"] == "JavaScript"
    assert profile_patch({"code_language": "JavaScript"}, "这次用JavaScript代码示例") == {}
    await memory.apply_profile_patch("u", {"code_language": None}, 30)
    assert "code_language" not in await memory._get_profile("u")
    assert await memory._get_profile("other") == {}
    memory._profile.rows["user_profile:u"][1]["expires_at"] = time.time()-1
    assert await memory._get_profile("u") == {}
    await memory._prune_memory("u")
    assert not memory._profile.rows
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_read_memory_scope_hits_misses_initial_dedup_and_failure():
    from dataclasses import replace
    from tooling.agent_tool_guard import AgentToolGuard

    memory = manager()
    for i in range(1, 6):
        await commit(memory, i)
    await commit(memory, 1, user="other", message="秘密 Atlas-1")
    ctx = await memory.get_context("u", "c", "无关")
    assert [t.ref for t in ctx.selected_turns] == ["2", "3", "4", "5"]
    found = await memory.read_memory("u", "c", ctx, "Atlas-1", "conversation")
    assert found["success"] and found["matched"] and found["results"][0]["turn"] == "1"
    assert found["deduplicated_count"] == 0 and found["retrieval_status"] == "complete"
    for user, conv, query in [("other", "c", "Atlas-1"), ("u", "different", "Atlas-1"), ("u", "c", "")]:
        rejected = await memory.read_memory(user, conv, ctx, query)
        assert not rejected["success"] and not rejected["matched"] and not rejected["results"]
        assert rejected["deduplicated_count"] == 0 and rejected["retrieval_status"] == "failed"
    shown = await memory.read_memory("u", "c", ctx, "Atlas-5", "conversation")
    assert shown["success"] and shown["matched"] and shown["results"] == []
    assert shown["deduplicated_count"] == 1 and "均已注入" in shown["note"]
    mixed = await memory.read_memory("u", "c", ctx, "API", "conversation", 1)
    assert mixed["matched"] and mixed["deduplicated_count"] == 4
    assert [r["turn"] for r in mixed["results"]] == ["1"]
    complete = ctx.selected_turns[-1]
    ctx.selected_turns[-1] = replace(complete, assistant=replace(complete.assistant, content="节选"))
    excerpt = await memory.read_memory("u", "c", ctx, "Atlas-5", "conversation")
    assert excerpt["matched"] and excerpt["deduplicated_count"] == 0
    assert excerpt["results"][0]["turn"] == "5"
    ctx.selected_turns[-1] = complete
    missing = await memory.read_memory("u", "c", ctx, "zebra", "conversation")
    assert missing["success"] and not missing["matched"] and not missing["results"]
    assert missing["deduplicated_count"] == 0 and missing["retrieval_status"] == "complete"
    memory._episodic.fail_query = True
    unavailable = await memory.read_memory("u", "c", ctx, "zebra", "episodic")
    assert not unavailable["success"] and not unavailable["matched"] and not unavailable["results"]
    assert unavailable["retrieval_status"] == "failed" and unavailable["deduplicated_count"] == 0
    empty_partial = await memory.read_memory("u", "c", ctx, "zebra", "all")
    assert not empty_partial["success"] and not empty_partial["matched"]
    assert empty_partial["retrieval_status"] == "partial"
    shown_partial = await memory.read_memory("u", "c", ctx, "Atlas-5", "all")
    assert not shown_partial["success"] and shown_partial["matched"] and not shown_partial["results"]
    assert shown_partial["deduplicated_count"] == 1 and shown_partial["retrieval_status"] == "partial"
    # The normal tool guard must preserve verified conversation matches during an episodic outage.
    partial = await AgentToolGuard().execute(build_memory_tool(memory), Request("历史", "u", "c", memory_context=ctx),
                                             {"query": "API", "scope": "all", "limit": 3})
    assert not partial["success"] and partial["matched"] and partial["degraded"]
    assert partial["error"] == "memory_backend_unavailable" and partial["retrieval_status"] == "partial"
    assert partial["deduplicated_count"] == 4 and partial["results"][0]["turn"] == "1"
    assert partial["memory_handler_executed"] and partial["failure_type"] == "memory_backend_unavailable"
    assert memory._client.messages.create.await_count == 0
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_episodic_recall_deduplicates_only_effectively_matched_complete_evidence():
    memory = manager()
    login = {**event(1, "401认证错误"), "problem": "API返回401认证错误。"}
    rate = {**event(2, "429限流错误"), "problem": "API返回429限流错误。"}
    await memory._store_episodic("u", "old", [login, rate], {})
    await memory._store_episodic("other", "old", [event(3, "403权限错误")], {})
    await memory._store_episodic("u", "old", [event(4, "403权限错误")], {})
    for _, metadata in memory._episodic.rows.values():
        if metadata["user_id"] == "u" and json.loads(metadata["event"])["topic"] == "403权限错误":
            metadata["expires_at"] = time.time() - 1
    ctx = await memory.get_context("u", "c", "401认证错误")
    assert [e["topic"] for e in ctx.episodes] == ["401认证错误"]
    all_shown = await memory.read_memory("u", "c", ctx, "API 401", "episodic")
    assert all_shown["success"] and all_shown["matched"] and not all_shown["results"]
    assert all_shown["deduplicated_count"] == 1 and "直接使用" in all_shown["note"]
    partial = await memory.read_memory("u", "c", ctx, "API错误 401 429", "episodic")
    assert partial["success"] and partial["matched"] and partial["deduplicated_count"] == 1
    assert [e["topic"] for e in partial["results"]] == ["429限流错误"]
    irrelevant = await memory.read_memory("u", "c", ctx, "API 403", "episodic")
    assert irrelevant["success"] and not irrelevant["matched"] and not irrelevant["results"]
    assert irrelevant["deduplicated_count"] == 0
    # Same ID and same short solution, but a changed problem must be delivered as new evidence.
    later = {**login, "event_id": ctx.episodes[0]["event_id"], "problem": "API返回401，新增环境细节。"}
    await memory._store_episodic("u", "old", [later], {})
    changed = await memory.read_memory("u", "c", ctx, "API 401", "episodic")
    assert changed["matched"] and changed["deduplicated_count"] == 0
    assert changed["results"][0]["problem"] == later["problem"]
    # The initially injected document omits part of a long problem even with identical event metadata.
    longer = {**later, "problem": "API 401 " + "环境检查" * 30 + "额外细节"}
    await memory._store_episodic("u", "old", [longer], {})
    excerpt_ctx = await memory.get_context("u", "c", "API 401")
    assert "额外细节" not in excerpt_ctx.episodes[0]["document"]
    excerpt = await memory.read_memory("u", "c", excerpt_ctx, "API 401", "episodic")
    assert excerpt["matched"] and excerpt["deduplicated_count"] == 0
    assert excerpt["results"][0]["problem"] == longer["problem"]
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_agent_recall_then_knowledge_preserves_tool_pairs(monkeypatch, tmp_path):
    from core import memory_trace
    monkeypatch.setenv("MODELDESK_EVIDENCE_TRACE", "true")
    monkeypatch.setenv("MODELDESK_MEMORY_TRACE", "true")
    monkeypatch.setattr(memory_trace, "DIRECTORY", tmp_path)
    memory = manager()
    for i in range(1, 6):
        await commit(memory, i, user="demo-account")
    read = {"type": "tool_use", "id": "read-id", "name": "read_memory",
            "input": {"query": "Atlas-1", "scope": "conversation"}}
    rag = {"type": "tool_use", "id": "rag-id", "name": "search_knowledge_base", "input": {"query": "API"}}
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
        response(blocks=[read], stop_reason="tool_use"), response(blocks=[rag], stop_reason="tool_use"),
        response("已找到历史和资料")])))
    agent = GeneralAgent(client, "mock")
    tool = make_tool("search_knowledge_base", "mock knowledge", {"query": {"type": "string"}},
                     lambda req, args: {"success": True, "results": ["mock evidence"]}, required=["query"])
    agent.set_shared_tools({"read_memory": build_memory_tool(memory), tool.name: tool})
    async with memory_trace.request("demo-account", "client-test", "c") as observation:
        ctx = await memory.get_context("demo-account", "c", "Atlas-1")
        assert ctx.history_coverage()['displayed_turns'] == ['2','3','4','5']
        assert ctx.history_coverage()['readable_omitted_turns'] == ['1']
        req = Request(message="以前的 Atlas-1", user_id="demo-account", conv_id="c",
                      memory_context=ctx, context=ctx.to_prompt_text())
        assert 'Atlas-1' not in req.context and '"readable_omitted_turns": ["1"]' in req.context
        result = await agent._call_llm(req)
    assert result.content == "已找到历史和资料"
    final = client.messages.create.await_args_list[-1].kwargs["messages"]
    refs = [(block["type"], block.get("id") or block.get("tool_use_id"))
            for msg in final if isinstance(msg["content"], list) for block in msg["content"]]
    assert refs == [("tool_use", "read-id"), ("tool_result", "read-id"),
                    ("tool_use", "rag-id"), ("tool_result", "rag-id")]
    assert "Atlas-1" in final[-3]["content"][0]["content"]
    assert "mock evidence" in final[-1]["content"][0]["content"]
    recall = next(e for e in observation.events if e["event"]=="memory_tool")
    assert recall["executed"] and recall["result"]["results"][0]["turn"] == "1"
    confirmed = [e["stage_call"] for e in observation.events if e["event"]=="model_input" and
                 any(p.get("tool_ref") == recall["tool_ref"] for p in e.get("sources", []))]
    assert confirmed == [2, 3]
    model_inputs=[e for e in observation.events if e['event']=='model_input']
    assert 'read_memory' in model_inputs[0]['tool_names'] and model_inputs[0]['tool_choice']=='provider_default'
    assert model_inputs[-1]['tool_names']==[]
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_token_trigger_before_eight_and_bounded_selection(monkeypatch):
    from memory.records import estimate
    monkeypatch.setenv("MODELDESK_HISTORY_TOKEN_BUDGET", "180")
    memory = manager()
    await commit(memory, 1, answer="详细历史回答" * 80)
    await commit(memory, 2)
    before = await memory.get_context("u", "c", "API")
    assert sum(estimate(t.text) for t in before.selected_turns) <= 180
    await memory.maintain("u", "c")
    assert memory._client.messages.create.await_count == 1
    turns, fragments = complete_turns(await memory._get_working_memory("u", "c"))
    assert not fragments and [t.ref for t in turns] == ["2"]
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_read_memory_reuse_and_per_agent_limit():
    memory = manager()
    for i in range(1, 6):
        await commit(memory, i)
    ctx = await memory.get_context("u", "c", "Atlas-1")
    def call(ident, query):
        return {"type":"tool_use","id":ident,"name":"read_memory",
                "input":{"query":query,"scope":"conversation"}}
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
        response(blocks=[call("one","Atlas-1"), call("two","Atlas-1"), call("three","different")],
                 stop_reason="tool_use"), response("完成")])))
    original = memory.read_memory
    memory.read_memory = AsyncMock(side_effect=original)
    agent = GeneralAgent(client, "mock")
    agent.set_shared_tools({"read_memory":build_memory_tool(memory)})
    result = await agent._call_llm(Request("历史问题","u","c",memory_context=ctx))
    assert memory.read_memory.await_count == 1
    logs = [t for t in result.tool_traces if t.get("tool_name") == "read_memory"]
    assert logs[1]["reused"] and logs[2]["result_success"] is False
    assert logs[2]["error"] == "memory_read_limit"
    await memory._redis.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [True, False])
async def test_recall_dedup_exhaustion_and_final_memory_boundary(monkeypatch, tmp_path, invalid):
    """Synthetic regression for already shown evidence and the terminal tool boundary."""
    from contextvars import ContextVar
    from core import memory_trace, evidence_trace
    monkeypatch.setenv("MODELDESK_AGENT_MAX_MODEL_REQUESTS", "3")
    monkeypatch.setenv("MODELDESK_EVIDENCE_TRACE", "true")
    monkeypatch.setenv("MODELDESK_MEMORY_TRACE", "true")
    monkeypatch.setattr(memory_trace, "DIRECTORY", tmp_path)
    recorder = evidence_trace.Recorder("r9", tmp_path)
    monkeypatch.setattr(evidence_trace, "_current", ContextVar("test_r9_evidence", default=recorder))
    memory = manager()
    user, conv = "demo-account", "c"
    questions = [
        "我使用Windows系统，通过Python SDK接入OpenRouter。",
        "优先给Python代码示例，回答尽量简洁。",
        "我的API调用失败了。",
        "返回401认证错误。",
        "现在认证问题解决了，但是出现了429。",
        "查询模拟账户Credits余额。",
        "取消余额查询，继续解决429。",
        "哪些模型支持图片输入？",
    ]
    for i, question in enumerate(questions, 1):
        await commit(memory, i, user=user, conv=conv, message=question)
    summary = "用户API调用返回401认证错误，已解决（用户确认）。随后出现429限流错误。"
    episode = {**event(4, "401认证错误"), "problem": "API调用返回401认证失败。",
               "solution": "确认Key正确加载及请求头格式。"}
    memory._client.messages.create = AsyncMock(return_value=response(json.dumps({
        "rolling_summary": summary, "episode_updates": [episode],
    }, ensure_ascii=False)))
    await memory.maintain(user, conv)
    before = await memory._redis.lrange(memory._wm_key(user, conv), 0, -1)
    episode_rows = dict(memory._episodic.rows)
    assert len(before) == 8 and episode_rows
    assert await memory._redis.get(memory._summary_key(user, conv)) == summary
    question = "我之前遇到过哪些API错误？"
    protocol = ('<｜｜DSML｜｜tool_calls>\n'
                '<｜｜DSML｜｜invoke name="read_memory">\n'
                '<｜｜DSML｜｜parameter name="query" string="true">synthetic-history</｜｜DSML｜｜parameter>\n'
                '</｜｜DSML｜｜invoke>\n</｜｜DSML｜｜tool_calls>')
    final_text = protocol if invalid else "你遇到过401认证错误（已解决）和429限流错误。"
    calls = [
        {"type": "tool_use", "id": "one", "name": "read_memory",
         "input": {"query": "API错误 401 429 认证 限流", "scope": "all", "limit": 3}},
        {"type": "tool_use", "id": "two", "name": "read_memory",
         "input": {"query": "401 认证错误 429 限流", "scope": "conversation", "limit": 3}},
    ]
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
        *(response(blocks=[call], stop_reason="tool_use") for call in calls),
        response(final_text),
    ])))
    agent = GeneralAgent(client, "mock")
    agent.set_shared_tools({"read_memory": build_memory_tool(memory)})
    memory.read_memory = AsyncMock(side_effect=memory.read_memory)
    async with memory_trace.request(user, "r9", conv) as observation:
        ctx = await memory.get_context(user, conv, question)
        assert ctx.history_coverage()["displayed_turns"] == ["5", "6", "7", "8"]
        assert ctx.episodes[0]["topic"] == "401认证错误"
        result = await agent.handle(Request(question, user, conv, context=ctx.to_prompt_text(), memory_context=ctx))
        assert client.messages.create.await_count == 3
        assert memory.read_memory.await_count == 1
        observed = [e for e in observation.events if e["event"] == "memory_tool"]
        assert observed[0]["executed"] and observed[0]["result"]["success"]
        assert observed[0]["result"]["matched"] and observed[0]["result"]["results"] == []
        # The unchanged literal matcher finds R5 and the 401 episode in this compact fixture.
        assert observed[0]["deduplicated_count"] == 2 and observed[0]["new_result_count"] == 0
        assert observed[0]["retrieval_status"] == "complete" and "均已注入" in observed[0]["result"]["note"]
        assert not observed[1]["executed"] and observed[1]["result"]["error"] == "memory_read_limit"
        assert observed[1]["retrieval_status"] == "not_executed" and not observed[1]["matched"]
        assert result.tool_traces[0]["matched"] and result.tool_traces[0]["deduplicated_count"] == 2
        evidence_result = next(e for e in recorder.events if e["event"] == "tool_result")
        assert evidence_result["matched"] is True and evidence_result["deduplicated_count"] == 2
        wire = recorder.blobs[evidence_result["wire_content"]["ref"]]["content"]
        assert json.loads(wire)["matched"] is True and json.loads(wire)["results"] == []
        inputs = [e for e in observation.events if e["event"] == "model_input"]
        assert inputs[-1]["tool_names"] == []
        final_prompt = client.messages.create.await_args_list[-1].kwargs["system"]
        assert "工具已全部关闭" in final_prompt and "命中但已全部去重" in final_prompt
        assert "不得把工具调用协议" in final_prompt and "最终答复不得直接输出内部工具调用协议" in final_prompt
        loop = result.tool_traces[-1]
        assert loop["model_requests"] == 3 and loop["tool_executions"] == 1
        errors = [e for e in observation.events if e["event"] == "agent_output_validation"]
        if invalid:
            assert not result.success and result.status == "failed"
            assert result.error_code == "invalid_agent_output" and agent.stats.success == 0
            assert loop["termination_reason"] == "invalid_final_output"
            assert errors[0]["reason"] == "raw_tool_protocol" and errors[0]["model_round"] == 3
            assert errors[0]["output_chars"] == len(protocol) and "DSML" not in str(errors)
            assert any(e["event"] == "agent_output_validation" for e in recorder.events)
            assert protocol not in result.content
        else:
            assert result.success and result.status == "success" and not errors
            assert result.content == final_text
        async with memory.conversation(user, conv):
            await memory.commit_turn(user, conv, "r9", question, {
                "request_id": "r9", "response": result.content, "status": result.status,
                "error_code": result.error_code,
            }, state=ctx.state)
        receipt = await memory.get_turn_receipt(user, conv, "r9")
        assert receipt["response"]["status"] == result.status
        if invalid:
            assert await memory._redis.lrange(memory._wm_key(user, conv), 0, -1) == before
            assert protocol not in json.dumps(receipt, ensure_ascii=False)
        else:
            assert await memory._redis.llen(memory._wm_key(user, conv)) == 10
        assert await memory._redis.get(memory._summary_key(user, conv)) == summary
        assert memory._episodic.rows == episode_rows
        next_context = await memory.get_context(user, conv, "我的偏好是什么？")
        assert "DSML" not in next_context.to_prompt_text()
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_cross_session_episode_scope_and_explicit_cancellation():
    from core.conversation_state import finish_memory_turn
    memory = manager()
    await memory._store_episodic("u", "previous", [event(1, "API Atlas")], {})
    await memory._store_episodic("other", "previous", [event(1, "API Atlas")], {})
    hits = await memory._search_episodic("u", "current", "Atlas API", strict=True)
    assert len(hits) == 1 and hits[0]["same_session"] is False
    from memory.records import event_matches
    assert not event_matches({**event(1), "entities":["429","API"]}, "API 401")
    state = finish_memory_turn({"intent_tasks":{"active":["billing"]},"entities":{}}, 1, "answered", "查余额")
    state["memory_turn"] = 1
    state = apply_event_updates(state, [{"intent":"billing","action":"cancelled","entities":[]}], "不用查余额了")
    row = next(iter(state["event_states"].values()))
    assert row["response_status"] == "cancelled" and row["user_feedback"] is None
    assert not state["intent_tasks"]["active"] and "negated" not in state["intent_tasks"]
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_failed_existing_task_updates_status_but_preserves_turn_pair():
    memory = manager()
    await commit(memory, 1, state={"intent_tasks":{"active":["rate_limit"]}, "entities":{"error_code":["429"]}})
    state_key = memory._state_key("u","c")
    current = json.loads(await memory._redis.get(state_key))
    async with memory.conversation("u","c"):
        await memory.commit_turn("u","c","failed","继续429",{"status":"failed","response":"失败"},state=current)
    failed = json.loads(await memory._redis.get(state_key))
    assert failed["memory_turn"] == 1
    assert next(iter(failed["event_states"].values()))["response_status"] == "failed"
    assert len(await memory._get_working_memory("u","c")) == 2
    await commit(memory, 2, state=failed)
    recovered = json.loads(await memory._redis.get(state_key))
    assert recovered["memory_turn"] == 2
    assert next(iter(recovered["event_states"].values()))["response_status"] == "answered"
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_tool_result_metadata_is_limited_to_execution_facts():
    memory = manager()
    trace = {"tool_calls":[{"tool_name":"lookup_error_code", "success":True, "result_success":True,
                            "input":{"secret":"do-not-store"}, "result":{"raw":"do-not-store"}}]}
    await memory.commit_turn("u","c","one","401是什么",{"status":"success","response":"认证失败",
                             "tools_used":["lookup_error_code"],"request_id":"r"},trace)
    turns, fragments = complete_turns(await memory._get_working_memory("u","c"))
    assert not fragments and len(turns)==1
    assert turns[0].record()["tool_facts"] == [{"tool":"lookup_error_code","execution_success":True,
                                               "result_success":True,"reused":False}]
    assert "do-not-store" not in json.dumps(turns[0].record())
    await memory._redis.aclose()


@pytest.mark.asyncio
async def test_archived_task_correction_and_feedback_across_next_compression():
    memory = manager()
    state_key = memory._state_key('u', 'c')
    await commit(memory, 1, message='API 返回401',
                 state={'intent_tasks': {'active': ['technical_login']}, 'entities': {'error_code': ['401']}})
    for number in range(2, 9):
        state = json.loads(await memory._redis.get(state_key))
        state['intent_tasks']['active'] = []
        await commit(memory, number, state=state)
    first_event = {'topic':'认证错误', 'intent':'technical_login', 'entities':['401'], 'problem':'API 返回401',
                   'solution':'检查认证', 'response_status':'answered', 'user_feedback':None, 'source_turns':['1']}
    memory._client.messages.create = AsyncMock(return_value=response(json.dumps({
        'rolling_summary':'此前报告401。','episode_updates':[first_event]})))
    await memory._compress('u','c')
    ctx = await memory.get_context('u','c','API 401')
    assert ctx.state['memory_archived_through'] == '4'
    ident = ctx.event_candidates[0]['event_id']
    q = '我之前提过的错误码不是401，是403。'
    from core.memory_protocol import history_question
    assert not history_question(q)
    assert history_question('我之前提过的错误码是什么？')
    corrected = apply_event_updates(ctx.state,[{'event_id':ident,'action':'corrected','entities':['403']}],q,ctx.event_candidates)
    assert len(corrected['event_states']) == 1
    assert next(iter(corrected['event_states'].values()))['event_id'] == ident
    await commit(memory,9,message=q,state=corrected)
    q = '我之前提过的问题已经解决了。'
    ctx=await memory.get_context('u','c','403')
    resolved=apply_event_updates(ctx.state,[{'source_turn':'1','intent':'technical_login','action':'resolved','entities':[]}],q,ctx.event_candidates)
    await commit(memory,10,message=q,state=resolved)
    archive=(await memory._session_events('u','c'))[ident]
    assert archive['entities']==['403'] and archive['user_feedback']=='resolved' and archive['feedback_source_turn']=='10'
    for number in (11,12):
        current=json.loads(await memory._redis.get(state_key));current['intent_tasks']['active']=[]
        await commit(memory,number,state=current)
    def second_archive(**kwargs):
        payload=json.loads(kwargs['messages'][0]['content'].splitlines()[-1])
        assert payload['old_summary']=='此前报告401。'
        assert payload['existing_events'][0]['event_id']==ident
        assert payload['existing_events'][0]['entities']==['403']
        assert payload['existing_events'][0]['feedback_source_turn']=='10'
        assert {r['turn'] for r in payload['retained_user_feedback']}=={'9','10','11','12'}
        return response(json.dumps({'rolling_summary':'实际为403，已解决。','episode_updates':[
            {**first_event,'event_id':ident,'entities':['403'],'user_feedback':'resolved','feedback_source_turn':'10'}]}))
    memory._client.messages.create=AsyncMock(side_effect=second_archive)
    await memory._compress('u','c')
    ctx=await memory.get_context('u','c','403')
    assert ctx.summary=='实际为403，已解决。' and len(ctx.event_candidates)==1
    assert ctx.event_candidates[0]['user_feedback']=='resolved'
    assert len(ctx.state['event_states'])==1
    await memory._redis.aclose()


def test_archive_overlay_uses_feedback_source_not_later_processing_version():
    event_data={'event_id':'event','intent':'technical_login','source_turns':['1'],'entities':['401'],
                'response_status':'answered','user_feedback':'resolved','feedback_source_turn':'5'}
    state={'event_states':{'task':{'intent':'technical_login','source_turns':['1'],'entities':['401'],
        'response_status':'answered','user_feedback':'still_failing','feedback_source_turn':'2','version':6}}}
    updated=MemoryManager._overlay_event(event_data,state)
    assert updated['user_feedback']=='resolved' and updated['feedback_source_turn']=='5'
    state['event_states']['task'].update(user_feedback='still_failing',feedback_source_turn='7',version=7)
    updated=MemoryManager._overlay_event(updated,state)
    assert updated['user_feedback']=='still_failing' and updated['feedback_source_turn']=='7'
