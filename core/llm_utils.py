"""LLM response helpers shared by Anthropic-compatible providers."""
from typing import Any, Iterable, List
from urllib.parse import urlsplit
import time

from core.performance import record_llm_call


async def create_message(client: Any, *, stage: str = "unspecified", **kwargs: Any) -> Any:
    """Call bounded support tasks without DeepSeek's implicit thinking budget.

    DeepSeek enables thinking by default, and those tokens share max_tokens with
    the answer. A short JSON request can therefore finish with thinking only.
    Use extra_body for compatibility with the pinned Anthropic SDK; leave other
    providers and explicitly configured thinking modes unchanged.
    """
    from core.deadline import require
    require(stage)
    if urlsplit(str(getattr(client, "base_url", ""))).hostname == "api.deepseek.com":
        extra_body = dict(kwargs.get("extra_body") or {})
        if "thinking" not in kwargs and "thinking" not in extra_body:
            extra_body["thinking"] = {"type": "disabled"}
            kwargs["extra_body"] = extra_body
    started, response, status = time.monotonic(), None, "error"
    from core.context_observation import summarize_request
    context_stats = summarize_request(kwargs)
    from core import evidence_trace as evidence
    from core import memory_trace
    memory_call = None
    try:
        call_id = evidence.model_start(stage, kwargs)
    except Exception:
        call_id = None
    try:
        from core.deadline import wait
        async def invoke():
            nonlocal memory_call
            memory_call = memory_trace.model_start(stage, kwargs)
            return await client.messages.create(**kwargs)
        response = await wait(invoke, stage=stage)
        status = "success"
        return response
    finally:
        record_llm_call(stage, kwargs.get("model", "unknown"), started, status, response, context_stats=context_stats)
        memory_trace.model_end(stage, memory_call, status, response, (time.monotonic()-started)*1000)
        try:
            evidence.model_end(stage, call_id, status, response, (time.monotonic()-started)*1000)
        except Exception:
            pass


def extract_text_content(content: Iterable[Any], separator: str = "\n") -> str:
    """Return text blocks from Anthropic-style response content."""
    texts: List[str] = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return separator.join(t for t in texts if t)
