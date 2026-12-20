"""Optional readiness warmup, without user searches, LLM calls or corpus writes."""
import time


async def prepare_rag(retriever, enabled=False, source='openrouter'):
    report={'enabled': enabled, 'state': 'lazy', 'elapsed_ms': 0.}
    if not enabled:
        return report
    if source != 'openrouter':
        raise ValueError('RAG startup preload requires the read-only OpenRouter snapshot')
    started=time.perf_counter()
    try:
        await retriever.preload()
    except BaseException:
        # Fail startup; never announce ready with a missing model/index.
        report['state']='failed'
        raise
    report.update(state='ready',elapsed_ms=(time.perf_counter()-started)*1000)
    return report
