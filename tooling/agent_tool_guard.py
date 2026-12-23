"""Agent handler protection reusing the existing circuit breaker and statistics."""
import asyncio
import inspect
import time
from tooling.tool_manager import CircuitBreaker, ToolStats
from core import deadline


class AgentToolGuard:
    def __init__(self):
        self.states = {}

    async def execute(self, spec, req, args, timeout=30):
        state=self.states.setdefault(spec.name, {'breaker':CircuitBreaker(), 'stats':ToolStats(), 'task':None, 'abandoned':set()})
        breaker,stats=state['breaker'],state['stats']
        started=time.monotonic()
        def error(kind):
            result = {'success':False,'error':kind,'results':[], 'timeout':kind in {'timeout','request_budget_exhausted','shared_execution_budget_exhausted'},
                    'failure_type':kind,'circuit_state':breaker.state.value,
                    'degraded':True,'fallback_reason':kind,'latency_ms':round((time.monotonic()-started)*1000,1)}
            if spec.name == 'read_memory':
                result.update(matched=False, deduplicated_count=0, retrieval_status='failed',
                              note='未取得可确认的检索结果，仍可使用已有上下文。')
            return result
        # A timed-out thread may still run. Do not queue more work behind it.
        try:deadline.require('tool.'+spec.name)
        except deadline.RequestBudgetExceeded:return error('request_budget_exhausted')
        if any(not t.done() for t in state['abandoned']) or (spec.name != 'search_knowledge_base' and state['task'] is not None and not state['task'].done()):
            return error('execution_busy')
        if not breaker.allow():return error('circuit_open')
        generation=breaker.generation
        stats.total+=1
        async def invoke():
            deadline.require('tool.'+spec.name)
            if inspect.iscoroutinefunction(spec.handler):return await spec.handler(req,args)
            result=await asyncio.to_thread(spec.handler,req,args)
            return await result if inspect.isawaitable(result) else result
        task=asyncio.create_task(invoke())
        state['task']=task
        # Consume exceptions even if the caller timed out or was cancelled.
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        task.add_done_callback(lambda t: state['abandoned'].discard(t))
        try:
            result=await deadline.wait(lambda:asyncio.shield(task),timeout,'tool.'+spec.name)
            if isinstance(result,dict) and result.get('error')=='request_budget_exhausted':
                breaker.abandon(generation)
                return error('request_budget_exhausted')
            if (spec.name == 'search_knowledge_base' and isinstance(result,dict)
                    and result.get('success') is False
                    and str(result.get('error','')).startswith('混合检索失败')):
                raise ConnectionError('retrieval infrastructure failure')
            if spec.name == 'read_memory' and isinstance(result, dict) and result.get('error') == 'episodic_unavailable':
                breaker.record_failure(generation)
                stats.failed += 1
                return {**error('memory_backend_unavailable'), **result,
                        'error': 'memory_backend_unavailable', 'memory_handler_executed': True}
            breaker.record_success(generation)
            stats.success+=1
            if isinstance(result,dict):
                result=dict(result)
                result.setdefault('failure_type',None if result.get('success',True) else 'business')
                result.setdefault('timeout',False)
                result['circuit_state']=breaker.state.value
                result.setdefault('degraded',False)
                result.setdefault('fallback_reason',result.get('degradation_reason'))
            return result
        except asyncio.CancelledError:
            if not task.done():state['abandoned'].add(task)
            breaker.abandon(generation)
            raise
        except deadline.RequestBudgetExceeded:
            if not task.done():state['abandoned'].add(task)
            breaker.abandon(generation)
            return error('request_budget_exhausted' if deadline.exhausted() else 'shared_execution_budget_exhausted')
        except (ValueError,PermissionError) as ex:
            breaker.record_success(generation)
            return error('permission' if isinstance(ex,PermissionError) else 'parameter')
        except Exception as ex:
            if not task.done():state['abandoned'].add(task)
            breaker.record_failure(generation);stats.failed+=1
            return error('timeout' if isinstance(ex,(TimeoutError, asyncio.TimeoutError)) else 'connection' if isinstance(ex,ConnectionError) else 'execution_error')
        finally:
            stats.total_latency_ms+=(time.monotonic()-started)*1000
