"""请求串行化与有界后台记忆维护。"""
import asyncio
import logging
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


class ConversationBusyError(RuntimeError):
    pass


class LeaseLostError(RuntimeError):
    pass


class KeyedLocks:
    """同进程按键 FIFO 排队，无等待者时回收锁。"""
    def __init__(self):
        self._locks = {}

    @asynccontextmanager
    async def hold(self, key):
        lock, users = self._locks.get(key, (asyncio.Lock(), 0))
        self._locks[key] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            _, users = self._locks[key]
            if users == 1:
                del self._locks[key]
            else:
                self._locks[key] = (lock, users - 1)


@asynccontextmanager
async def redis_lease(client, key, wait_s=30, lease_s=120):
    """跨进程互斥；续租失败取消持有者，避免失去锁后继续写入。"""
    lock = client.lock(key, timeout=lease_s, blocking_timeout=wait_s, thread_local=False)
    if not await lock.acquire():
        raise ConversationBusyError("当前会话正在处理请求，请稍后重试")
    owner = asyncio.current_task()
    lost = False

    async def renew():
        nonlocal lost
        try:
            while True:
                await asyncio.sleep(lease_s / 3)
                if not await lock.extend(lease_s, replace_ttl=True):
                    raise LeaseLostError("会话锁续租失败")
        except asyncio.CancelledError:
            raise
        except Exception:
            lost = True
            owner.cancel()

    renewal = asyncio.create_task(renew())
    try:
        yield
    except asyncio.CancelledError:
        if lost:
            raise LeaseLostError("会话锁已失效，本次请求已中止") from None
        raise
    finally:
        renewal.cancel()
        await asyncio.gather(renewal, return_exceptions=True)
        try:
            await lock.release()
        except Exception as ex:
            logger.warning("释放会话锁失败: %s", type(ex).__name__)


class MemoryMaintenanceWorker:
    """固定 worker 数量；合并同一会话的归档和清理任务，其他会话保留。"""
    def __init__(self, memory, workers=4, max_pending=256):
        self._memory = memory
        self._worker_count = max(1, workers)
        self._queue = asyncio.Queue(maxsize=max_pending)
        self._pending = {}
        self._observations = {}
        self._scheduled = set()
        self._tasks = []
        self._closed = False

    def start(self):
        self._tasks = [asyncio.create_task(self._worker()) for _ in range(self._worker_count)]

    def submit(self, user_id, conv_id):
        from core import memory_trace
        job = memory_trace.background_job() if memory_trace.enabled(user_id) else None
        if self._closed:
            memory_trace.job_status(job, 'skipped', 'updater_closed')
            return False
        key = (user_id, conv_id)
        if key not in self._scheduled:
            try:
                self._queue.put_nowait(key)
            except asyncio.QueueFull:
                logger.warning("记忆维护队列已满，本次跳过")
                memory_trace.job_status(job, 'skipped', 'queue_full')
                return False
            self._scheduled.add(key)
        self._pending[key] = conv_id
        previous = self._observations.pop(key, None)
        memory_trace.job_status(previous, 'skipped', 'superseded_by_later_submission')
        if job is not None:
            self._observations[key] = job
            memory_trace.job_status(job, 'submitted')
        return True

    async def _worker(self):
        from core import memory_trace
        while not self._closed:
            key = await self._queue.get()
            user_id, _ = key
            try:
                while key in self._pending and not self._closed:
                    conv_id = self._pending.pop(key)
                    job = self._observations.pop(key, None)
                    with memory_trace.background_scope(job):
                        memory_trace.job_status(job, 'running')
                        try:
                            await (self._memory.maintain(user_id, conv_id) if hasattr(self._memory, "maintain") else self._memory.update_profile(user_id, conv_id))
                            memory_trace.job_status(job, 'complete')
                        except asyncio.CancelledError:
                            memory_trace.job_status(job, 'failed', 'cancelled')
                            raise
                        except Exception as ex:
                            memory_trace.job_status(job, 'failed', type(ex).__name__)
                            logger.warning("后台记忆维护失败: %s", type(ex).__name__)
            finally:
                self._scheduled.discard(key)
                self._queue.task_done()

    async def close(self):
        from core import memory_trace
        self._closed = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()
        self._pending.clear()
        for job in self._observations.values():
            memory_trace.job_status(job, 'skipped', 'shutdown_before_start')
        self._observations.clear()
        self._scheduled.clear()
        self._tasks.clear()


# Compatible with callers using the previous class name.
ProfileUpdater = MemoryMaintenanceWorker
