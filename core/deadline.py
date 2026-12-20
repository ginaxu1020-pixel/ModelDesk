"""Monotonic request budget, shared by parallel tasks; no token scheduler."""
import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import functools
import os
import math
import time

_current = ContextVar('modeldesk_deadline', default=None)


class RequestBudgetExceeded(TimeoutError):
    pass


@dataclass
class Deadline:
    end: float
    reserve: float = 0.
    stages: list = field(default_factory=list)
    clock: object = None
    total_seconds: float | None = None

    def remaining(self):
        return max(0., self.end-self.reserve-(self.clock or time.monotonic)())


def current():
    return _current.get()


def exhausted():
    return current() is not None and current().remaining() <= 0


def metadata():
    d=current()
    return {} if d is None else {'total_ms':None if d.total_seconds is None else d.total_seconds*1000,
        'remaining_work_ms':round(d.remaining()*1000,1),
        'finalization_reserve_ms':d.reserve*1000, 'exhausted_stages':list(d.stages),
        'exhausted':exhausted()}


def require(stage):
    d=current()
    if d is not None and d.remaining()<=0:
        if stage not in d.stages:d.stages.append(stage)
        from core.evidence_trace import emit
        emit('request_budget_exhausted', stage=stage)
        raise RequestBudgetExceeded('request_budget_exhausted:'+stage)


async def wait(factory, limit=None, stage='request'):
    require(stage)  # Factory is not evaluated after expiry.
    d=current()
    timeout=limit
    if d is not None:timeout=min(limit,d.remaining()) if limit is not None else d.remaining()
    try:
        if timeout is None:return await factory()
        return await asyncio.wait_for(factory(), timeout=timeout)
    except TimeoutError:
        require(stage)  # Global expiry is distinct from an independent service timeout.
        raise


@asynccontextmanager
async def request_budget(seconds=None, reserve=None):
    if current() is not None:
        yield current();return
    seconds=float(os.getenv('MODELDESK_REQUEST_TIMEOUT_S','50')) if seconds is None else seconds
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('request timeout must be finite and positive')
    reserve=min(.5,seconds*.1) if reserve is None else reserve
    if not math.isfinite(reserve) or not 0<=reserve<seconds:raise ValueError('invalid finalization reserve')
    d=Deadline(time.monotonic()+seconds, reserve,total_seconds=seconds)
    token=_current.set(d)
    try:
        async with asyncio.timeout(seconds):yield d
    finally:_current.reset(token)


def request_scope(method):
    @functools.wraps(method)
    async def wrapped(*args, **kwargs):
        async with request_budget():return await method(*args,**kwargs)
    return wrapped
