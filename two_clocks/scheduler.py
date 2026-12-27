"""Scheduling policy: admission and per-step plans.

A scheduler turns engine state into a StepPlan. The engine executes the plan.
Policies with different chunk sizes, decode batching or admission priorities
can subclass `Scheduler` without touching the engine or the runner.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .request import Phase, RequestState


@dataclass
class PrefillChunk:
    request: RequestState
    start: int
    end: int

    @property
    def is_final(self) -> bool:
        return self.end == len(self.request.prompt_ids)


@dataclass
class StepPlan:
    decodes: list[RequestState] = field(default_factory=list)   # executed in list order
    prefill: PrefillChunk | None = None                        # executed after decodes
    # M2 only: chunks run together in one batched prefill forward. M0/M1 engines
    # read `prefill` and ignore this list.
    prefills: list[PrefillChunk] = field(default_factory=list)


class Scheduler:
    def admit(self, waiting: deque[RequestState], active: list[RequestState],
              max_active: int) -> list[RequestState]:
        raise NotImplementedError

    def plan(self, active: list[RequestState]) -> StepPlan:
        raise NotImplementedError


class FifoChunkedScheduler(Scheduler):
    """Official reference policy.

    * Admit FIFO while fewer than `max_active` requests are active.
    * Each step: one decode per already-decoding request, in admission order,
      then one `chunk_size`-token prefill chunk for the oldest prefilling request.
    """

    def __init__(self, chunk_size: int = 128):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size

    def admit(self, waiting, active, max_active):
        admitted = []
        while waiting and len(active) + len(admitted) < max_active:
            admitted.append(waiting.popleft())
        return admitted

    def plan(self, active):
        ordered = sorted(active, key=lambda r: r.admit_seq)
        plan = StepPlan(decodes=[r for r in ordered if r.phase is Phase.DECODE])
        for r in ordered:
            if r.phase is Phase.PREFILL:
                start = r.prefill_pos
                end = min(start + self.chunk_size, len(r.prompt_ids))
                plan.prefill = PrefillChunk(r, start, end)
                break
        return plan


class FifoBatchedPrefillScheduler(FifoChunkedScheduler):
    """M2 policy: same admission and decode order as the reference, but the
    prefill phase takes up to `max_prefill_requests` prefilling requests in
    admission order, each with up to `chunk_size` prompt tokens, capped at
    `max_prefill_tokens` useful tokens per step.
    """

    def __init__(self, chunk_size: int = 128, max_prefill_requests: int = 2,
                 max_prefill_tokens: int = 256):
        super().__init__(chunk_size)
        if max_prefill_requests < 1 or max_prefill_tokens < 1:
            raise ValueError("prefill limits must be positive")
        self.max_prefill_requests = max_prefill_requests
        self.max_prefill_tokens = max_prefill_tokens

    def plan(self, active):
        ordered = sorted(active, key=lambda r: r.admit_seq)
        plan = StepPlan(decodes=[r for r in ordered if r.phase is Phase.DECODE])
        budget = self.max_prefill_tokens
        for r in ordered:
            if len(plan.prefills) == self.max_prefill_requests or budget == 0:
                break
            if r.phase is Phase.PREFILL:
                start = r.prefill_pos
                end = min(start + self.chunk_size, len(r.prompt_ids), start + budget)
                plan.prefills.append(PrefillChunk(r, start, end))
                budget -= end - start
        plan.prefill = plan.prefills[0] if plan.prefills else None
        return plan
