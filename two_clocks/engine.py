"""Engine: owns request state and executes scheduler plans through a runner."""
from __future__ import annotations

from collections import deque
from typing import Callable

from .request import Phase, RequestState
from .runner import TargetRunner
from .scheduler import Scheduler, StepPlan

Emit = Callable[[str, int], None]


class Engine:
    """Implements the judge contract: `step(arrivals, emit) -> None`."""

    def __init__(self, runner: TargetRunner, scheduler: Scheduler, max_active: int = 8):
        self.runner = runner
        self.scheduler = scheduler
        self.max_active = max_active
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []
        self._arrival_seq = 0
        self._admit_seq = 0
        self.steps = 0
        self.counters = {"decode_forwards": 0, "prefill_chunks": 0,
                         "prefill_tokens": 0, "emitted": 0, "finished": 0}

    # ---- contract -----------------------------------------------------
    def step(self, arrivals: list[dict], emit: Emit) -> None:
        for req in arrivals:
            self._enqueue(req)
        for r in self.scheduler.admit(self.waiting, self.active, self.max_active):
            r.phase = Phase.PREFILL
            r.admit_seq = self._admit_seq
            self._admit_seq += 1
            self.active.append(r)
        if self.active:
            self._execute(self.scheduler.plan(self.active), emit)
        self.steps += 1

    @property
    def idle(self) -> bool:
        return not self.waiting and not self.active

    # ---- internals ----------------------------------------------------
    def _enqueue(self, req: dict) -> None:
        prompt = [int(t) for t in req["prompt_ids"]]
        n_out = int(req["output_tokens"])
        if not prompt or n_out < 1:
            raise ValueError(f"invalid request {req.get('request_id')!r}")
        self.waiting.append(RequestState(
            request_id=str(req["request_id"]), arrival_ms=float(req["arrival_ms"]),
            prompt_ids=prompt, output_tokens=n_out, seq=self._arrival_seq))
        self._arrival_seq += 1

    def _execute(self, plan: StepPlan, emit: Emit) -> None:
        for r in plan.decodes:
            token, r.cache = self.runner.forward(r.cache, [r.last_token])
            self.counters["decode_forwards"] += 1
            self._commit(r, token, emit)
        if plan.prefill is not None:
            chunk = plan.prefill
            r = chunk.request
            token, r.cache = self.runner.forward(r.cache, r.prompt_ids[chunk.start:chunk.end])
            r.prefill_pos = chunk.end
            self.counters["prefill_chunks"] += 1
            self.counters["prefill_tokens"] += chunk.end - chunk.start
            if chunk.is_final:
                # The first output token comes straight from the final chunk's logits.
                r.phase = Phase.DECODE
                self._commit(r, token, emit)
        self.active = [r for r in self.active if r.phase is not Phase.FINISHED]

    def _commit(self, r: RequestState, token: int, emit: Emit) -> None:
        r.emitted.append(token)
        emit(r.request_id, token)  # immediately: token is host-ready after .item()
        self.counters["emitted"] += 1
        if r.remaining == 0:       # EOS is an ordinary token; only the budget ends a request
            r.phase = Phase.FINISHED
            r.release_cache()
            self.counters["finished"] += 1
