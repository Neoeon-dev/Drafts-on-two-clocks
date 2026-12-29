"""M4: adaptive chunked prefill.

A `ChunkPolicy` looks at the live request states once per scheduling iteration
and returns the prefill shape for that iteration (chunk size, max prefilling
requests, useful-token budget). `AdaptiveChunkScheduler` applies that shape to
the unchanged M2 FIFO batched-prefill planning logic, and `AdaptiveChunkEngine`
is the unchanged M2 `BatchedPrefillEngine` plus counters. Model execution
(batched decode, batched or single prefill, cache packing) is entirely reused.

Policies see only request states (phase, prompt length, prefill position,
emitted count). They never see request IDs, workload names, cohort labels or
future arrivals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .engine import BatchedPrefillEngine, Emit
from .request import Phase, RequestState
from .scheduler import FifoBatchedPrefillScheduler, StepPlan


@dataclass(frozen=True)
class PrefillShape:
    chunk: int            # max prompt tokens per selected request this iteration
    max_requests: int     # max prefilling requests in the prefill forward
    max_tokens: int       # max useful prefill tokens this iteration

    def __post_init__(self):
        if min(self.chunk, self.max_requests, self.max_tokens) < 1:
            raise ValueError(f"invalid prefill shape {self}")


class ChunkPolicy:
    """Interface for prefill-shape policies. Subclass to add new policies."""

    name = "abstract"

    def select(self, active: list[RequestState]) -> PrefillShape:
        raise NotImplementedError

    def initial_shape(self) -> PrefillShape:
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError


class DecodeAwareChunkPolicy(ChunkPolicy):
    """Default M4 policy.

    * No request is decoding -> `idle_chunk` (256): nobody's stream can stall,
      so take larger prefill steps for time to first token and throughput.
    * At least one request is decoding -> `busy_chunk` (128): keep each step
      short so active streams are not paused for long.
    * At most `max_requests` (2) prefilling requests per forward, with a budget
      of `budget_factor` (2) x the selected chunk.

    64 is an allowed chunk size for configured policies; the defaults never pick it.
    """

    name = "decode_aware"
    ALLOWED_CHUNKS = (64, 128, 256)

    def __init__(self, idle_chunk: int = 256, busy_chunk: int = 128, max_requests: int = 2,
                 budget_factor: int = 2, allowed_chunks: tuple[int, ...] = ALLOWED_CHUNKS):
        for c in (idle_chunk, busy_chunk):
            if c not in allowed_chunks:
                raise ValueError(f"chunk {c} not in allowed sizes {allowed_chunks}")
        if max_requests < 1 or budget_factor < 1:
            raise ValueError("max_requests and budget_factor must be positive")
        self.idle_chunk = idle_chunk
        self.busy_chunk = busy_chunk
        self.max_requests = max_requests
        self.budget_factor = budget_factor
        self.allowed_chunks = tuple(allowed_chunks)

    def _shape(self, chunk: int) -> PrefillShape:
        return PrefillShape(chunk, self.max_requests, self.budget_factor * chunk)

    def select(self, active: list[RequestState]) -> PrefillShape:
        decoding = any(r.phase is Phase.DECODE for r in active)
        return self._shape(self.busy_chunk if decoding else self.idle_chunk)

    def initial_shape(self) -> PrefillShape:
        return self._shape(self.idle_chunk)

    def describe(self) -> dict:
        return {"policy": self.name, "idle_chunk": self.idle_chunk, "busy_chunk": self.busy_chunk,
                "max_requests": self.max_requests, "budget_factor": self.budget_factor,
                "allowed_chunks": list(self.allowed_chunks)}


@dataclass(frozen=True)
class ChunkDecision:
    shape: PrefillShape
    decoding: int          # decoding requests at scheduling time
    prefilling: int        # prefilling requests at scheduling time


class AdaptiveChunkScheduler(FifoBatchedPrefillScheduler):
    """FIFO admission and M2 planning, with the prefill shape chosen per iteration.

    Each plan() asks the policy for a shape from the current active states,
    sets this scheduler's limits to it and runs the inherited M2 plan() logic:
    decodes in admission order, then up to `max_requests` prefilling requests
    in admission order, each from its own `prefill_pos` for up to `chunk`
    tokens within the budget. A chunk always starts where the request's cache
    ends, so switching sizes between iterations never skips or repeats tokens.
    """

    def __init__(self, policy: ChunkPolicy):
        first = policy.initial_shape()
        super().__init__(first.chunk, first.max_requests, first.max_tokens)
        self.policy = policy
        self.last_decision: ChunkDecision | None = None

    def plan(self, active):
        shape = self.policy.select(active)
        self.chunk_size = shape.chunk
        self.max_prefill_requests = shape.max_requests
        self.max_prefill_tokens = shape.max_tokens
        self.last_decision = ChunkDecision(
            shape,
            decoding=sum(r.phase is Phase.DECODE for r in active),
            prefilling=sum(r.phase is Phase.PREFILL for r in active))
        return super().plan(active)


class AdaptiveChunkEngine(BatchedPrefillEngine):
    """M2 BatchedPrefillEngine plus adaptive-chunk counters (host-side, no syncs)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.scheduler, AdaptiveChunkScheduler):
            raise TypeError("AdaptiveChunkEngine needs an AdaptiveChunkScheduler")
        self.counters.update({"adaptive_prefill_iterations": 0,
                              "adaptive_prefill_iters_with_decode": 0,
                              "adaptive_prefill_iters_without_decode": 0,
                              "adaptive_chunk_transitions": 0,
                              "adaptive_selected_chunk_sum": 0})
        self.selected_chunk_hist: dict[str, int] = {}
        self.processed_chunk_hist: dict[str, int] = {}
        self._last_selected: int | None = None

    def _execute(self, plan: StepPlan, emit: Emit) -> None:
        if plan.prefills:            # only iterations that actually do prefill work
            d = self.scheduler.last_decision
            c = self.counters
            chunk = d.shape.chunk
            c["adaptive_prefill_iterations"] += 1
            c["adaptive_selected_chunk_sum"] += chunk
            key = "adaptive_prefill_iters_with_decode" if d.decoding else "adaptive_prefill_iters_without_decode"
            c[key] += 1
            if self._last_selected is not None and chunk != self._last_selected:
                c["adaptive_chunk_transitions"] += 1
            self._last_selected = chunk
            self.selected_chunk_hist[str(chunk)] = self.selected_chunk_hist.get(str(chunk), 0) + 1
            for ch in plan.prefills:
                n = str(ch.end - ch.start)
                self.processed_chunk_hist[n] = self.processed_chunk_hist.get(n, 0) + 1
        super()._execute(plan, emit)

    def final_counters(self) -> dict:
        c = super().final_counters()
        iters = c["adaptive_prefill_iterations"]
        c["adaptive_selected_chunk_avg"] = c["adaptive_selected_chunk_sum"] / iters if iters else 0.0
        c["adaptive_selected_chunk_hist"] = dict(sorted(self.selected_chunk_hist.items(),
                                                        key=lambda kv: int(kv[0])))
        c["adaptive_processed_chunk_hist"] = dict(sorted(self.processed_chunk_hist.items(),
                                                         key=lambda kv: int(kv[0])))
        return c

    def describe(self) -> dict:
        d = super().describe()
        policy = self.scheduler.policy
        d.update({"prefill_chunk": None, "max_prefill_tokens": None,
                  "max_prefill_requests": policy.initial_shape().max_requests,
                  "adaptive_policy": policy.describe(),
                  "adaptive_initial_shape": asdict(policy.initial_shape())})
        return d
