"""M5: dual-clock adaptive scheduling (latency urgency + execution cost).

Each engine step:
  1. Admission: FIFO, at most `max_active` (unchanged).
  2. Decode: every decoding request, in admission order, through the existing
     M1 batched decode path. Tokens are emitted and their commit times recorded.
  3. Prefill decision, made *after* the decode commits with fresh timestamps:
     - decode slack = min over decoding requests of (ITL target - time since
       its last commit); infinite when nothing is decoding.
     - candidates: chunk c in {64, 128, 256} x batch b in {1, 2}, applied to
       the b most urgent prefilling requests (urgency = waiting time since
       arrival / TTFT target; ties by admission order), using each request's
       actual remaining prompt length.
     - a candidate fits if est(prefill) + est(next decode, including requests
       whose prompt this candidate completes) + safety margin <= slack.
     - among fitting candidates pick the most useful prompt tokens (then
       fewer padded tokens, smaller batch, smaller chunk). With nothing
       decoding every candidate fits, so this is work-conserving (256 x 2).
       When several caps give identical chunks (short remaining prompts),
       the decision is labelled with the smallest such cap, so "selected 256"
       means a 256 cap was actually needed.
     - if none fits: defer prefill (decode-only step) at most
       `max_consecutive_deferrals` times in a row; after that, or when the most
       urgent prefill is past its TTFT target, force one `force_chunk`-token
       chunk (64) for the most urgent request. Forced steps are counted.
  4. Prefill: the chosen chunks through the existing M2 single or batched
     prefill path.

Clocks (engine-side, monotonic, injectable):
  * arrival: the request's `arrival_ms` (contract field, ms from replay start)
    mapped onto the engine clock with t0 = min over received requests of
    (receipt time - arrival_ms). A request is never received before its
    release, so t0 is an upper bound on replay start and every mapped arrival
    is <= its receipt time. Waiting in the driver or in the admission queue
    therefore counts toward TTFT urgency; admission never resets it.
  * first/last commit: taken right after `emit` returns for that token.

Exactness: only the order and size of prefill chunks change. Every chunk starts
at the request's cache length, so the cache always holds exactly the prompt
prefix and no token is skipped or repeated; outputs are greedy argmax as before.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .cost_model import CostEstimator
from .engine import BatchedPrefillEngine, Emit
from .request import Phase, RequestState
from .scheduler import FifoChunkedScheduler, PrefillChunk, StepPlan


def monotonic_ms() -> float:
    return time.perf_counter() * 1000.0


@dataclass(frozen=True)
class DualClockConfig:
    ttft_target_ms: float = 2000.0       # experimental scheduler targets, not scoring thresholds
    itl_target_ms: float = 100.0
    safety_margin_ms: float = 10.0
    chunk_sizes: tuple[int, ...] = (64, 128, 256)
    max_prefill_requests: int = 2
    max_consecutive_deferrals: int = 1
    force_chunk: int = 64
    force_on_ttft_overdue: bool = True
    trace: bool = False                  # per-iteration trace; keep off for benchmarks

    def __post_init__(self):
        if not self.chunk_sizes or min(self.chunk_sizes) < 1:
            raise ValueError("chunk_sizes must be positive")
        if self.force_chunk not in self.chunk_sizes:
            raise ValueError("force_chunk must be one of chunk_sizes")
        if self.max_prefill_requests < 1 or self.max_consecutive_deferrals < 0:
            raise ValueError("invalid prefill limits")
        if self.ttft_target_ms <= 0 or self.itl_target_ms <= 0 or self.safety_margin_ms < 0:
            raise ValueError("targets must be positive")


@dataclass
class PrefillDecision:
    chunks: list[PrefillChunk] = field(default_factory=list)
    reason: str = "none"                 # none | fit | idle | deferred | forced
    chunk: int | None = None             # selected chunk size
    batch: int = 0
    slack_ms: float = math.inf
    decoding: int = 0
    est_prefill_ms: float = 0.0
    est_next_decode_ms: float = 0.0
    padded_tokens: int = 0
    context_tokens: int = 0              # padded past length the prefill attends over


class DualClockScheduler(FifoChunkedScheduler):
    """FIFO admission; decode plan in admission order; slack-aware prefill choice."""

    def __init__(self, config: DualClockConfig | None = None):
        self.config = config or DualClockConfig()
        super().__init__(chunk_size=max(self.config.chunk_sizes))
        self.max_prefill_requests = self.config.max_prefill_requests
        self.consecutive_deferrals = 0

    def plan(self, active):
        """Decodes only; the prefill part is decided after the decodes commit."""
        ordered = sorted(active, key=lambda r: r.admit_seq)
        return StepPlan(decodes=[r for r in ordered if r.phase is Phase.DECODE])

    def plan_prefill(self, active: list[RequestState], now: float,
                     arrival_of: Callable[[RequestState], float],
                     last_commit_of: Callable[[RequestState], float | None],
                     estimator: CostEstimator) -> PrefillDecision:
        cfg = self.config
        prefilling = [r for r in active if r.phase is Phase.PREFILL]
        decoding = [r for r in active if r.phase is Phase.DECODE]
        if not prefilling:
            return PrefillDecision(decoding=len(decoding))
        order = sorted(prefilling, key=lambda r: (-(now - arrival_of(r)) / cfg.ttft_target_ms, r.admit_seq))
        slack = math.inf
        for r in decoding:
            last = last_commit_of(r)
            slack = min(slack, cfg.itl_target_ms - (now - (now if last is None else last)))
        dec_ctx = sum(r.kv_len for r in decoding)

        best, best_key = None, None
        for c in sorted(cfg.chunk_sizes):
            for b in range(1, min(cfg.max_prefill_requests, len(order)) + 1):
                d = self._candidate(order[:b], c, decoding, dec_ctx, slack, estimator)
                fits = not decoding or d.est_prefill_ms + d.est_next_decode_ms + cfg.safety_margin_ms <= slack
                if not fits:
                    continue
                useful = sum(ch.end - ch.start for ch in d.chunks)
                key = (-useful, d.padded_tokens, b, c)
                if best_key is None or key < best_key:
                    best, best_key = d, key
        if best is not None:
            best.reason = "fit" if decoding else "idle"
            self.consecutive_deferrals = 0
            return best

        overdue = cfg.force_on_ttft_overdue and (now - arrival_of(order[0])) >= cfg.ttft_target_ms
        if self.consecutive_deferrals < cfg.max_consecutive_deferrals and not overdue:
            self.consecutive_deferrals += 1
            return PrefillDecision(reason="deferred", slack_ms=slack, decoding=len(decoding))
        forced = self._candidate(order[:1], cfg.force_chunk, decoding, dec_ctx, slack, estimator)
        forced.reason = "forced"
        self.consecutive_deferrals = 0
        return forced

    def _candidate(self, reqs, chunk, decoding, dec_ctx, slack, estimator) -> PrefillDecision:
        chunks = [PrefillChunk(r, r.prefill_pos, min(r.prefill_pos + chunk, len(r.prompt_ids)))
                  for r in reqs]
        lens = [ch.end - ch.start for ch in chunks]
        b = len(chunks)
        padded = b * max(lens)
        context = b * max(r.kv_len for r in reqs)
        joiners = [ch for ch in chunks if ch.is_final and ch.request.output_tokens > 1]
        next_b = len(decoding) + len(joiners)
        next_ctx = dec_ctx + sum(ch.end for ch in joiners)
        return PrefillDecision(
            chunks=chunks, chunk=chunk, batch=b, slack_ms=slack, decoding=len(decoding),
            est_prefill_ms=estimator.estimate_prefill(padded, b, context),
            est_next_decode_ms=estimator.estimate_decode(next_b, next_ctx),
            padded_tokens=padded, context_tokens=context)


class DualClockEngine(BatchedPrefillEngine):
    """M2 batched decode/prefill execution with M5 clocks, scheduling and estimator."""

    def __init__(self, runner, scheduler: DualClockScheduler, max_active: int = 8,
                 clock: Callable[[], float] | None = None, estimator: CostEstimator | None = None):
        super().__init__(runner, scheduler, max_active)
        if not isinstance(scheduler, DualClockScheduler):
            raise TypeError("DualClockEngine needs a DualClockScheduler")
        self.clock = clock or monotonic_ms
        self.estimator = estimator if estimator is not None else CostEstimator()
        self._t0: float | None = None              # engine-clock estimate of replay start
        self._commit_clock: dict[int, list[float]] = {}   # seq -> [first, last]
        self.counters.update({
            "dual_prefill_iterations": 0, "dual_decode_only_iterations": 0,
            "dual_prefill_deferrals": 0, "dual_forced_prefills": 0,
            "dual_forced_est_itl_violations": 0, "dual_256_selected_while_decoding": 0,
            "dual_prefill_iters_with_decode": 0, "dual_slack_sum_ms": 0.0, "dual_slack_samples": 0,
            "dual_ttft_target_violations": 0, "dual_itl_target_violations": 0,
            "dual_first_tokens": 0, "dual_inter_token_gaps": 0})
        self.selected_chunk_hist: dict[str, int] = {}
        self.processed_chunk_hist: dict[str, int] = {}
        self.selected_batch_hist: dict[str, int] = {}
        self.trace: list[dict] = []

    # ---- clocks ----------------------------------------------------------
    def step(self, arrivals: list[dict], emit: Emit) -> None:
        if arrivals:
            now = self.clock()
            for req in arrivals:
                cand = now - float(req["arrival_ms"])
                self._t0 = cand if self._t0 is None else min(self._t0, cand)
        super().step(arrivals, emit)

    def arrival_of(self, r: RequestState) -> float:
        return r.arrival_ms + (self._t0 if self._t0 is not None else 0.0)

    def last_commit_of(self, r: RequestState) -> float | None:
        c = self._commit_clock.get(r.seq)
        return None if c is None else c[1]

    def first_commit_of(self, r: RequestState) -> float | None:
        c = self._commit_clock.get(r.seq)
        return None if c is None else c[0]

    def _commit(self, r: RequestState, token: int, emit: Emit) -> None:
        super()._commit(r, token, emit)          # emits; timestamp only after the callback
        t = self.clock()
        cfg = self.scheduler.config
        c = self._commit_clock.get(r.seq)
        if c is None:
            self._commit_clock[r.seq] = [t, t]
            self.counters["dual_first_tokens"] += 1
            if t - self.arrival_of(r) > cfg.ttft_target_ms:
                self.counters["dual_ttft_target_violations"] += 1
        else:
            self.counters["dual_inter_token_gaps"] += 1
            if t - c[1] > cfg.itl_target_ms:
                self.counters["dual_itl_target_violations"] += 1
            c[1] = t

    # ---- step body -------------------------------------------------------
    def _execute(self, plan: StepPlan, emit: Emit) -> None:
        cnt = self.counters
        if plan.decodes:
            b, ctx = len(plan.decodes), sum(r.kv_len for r in plan.decodes)
            t = self.clock()
            self._decode(plan.decodes, emit)
            self.estimator.observe_decode(b, ctx, self.clock() - t)
            self.active = [r for r in self.active if r.phase is not Phase.FINISHED]
        now = self.clock()
        d = self.scheduler.plan_prefill(self.active, now, self.arrival_of, self.last_commit_of,
                                        self.estimator)
        if d.decoding and d.reason != "none":
            cnt["dual_slack_sum_ms"] += d.slack_ms
            cnt["dual_slack_samples"] += 1
        if d.reason == "deferred":
            cnt["dual_prefill_deferrals"] += 1
        if d.chunks:
            cnt["dual_prefill_iterations"] += 1
            if d.decoding:
                cnt["dual_prefill_iters_with_decode"] += 1
                if d.chunk == 256:
                    cnt["dual_256_selected_while_decoding"] += 1
            if d.reason == "forced":
                cnt["dual_forced_prefills"] += 1
                if d.decoding and d.est_prefill_ms + d.est_next_decode_ms + \
                        self.scheduler.config.safety_margin_ms > d.slack_ms:
                    cnt["dual_forced_est_itl_violations"] += 1
            _bump(self.selected_chunk_hist, d.chunk)
            _bump(self.selected_batch_hist, d.batch)
            for ch in d.chunks:
                _bump(self.processed_chunk_hist, ch.end - ch.start)
            self._record_decision(d)
            t = self.clock()
            if len(d.chunks) == 1:
                self._prefill_single(d.chunks[0], emit)
            else:
                self._prefill_batched(d.chunks, emit)
            observed = self.clock() - t
            self.estimator.observe_prefill(d.padded_tokens, d.batch, d.context_tokens, observed)
        elif plan.decodes:
            cnt["dual_decode_only_iterations"] += 1
        if self.scheduler.config.trace:
            self.trace.append({"step": self.steps, "now_ms": now, "decodes": len(plan.decodes),
                               "reason": d.reason, "chunk": d.chunk, "batch": d.batch,
                               "slack_ms": d.slack_ms, "est_prefill_ms": d.est_prefill_ms,
                               "est_next_decode_ms": d.est_next_decode_ms,
                               "requests": [ch.request.seq for ch in d.chunks]})
        self.active = [r for r in self.active if r.phase is not Phase.FINISHED]

    def _record_decision(self, d: PrefillDecision) -> None:
        """Hook for subclasses' extra counters, called once per executed prefill decision."""

    # ---- reporting -------------------------------------------------------
    def final_counters(self) -> dict:
        c = super().final_counters()
        n = c["dual_slack_samples"]
        c["dual_slack_mean_ms"] = c["dual_slack_sum_ms"] / n if n else 0.0
        c["dual_selected_chunk_hist"] = _sorted(self.selected_chunk_hist)
        c["dual_processed_chunk_hist"] = _sorted(self.processed_chunk_hist)
        c["dual_selected_batch_hist"] = _sorted(self.selected_batch_hist)
        c.update({f"dual_cost_{k}": v for k, v in self.estimator.summary().items()})
        return c

    def describe(self) -> dict:
        d = super().describe()
        cfg = asdict(self.scheduler.config)
        cfg["chunk_sizes"] = list(cfg["chunk_sizes"])
        d.update({"prefill_chunk": None, "max_prefill_tokens": None,
                  "max_prefill_requests": self.scheduler.config.max_prefill_requests,
                  "dual_clock": cfg, "cost_model": self.estimator.describe()})
        return d


def _bump(hist: dict[str, int], key) -> None:
    hist[str(key)] = hist.get(str(key), 0) + 1


def _sorted(hist: dict[str, int]) -> dict[str, int]:
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
