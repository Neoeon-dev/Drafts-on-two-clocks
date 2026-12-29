"""M5.1: balanced dual-clock scheduling (variant `dual_clock_balanced`).

A policy-only revision of M5. Clocks, cost estimator, timing boundaries and the
M1/M2 execution paths are reused unchanged; only the prefill decision differs:

  * candidates are chunk c in {128, 256} x batch b in {1, 2} on the most urgent
    prefilling requests (urgency and tie-break as in M5). A request with fewer
    tokens left takes only what remains; nothing is padded up to the chunk size.
  * fit test as in M5: est(prefill) + est(next decode, including requests whose
    prompt the candidate completes) + safety margin <= decode slack, with the
    ITL target at 140 ms.
  * among fitting candidates: most useful prompt tokens, then fewer padded
    tokens, then the larger batch, then the smaller chunk (deterministic).
    With nothing decoding every candidate fits, so the choice is work-conserving.
  * if nothing fits, the ITL target is treated as soft: run the M2 prefill shape
    (up to two most urgent requests, up to 128 tokens each, at most 256 useful
    tokens) and count it as exceeding the predicted budget. There is no
    deferral and no 64-token forcing, so every step with prefill work left makes
    prefill progress.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .dual_clock import DualClockEngine, DualClockScheduler, PrefillDecision
from .request import Phase


@dataclass(frozen=True)
class BalancedDualClockConfig:
    ttft_target_ms: float = 2000.0       # experimental scheduler targets, not scoring thresholds
    itl_target_ms: float = 140.0
    safety_margin_ms: float = 10.0
    chunk_sizes: tuple[int, ...] = (128, 256)
    max_prefill_requests: int = 2
    fallback_chunk: int = 128            # M2 shape when nothing fits
    fallback_max_tokens: int = 256
    trace: bool = False                  # per-iteration trace; keep off for benchmarks

    def __post_init__(self):
        if not self.chunk_sizes or min(self.chunk_sizes) < 1:
            raise ValueError("chunk_sizes must be positive")
        if self.max_prefill_requests < 1 or self.fallback_chunk < 1:
            raise ValueError("invalid prefill limits")
        if self.fallback_max_tokens < self.fallback_chunk:
            raise ValueError("fallback_max_tokens must allow one fallback chunk")
        if self.ttft_target_ms <= 0 or self.itl_target_ms <= 0 or self.safety_margin_ms < 0:
            raise ValueError("targets must be positive")


class BalancedDualClockScheduler(DualClockScheduler):
    """Slack-aware prefill choice with a soft ITL target and an M2 fallback."""

    def __init__(self, config: BalancedDualClockConfig | None = None):
        super().__init__(config or BalancedDualClockConfig())

    def plan_prefill(self, active, now, arrival_of, last_commit_of, estimator) -> PrefillDecision:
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
                if decoding and predicted_ms(d, cfg) > slack:
                    continue
                useful = sum(ch.end - ch.start for ch in d.chunks)
                key = (-useful, d.padded_tokens, -b, c)
                if best_key is None or key < best_key:
                    best, best_key = d, key
        if best is not None:
            best.reason = "fit" if decoding else "idle"
            return best

        n = max(1, min(cfg.max_prefill_requests, len(order), cfg.fallback_max_tokens // cfg.fallback_chunk))
        fallback = self._candidate(order[:n], cfg.fallback_chunk, decoding, dec_ctx, slack, estimator)
        fallback.reason = "fallback"
        return fallback


def predicted_ms(d: PrefillDecision, cfg) -> float:
    return d.est_prefill_ms + d.est_next_decode_ms + cfg.safety_margin_ms


class BalancedDualClockEngine(DualClockEngine):
    """DualClockEngine with the balanced scheduler and its extra counters."""

    def __init__(self, runner, scheduler: BalancedDualClockScheduler, max_active: int = 8,
                 clock=None, estimator=None):
        if not isinstance(scheduler, BalancedDualClockScheduler):
            raise TypeError("BalancedDualClockEngine needs a BalancedDualClockScheduler")
        super().__init__(runner, scheduler, max_active, clock=clock, estimator=estimator)
        self.counters.update({
            "balanced_fit_decisions": 0, "balanced_idle_decisions": 0,
            "balanced_fallback_decisions": 0, "balanced_fallback_over_budget": 0,
            "balanced_overshoot_sum_ms": 0.0, "balanced_prefill_batch_sum": 0,
            "balanced_useful_prefill_tokens": 0, "balanced_single_prefills": 0,
            "balanced_batched_prefills": 0})

    def _record_decision(self, d: PrefillDecision) -> None:
        cnt = self.counters
        cnt[f"balanced_{d.reason}_decisions"] += 1
        if d.reason == "fallback" and d.decoding:
            over = predicted_ms(d, self.scheduler.config) - d.slack_ms
            if over > 0:
                cnt["balanced_fallback_over_budget"] += 1
                cnt["balanced_overshoot_sum_ms"] += over
        cnt["balanced_prefill_batch_sum"] += d.batch
        cnt["balanced_useful_prefill_tokens"] += sum(ch.end - ch.start for ch in d.chunks)
        cnt["balanced_single_prefills" if d.batch == 1 else "balanced_batched_prefills"] += 1

    def final_counters(self) -> dict:
        c = super().final_counters()
        n, over = c["dual_prefill_iterations"], c["balanced_fallback_over_budget"]
        c["balanced_overshoot_mean_ms"] = c["balanced_overshoot_sum_ms"] / over if over else 0.0
        c["balanced_prefill_batch_mean"] = c["balanced_prefill_batch_sum"] / n if n else 0.0
        c["balanced_useful_tokens_per_prefill"] = c["balanced_useful_prefill_tokens"] / n if n else 0.0
        return c

    def describe(self) -> dict:
        d = super().describe()
        d["dual_clock_policy"] = "balanced"
        return d
