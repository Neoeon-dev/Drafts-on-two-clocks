"""Online execution-cost estimator (M5).

Predicts the wall time of the engine's own operations so the scheduler can
reason about latency slack. Learns only from operations the engine already
executes: every decode or prefill operation ends at a host sync (argmax
`.item()` / `.tolist()`), and the engine measures that span with the
monotonic clock. No extra GPU synchronisation, no calibration runs.

Model
-----
* A cold-start prior per operation kind:
    decode(b, ctx)   = decode_ms * (1 + decode_batch_slope * (b - 1))
                       + decode_ms_per_1k_context * ctx / 1000
    prefill(t, b, ctx) = interp(prefill_ms table, t)            # t = padded input tokens
                       + prefill_ms_per_extra_request * (b - 1)
                       + prefill_ms_per_1k_context * ctx / 1000
  (interp: piecewise linear through the table; below its smallest point it
  goes linearly to 50% of that cost at 0 tokens; above its largest point it
  extends the last segment.)
* An EMA (alpha) of observed/prior per kind, which rescales the prior for
  shapes not seen yet.
* An EMA of observed cost per bucket, used once a bucket has been observed.
  Buckets: decode (b, ctx // 1024); prefill (b, ceil(t / 64)).

All state lives in one instance; each engine (each trial) gets a new one.
The default numbers are heuristic starting points, not measurements.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostConfig:
    decode_ms: float = 30.0                    # batch-of-one decode
    decode_batch_slope: float = 0.05           # +5% per extra request in the batch
    decode_ms_per_1k_context: float = 1.0      # KV reads + cache packing grow with context
    prefill_ms: tuple[tuple[int, float], ...] = ((64, 30.0), (128, 50.0), (256, 85.0))
    prefill_ms_per_extra_request: float = 5.0  # packing/scatter for a second row
    prefill_ms_per_1k_context: float = 2.0
    alpha: float = 0.25

    def __post_init__(self):
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        pts = list(self.prefill_ms)
        if not pts or pts != sorted(pts) or any(t <= 0 or ms <= 0 for t, ms in pts):
            raise ValueError("prefill_ms must be increasing (tokens, ms) pairs")


@dataclass
class _OpStats:
    count: int = 0
    est_ms: float = 0.0
    obs_ms: float = 0.0
    abs_err_ms: float = 0.0


class CostEstimator:
    def __init__(self, config: CostConfig | None = None):
        self.config = config or CostConfig()
        self.ratio = {"decode": 1.0, "prefill": 1.0}
        self.bucket_ms: dict[tuple, float] = {}
        self.stats = {"decode": _OpStats(), "prefill": _OpStats()}

    # ---- priors ---------------------------------------------------------
    def prior_decode(self, batch: int, context: int) -> float:
        c = self.config
        return (c.decode_ms * (1.0 + c.decode_batch_slope * (batch - 1))
                + c.decode_ms_per_1k_context * context / 1000.0)

    def _interp_prefill(self, tokens: int) -> float:
        pts = self.config.prefill_ms
        t0, ms0 = pts[0]
        if tokens <= t0:
            return ms0 * (0.5 + 0.5 * tokens / t0)
        for (ta, ma), (tb, mb) in zip(pts, pts[1:]):
            if tokens <= tb:
                return ma + (mb - ma) * (tokens - ta) / (tb - ta)
        if len(pts) == 1:
            return ms0 * tokens / t0
        (ta, ma), (tb, mb) = pts[-2], pts[-1]
        return mb + (mb - ma) * (tokens - tb) / (tb - ta)

    def prior_prefill(self, padded_tokens: int, batch: int, context: int) -> float:
        c = self.config
        return (self._interp_prefill(padded_tokens) + c.prefill_ms_per_extra_request * (batch - 1)
                + c.prefill_ms_per_1k_context * context / 1000.0)

    # ---- buckets --------------------------------------------------------
    @staticmethod
    def _decode_key(batch: int, context: int) -> tuple:
        return ("decode", batch, context // 1024)

    @staticmethod
    def _prefill_key(padded_tokens: int, batch: int) -> tuple:
        return ("prefill", batch, math.ceil(padded_tokens / 64))

    # ---- predict / learn ------------------------------------------------
    def estimate_decode(self, batch: int, context: int) -> float:
        if batch <= 0:
            return 0.0
        key = self._decode_key(batch, context)
        if key in self.bucket_ms:
            return self.bucket_ms[key]
        return self.ratio["decode"] * self.prior_decode(batch, context)

    def estimate_prefill(self, padded_tokens: int, batch: int, context: int) -> float:
        if batch <= 0 or padded_tokens <= 0:
            return 0.0
        key = self._prefill_key(padded_tokens, batch)
        if key in self.bucket_ms:
            return self.bucket_ms[key]
        return self.ratio["prefill"] * self.prior_prefill(padded_tokens, batch, context)

    def _learn(self, kind: str, key: tuple, prior: float, estimate: float, observed: float) -> None:
        a = self.config.alpha
        self.bucket_ms[key] = observed if key not in self.bucket_ms else \
            (1 - a) * self.bucket_ms[key] + a * observed
        self.ratio[kind] = (1 - a) * self.ratio[kind] + a * (observed / prior)
        s = self.stats[kind]
        s.count += 1
        s.est_ms += estimate
        s.obs_ms += observed
        s.abs_err_ms += abs(observed - estimate)

    def observe_decode(self, batch: int, context: int, observed_ms: float) -> float:
        """Record one decode; returns the estimate it had before learning."""
        est = self.estimate_decode(batch, context)
        self._learn("decode", self._decode_key(batch, context), self.prior_decode(batch, context),
                    est, observed_ms)
        return est

    def observe_prefill(self, padded_tokens: int, batch: int, context: int, observed_ms: float) -> float:
        est = self.estimate_prefill(padded_tokens, batch, context)
        self._learn("prefill", self._prefill_key(padded_tokens, batch),
                    self.prior_prefill(padded_tokens, batch, context), est, observed_ms)
        return est

    # ---- reporting ------------------------------------------------------
    def summary(self) -> dict:
        out = {}
        for kind, s in self.stats.items():
            out[f"{kind}_ops_observed"] = s.count
            out[f"{kind}_est_ms_mean"] = s.est_ms / s.count if s.count else 0.0
            out[f"{kind}_obs_ms_mean"] = s.obs_ms / s.count if s.count else 0.0
            out[f"{kind}_abs_err_ms_mean"] = s.abs_err_ms / s.count if s.count else 0.0
            out[f"{kind}_ratio"] = self.ratio[kind]
        return out

    def describe(self) -> dict:
        d = asdict(self.config)
        d["prefill_ms"] = [list(p) for p in self.config.prefill_ms]
        return d
