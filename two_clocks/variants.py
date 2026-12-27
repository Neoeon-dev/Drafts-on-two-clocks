"""Variant registry. Each builder returns a fresh Engine with empty state."""
from __future__ import annotations

from typing import Any, Callable

from .engine import BatchedDecodeEngine, BatchedPrefillEngine, Engine
from .runner import TargetRunner
from .scheduler import FifoBatchedPrefillScheduler, FifoChunkedScheduler

PREFILL_CHUNK = 128


def build_baseline(context: Any) -> Engine:
    runner = TargetRunner(context.target, context.device)
    return Engine(runner, FifoChunkedScheduler(PREFILL_CHUNK), max_active=int(context.max_active))


def build_batched_decode(context: Any) -> Engine:
    """M1: baseline scheduling, but all decoding requests share one forward per step."""
    runner = TargetRunner(context.target, context.device)
    return BatchedDecodeEngine(runner, FifoChunkedScheduler(PREFILL_CHUNK),
                               max_active=int(context.max_active))


def build_batched_prefill(context: Any) -> Engine:
    """M2: M1 batched decode plus up to two 128-token prefill chunks per forward."""
    runner = TargetRunner(context.target, context.device)
    scheduler = FifoBatchedPrefillScheduler(PREFILL_CHUNK, max_prefill_requests=2,
                                            max_prefill_tokens=2 * PREFILL_CHUNK)
    return BatchedPrefillEngine(runner, scheduler, max_active=int(context.max_active))


# "optimized" and "ablation" still run the reference baseline. Point
# "optimized" at batched_decode only after T4 runs show it is exact against the
# independent reference (see RUNNING.md, numerical notes).
VARIANTS: dict[str, Callable[[Any], Engine]] = {
    "baseline": build_baseline,
    "batched_decode": build_batched_decode,
    "batched_prefill": build_batched_prefill,
    "optimized": build_baseline,
    "ablation": build_baseline,
}


def build_engine(context: Any, variant: str) -> Engine:
    try:
        builder = VARIANTS[variant]
    except KeyError:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}") from None
    return builder(context)
