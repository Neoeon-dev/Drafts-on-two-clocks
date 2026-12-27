"""Variant registry. Each builder returns a fresh Engine with empty state."""
from __future__ import annotations

from typing import Any, Callable

from .engine import Engine
from .runner import TargetRunner
from .scheduler import FifoChunkedScheduler

PREFILL_CHUNK = 128


def build_baseline(context: Any) -> Engine:
    runner = TargetRunner(context.target, context.device)
    return Engine(runner, FifoChunkedScheduler(PREFILL_CHUNK), max_active=int(context.max_active))


# Phase 1: "optimized" and "ablation" are placeholders that run the reference
# baseline, so the adapter and practice driver work end to end. Replace these
# entries when the optimized mechanism lands.
VARIANTS: dict[str, Callable[[Any], Engine]] = {
    "baseline": build_baseline,
    "optimized": build_baseline,
    "ablation": build_baseline,
}


def build_engine(context: Any, variant: str) -> Engine:
    try:
        builder = VARIANTS[variant]
    except KeyError:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}") from None
    return builder(context)
