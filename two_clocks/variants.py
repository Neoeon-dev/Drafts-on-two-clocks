"""Variant registry. Each builder returns a fresh Engine with empty state."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

from .balanced import BalancedDualClockConfig, BalancedDualClockEngine, BalancedDualClockScheduler
from .cost_model import CostConfig, CostEstimator
from .draft import get_draft
from .dual_clock import DualClockConfig, DualClockEngine, DualClockScheduler
from .adaptive import AdaptiveChunkEngine, AdaptiveChunkScheduler, DecodeAwareChunkPolicy
from .engine import BatchedDecodeEngine, BatchedPrefillEngine, Engine
from .runner import TargetRunner
from .scheduler import FifoBatchedPrefillScheduler, FifoChunkedScheduler
from .spec_runner import SpecRunner
from .speculative import SpecConfig, SpeculativeEngine

PREFILL_CHUNK = 128


def build_baseline(context: Any) -> Engine:
    runner = TargetRunner(context.target, context.device)
    return Engine(runner, FifoChunkedScheduler(PREFILL_CHUNK), max_active=int(context.max_active))


def build_batched_decode(context: Any) -> Engine:
    """M1: baseline scheduling, but all decoding requests share one forward per step."""
    runner = TargetRunner(context.target, context.device)
    return BatchedDecodeEngine(runner, FifoChunkedScheduler(PREFILL_CHUNK),
                               max_active=int(context.max_active))


def batched_prefill_builder(chunk: int, max_requests: int = 2,
                            max_tokens: int | None = None) -> Callable[[Any], Engine]:
    """M2 engine (M1 batched decode + batched prefill) with a given prefill shape.

    Same scheduler, engine and runner code for every chunk size; only the
    scheduler's limits change.
    """
    budget = max_requests * chunk if max_tokens is None else max_tokens

    def build(context: Any) -> Engine:
        runner = TargetRunner(context.target, context.device)
        scheduler = FifoBatchedPrefillScheduler(chunk, max_prefill_requests=max_requests,
                                                max_prefill_tokens=budget)
        return BatchedPrefillEngine(runner, scheduler, max_active=int(context.max_active))
    build.__doc__ = f"Batched prefill: {max_requests} x {chunk}-token chunks, {budget} tokens/step."
    return build


# M2: up to two 128-token chunks per prefill forward (the reference chunk size).
build_batched_prefill = batched_prefill_builder(PREFILL_CHUNK, 2, 2 * PREFILL_CHUNK)
# M3 fixed chunk-size experiments. Their chunk boundaries differ from the
# reference's 128-token grid, so exactness against the oracle is measured, not assumed.
build_chunk64 = batched_prefill_builder(64, 2, 128)
build_chunk256 = batched_prefill_builder(256, 2, 512)


def adaptive_chunk_builder(policy_factory: Callable[[], DecodeAwareChunkPolicy]) -> Callable[[Any], Engine]:
    """M4 engine: M2 batched prefill/decode with a per-iteration chunk policy."""
    def build(context: Any) -> Engine:
        runner = TargetRunner(context.target, context.device)
        return AdaptiveChunkEngine(runner, AdaptiveChunkScheduler(policy_factory()),
                                   max_active=int(context.max_active))
    return build


# M4 default: 256 with no decoding request, 128 otherwise; 2 requests, budget 2 x chunk.
build_adaptive_chunk = adaptive_chunk_builder(
    lambda: DecodeAwareChunkPolicy(idle_chunk=256, busy_chunk=128, max_requests=2, budget_factor=2))


# "optimized" and "ablation" still run the reference baseline. Point
# "optimized" at batched_decode only after T4 runs show it is exact against the
# independent reference (see RUNNING.md, numerical notes).
VARIANTS: dict[str, Callable[[Any], Engine]] = {
    "baseline": build_baseline,
    "batched_decode": build_batched_decode,
    "batched_prefill": build_batched_prefill,
    "chunk64": build_chunk64,
    "chunk256": build_chunk256,
    "adaptive_chunk": build_adaptive_chunk,
    "optimized": build_baseline,
    "ablation": build_baseline,
}


def dual_clock_builder(config: DualClockConfig | None = None,
                       cost: CostConfig | None = None) -> Callable[[Any], Engine]:
    """M5 engine. A new scheduler and estimator per engine, so nothing learned in one
    trial carries into the next."""
    def build(context: Any) -> Engine:
        runner = TargetRunner(context.target, context.device)
        return DualClockEngine(runner, DualClockScheduler(config or DualClockConfig()),
                               max_active=int(context.max_active),
                               estimator=CostEstimator(cost or CostConfig()))
    return build


build_dual_clock = dual_clock_builder()
VARIANTS["dual_clock"] = build_dual_clock


def balanced_dual_clock_builder(config: BalancedDualClockConfig | None = None,
                                cost: CostConfig | None = None) -> Callable[[Any], Engine]:
    """M5.1 engine: M5 clocks and estimator (unchanged defaults), balanced prefill policy.
    A new scheduler and estimator per engine."""
    def build(context: Any) -> Engine:
        runner = TargetRunner(context.target, context.device)
        return BalancedDualClockEngine(runner, BalancedDualClockScheduler(config or BalancedDualClockConfig()),
                                       max_active=int(context.max_active),
                                       estimator=CostEstimator(cost or CostConfig()))
    return build


build_dual_clock_balanced = balanced_dual_clock_builder()
VARIANTS["dual_clock_balanced"] = build_dual_clock_balanced


def speculative_builder(config: SpecConfig | None = None) -> Callable[[Any], Engine]:
    """M6 engine: M2 scheduling (2 x 128-token prefill chunks, <= 256 tokens) with exact greedy
    speculative decoding. The pinned draft is loaded once per process (see draft.py); a
    describe-only context never loads it."""
    def build(context: Any) -> Engine:
        runner = SpecRunner(context.target, context.device)
        draft = None if getattr(context, "describe_only", False) else get_draft(context)
        scheduler = FifoBatchedPrefillScheduler(PREFILL_CHUNK, max_prefill_requests=2,
                                                max_prefill_tokens=2 * PREFILL_CHUNK)
        return SpeculativeEngine(runner, scheduler, max_active=int(context.max_active),
                                 draft=draft, config=config or SpecConfig())
    build.uses_draft = True
    return build


build_speculative_decode = speculative_builder()
VARIANTS["speculative_decode"] = build_speculative_decode


def uses_draft(name: str) -> bool:
    """Whether building this variant loads the draft model."""
    return bool(getattr(VARIANTS[name], "uses_draft", False))


def describe_variant(name: str, max_active: int = 8) -> dict:
    """A variant's configuration without a model or GPU: builds it on a null CPU context
    (and never loads a draft model)."""
    validate_variants([name])
    null = SimpleNamespace(target=None, device="cpu", eos_id=0, max_active=max_active, describe_only=True)
    return VARIANTS[name](null).describe()


def build_engine(context: Any, variant: str) -> Engine:
    try:
        builder = VARIANTS[variant]
    except KeyError:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}") from None
    return builder(context)


def validate_variants(names: list[str]) -> None:
    """Raise ValueError listing every unknown name (cheap: builds nothing)."""
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}; expected one of {sorted(VARIANTS)}")
