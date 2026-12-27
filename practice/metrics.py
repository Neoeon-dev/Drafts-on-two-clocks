"""Metrics computed from committed tokens and driver timestamps only."""
from __future__ import annotations

import math
import statistics


def nearest_rank(values: list[float], q: float = 0.95) -> float:
    """Nearest-rank percentile: one-based index ceil(q * n) of the sorted values."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def trial_metrics(trial: dict, steady_ids: list[str] | None = None) -> dict:
    sched = trial["scheduled_arrival_ms"]
    commits = trial["commit_ms"]
    ttft = {rid: c[0] - sched[rid] for rid, c in commits.items() if c}
    gaps = {rid: [b - a for a, b in zip(c, c[1:])] for rid, c in commits.items()}
    all_gaps = [g for gs in gaps.values() for g in gs]
    makespan = max(c[-1] for c in commits.values() if c) - min(sched.values())
    n_tokens = sum(len(c) for c in commits.values())
    out = {
        "ttft_p95_ms": nearest_rank(list(ttft.values())),
        "ttft_ms": ttft,
        "itl_mean_ms": statistics.fmean(all_gaps) if all_gaps else float("nan"),
        "itl_p50_ms": statistics.median(all_gaps) if all_gaps else float("nan"),
        "itl_p95_ms": nearest_rank(all_gaps),
        "itl_max_ms": max(all_gaps) if all_gaps else float("nan"),
        "makespan_ms": makespan,
        "output_tokens_per_s": n_tokens / (makespan / 1000.0) if makespan > 0 else float("nan"),
        "peak_allocated_mib": trial.get("peak_allocated_mib"),
    }
    if steady_ids:
        worst = {rid: max(gaps[rid]) for rid in steady_ids if gaps[rid]}
        out["steady_worst_gap_ms"] = worst
        out["pressure_worst_gap_p95_ms"] = nearest_rank(list(worst.values()))
    return out


def exact_fraction(tokens: dict[str, list[int]], reference: dict[str, list[int]]) -> float:
    return sum(tokens.get(rid) == ref for rid, ref in reference.items()) / len(reference)


def median_summary(per_trial: list[dict]) -> dict:
    """Median across trials of every scalar metric (the official aggregation)."""
    keys = [k for k, v in per_trial[0].items() if isinstance(v, (int, float)) and v is not None]
    summary = {}
    for k in keys:
        vals = [m[k] for m in per_trial if isinstance(m.get(k), (int, float))]
        summary[k] = statistics.median(vals) if vals else None
    return summary
