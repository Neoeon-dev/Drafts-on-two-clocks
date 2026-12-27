"""Single timed replay of one trace against one engine.

Follows the participant brief's driver rules:
* Before each step, pass all due arrivals in scheduled-time order (ties: fixture order).
* Timestamp every commit inside the emit callback with a host monotonic clock.
* If no released work remains, wait until the next scheduled release.
* Pressure: non-steady requests are held until the first steady stream commits its
  fourth token; their offsets then become absolute times relative to that commit.
* Stop after the step that completes every request's token budget.
"""
from __future__ import annotations

import heapq
import time
from typing import Any, Callable

MAX_COMMITS_PER_STEP = 8
TRIGGER_TOKEN_INDEX = 4  # first instant any steady stream commits its fourth token
DEADLINE_MS = 90_000.0


class ReplayError(RuntimeError):
    """Callback violation, deadlock or deadline overrun."""


def replay(engine: Any, fixture: list[dict], *, pressure: bool,
           deadline_ms: float = DEADLINE_MS,
           clock: Callable[[], float] = time.perf_counter,
           sleep: Callable[[float], None] = time.sleep) -> dict:
    ids = [str(r["request_id"]) for r in fixture]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request_id in fixture")
    budget = {rid: int(r["output_tokens"]) for rid, r in zip(ids, fixture)}
    tokens: dict[str, list[int]] = {rid: [] for rid in ids}
    commits: dict[str, list[float]] = {rid: [] for rid in ids}
    scheduled: dict[str, float] = {}
    pending: list[tuple[float, int]] = []       # (scheduled ms, fixture index)
    held: list[int] = []                        # pressure requests awaiting the trigger
    steady = {rid for rid, r in zip(ids, fixture) if pressure and r.get("steady")}
    if pressure and not steady:
        raise ValueError("pressure fixture has no steady streams")

    for idx, (rid, r) in enumerate(zip(ids, fixture)):
        if pressure and rid not in steady:
            held.append(idx)
        else:
            scheduled[rid] = float(r["arrival_ms"])
            heapq.heappush(pending, (scheduled[rid], idx))

    released: set[str] = set()
    step_commits: dict[str, int] = {}
    state = {"done": 0, "trigger_ms": None, "outstanding": 0}
    total = sum(budget.values())
    t0 = clock()

    def now_ms() -> float:
        return (clock() - t0) * 1000.0

    def emit(request_id: str, token_id: int) -> None:
        t = now_ms()
        if not isinstance(request_id, str) or request_id not in released:
            raise ReplayError(f"emit for unknown or unreleased request {request_id!r}")
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise ReplayError(f"token id must be a Python int, got {type(token_id).__name__}")
        if len(tokens[request_id]) >= budget[request_id]:
            raise ReplayError(f"{request_id}: more than {budget[request_id]} tokens emitted")
        step_commits[request_id] = step_commits.get(request_id, 0) + 1
        if step_commits[request_id] > MAX_COMMITS_PER_STEP:
            raise ReplayError(f"{request_id}: more than {MAX_COMMITS_PER_STEP} commits in one step")
        tokens[request_id].append(token_id)
        commits[request_id].append(t)
        state["done"] += 1
        state["outstanding"] -= 1
        if (state["trigger_ms"] is None and request_id in steady
                and len(tokens[request_id]) == TRIGGER_TOKEN_INDEX):
            state["trigger_ms"] = t
            for idx in held:
                rid = ids[idx]
                scheduled[rid] = t + float(fixture[idx]["arrival_ms"])
                heapq.heappush(pending, (scheduled[rid], idx))
            held.clear()

    steps = 0
    while state["done"] < total:
        now = now_ms()
        if now > deadline_ms:
            raise ReplayError(f"replay exceeded {deadline_ms:.0f} ms deadline")
        due: list[int] = []
        while pending and pending[0][0] <= now:
            due.append(heapq.heappop(pending)[1])
        if not due and state["outstanding"] == 0:
            if not pending:
                raise ReplayError("no released work and no future arrivals (trigger never fired?)")
            sleep(max(0.0, (pending[0][0] - now) / 1000.0))
            continue
        arrivals = []
        for idx in due:
            rid = ids[idx]
            r = fixture[idx]
            released.add(rid)
            state["outstanding"] += budget[rid]
            arrivals.append({"request_id": rid, "arrival_ms": scheduled[rid],
                             "prompt_ids": [int(t) for t in r["prompt_ids"]],
                             "output_tokens": budget[rid]})
        step_commits.clear()
        engine.step(arrivals, emit)
        steps += 1
    if now_ms() > deadline_ms:
        raise ReplayError(f"replay exceeded {deadline_ms:.0f} ms deadline")

    return {"token_ids": tokens, "scheduled_arrival_ms": scheduled, "commit_ms": commits,
            "trigger_ms": state["trigger_ms"], "steps": steps,
            "steady_ids": sorted(steady)}
