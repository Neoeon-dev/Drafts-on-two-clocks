"""Reference outputs: each request run alone, same 128-token chunks, greedy argmax."""
from __future__ import annotations

from typing import Any, Callable


def run_alone(make_engine: Callable[[], Any], request: dict) -> list[int]:
    engine = make_engine()
    out: list[int] = []
    req = {k: request[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")}
    engine.step([req], lambda rid, tok: out.append(tok))
    while len(out) < request["output_tokens"]:
        engine.step([], lambda rid, tok: out.append(tok))
    return out


def oracle_tokens(make_engine: Callable[[], Any], fixture: list[dict]) -> dict[str, list[int]]:
    return {r["request_id"]: run_alone(make_engine, r) for r in fixture}
