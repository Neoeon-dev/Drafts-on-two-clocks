"""Per-request engine state. Each request owns its KV cache exclusively."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Phase(Enum):
    WAITING = "waiting"      # arrived, not yet admitted
    PREFILL = "prefill"      # admitted, prompt not fully processed
    DECODE = "decode"        # first token emitted, generating the rest
    FINISHED = "finished"    # token budget reached


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int
    seq: int                          # arrival sequence number (FIFO key)
    phase: Phase = Phase.WAITING
    admit_seq: int = -1               # admission order (decode order key)
    prefill_pos: int = 0              # number of prompt tokens already in the cache
    kv_len: int = 0                   # valid tokens in this request's KV cache (= next position id)
    emitted: list[int] = field(default_factory=list)
    cache: Any = None                 # model-specific KV cache, owned by this request only

    @property
    def remaining(self) -> int:
        return self.output_tokens - len(self.emitted)

    @property
    def last_token(self) -> int:
        return self.emitted[-1]

    def release_cache(self) -> None:
        self.cache = None
