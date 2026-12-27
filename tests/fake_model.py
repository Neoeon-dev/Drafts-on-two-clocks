"""CPU stand-ins for the HF causal LM interface used by TargetRunner."""
from __future__ import annotations

from types import SimpleNamespace

import torch


class HistoryCache:
    """Fake KV cache: just the token history of one request."""

    def __init__(self):
        self.tokens: list[int] = []


class FakeCausalLM:
    """Deterministic LM whose next token depends on the whole history.

    Logits row i is a function of history[: i + 1], so chunking, cache reuse or
    cross-request leakage mistakes change the output. Token 0 plays EOS and is
    chosen often. `calls` logs (first token of history, n input tokens).
    """

    def __init__(self, vocab: int = 64, clock=None, ms_per_token: float = 0.0):
        self.vocab = vocab
        self.calls: list[tuple[int, int]] = []
        self.clock = clock
        self.ms_per_token = ms_per_token

    def next_token(self, history: list[int]) -> int:
        h = 1469598103
        for t in history:
            h = (h * 1099511 + t + 7) % 2**31
        return 0 if h % 5 == 0 else h % self.vocab

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **_):
        cache = past_key_values if past_key_values is not None else HistoryCache()
        new = input_ids[0].tolist()
        logits = torch.zeros(1, len(new), self.vocab)
        for i, t in enumerate(new):
            cache.tokens.append(t)
            logits[0, i, self.next_token(cache.tokens)] = 1.0
        self.calls.append((cache.tokens[0], len(new)))
        if self.clock is not None:
            self.clock.advance_ms(self.ms_per_token * max(1, len(new)) + 1.0)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class TableLM:
    """Returns fixed logits rows indexed by how many tokens were generated (canary)."""

    def __init__(self, prompt_len: int, rows: list[list[float]]):
        self.prompt_len = prompt_len
        self.rows = torch.tensor(rows, dtype=torch.float32)

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **_):
        cache = past_key_values if past_key_values is not None else HistoryCache()
        cache.tokens.extend(input_ids[0].tolist())
        row = self.rows[len(cache.tokens) - self.prompt_len]
        logits = row.repeat(1, input_ids.shape[1], 1)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance_ms(self, ms: float) -> None:
        self.t += ms / 1000.0

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def context(model, max_active: int = 8):
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=max_active)
