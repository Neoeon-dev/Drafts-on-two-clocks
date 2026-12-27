"""CPU stand-ins for the HF causal LM interface used by TargetRunner."""
from __future__ import annotations

from types import SimpleNamespace

import torch


class FakeLayer:
    def __init__(self):
        self.keys = None
        self.values = None


class FakeCache:
    """Mimics transformers.DynamicCache: per-layer [B, H, L, D] tensors grown by update()."""

    def __init__(self):
        self.layers: list[FakeLayer] = []

    def update(self, k, v, layer_idx):
        while len(self.layers) <= layer_idx:
            self.layers.append(FakeLayer())
        layer = self.layers[layer_idx]
        if layer.keys is None:
            layer.keys, layer.values = k, v
        else:
            layer.keys = torch.cat([layer.keys, k], dim=-2)
            layer.values = torch.cat([layer.values, v], dim=-2)
        return layer.keys, layer.values

    def get_seq_length(self):
        return 0 if not self.layers else self.layers[0].keys.shape[-2]


class FakeCausalLM:
    """Deterministic LM whose next token depends on the whole valid history.

    The cache stores token IDs (+1, so zero padding is distinguishable) in
    layer-specific encodings; any packing mistake (wrong layer, wrong column,
    padding treated as context, wrong position IDs) changes or breaks the
    output. Token 0 plays EOS and is chosen often.
    `calls` logs (first token of each row, n input tokens) per forward, with a
    bare int instead of a tuple when the batch has one row.
    """

    n_layers = 3
    heads = 2

    def __init__(self, vocab: int = 64, clock=None, ms_per_token: float = 0.0):
        self.vocab = vocab
        self.calls: list[tuple] = []
        self.clock = clock
        self.ms_per_token = ms_per_token

    def next_token(self, history: list[int]) -> int:
        h = 1469598103
        for t in history:
            h = (h * 1099511 + t + 7) % 2**31
        return 0 if h % 5 == 0 else h % self.vocab

    @staticmethod
    def _encode(tokens: torch.Tensor, layer: int, head: int, which: int) -> torch.Tensor:
        return (tokens.float() + 1) * (1 + layer) * (1 + head) * (1 if which == 0 else -1)

    def __call__(self, input_ids, attention_mask=None, position_ids=None,
                 past_key_values=None, use_cache=True, **_):
        cache = past_key_values if past_key_values is not None else FakeCache()
        bsz, seq = input_ids.shape
        past = cache.get_seq_length()
        if attention_mask is None:
            attention_mask = torch.ones(bsz, past + seq, dtype=torch.long)
        assert attention_mask.shape == (bsz, past + seq), attention_mask.shape
        for layer in range(self.n_layers):
            k = torch.stack([self._encode(input_ids, layer, h, 0) for h in range(self.heads)], 1)
            v = torch.stack([self._encode(input_ids, layer, h, 1) for h in range(self.heads)], 1)
            cache.update(k[..., None], v[..., None], layer)
        logits = torch.zeros(bsz, seq, self.vocab)
        firsts = []
        for b in range(bsz):
            valid = attention_mask[b].bool()
            enc = cache.layers[0].keys[b, 0, valid, 0]
            hist = [int(x) - 1 for x in enc.tolist()]
            assert all(t >= 0 for t in hist), "padding used as context"
            for layer in range(self.n_layers):
                for which, store in ((0, cache.layers[layer].keys), (1, cache.layers[layer].values)):
                    for h in range(self.heads):
                        got = store[b, h, valid, 0]
                        want = self._encode(torch.tensor(hist), layer, h, which)
                        assert torch.equal(got, want), "cache layers/heads mixed up"
            n_valid = len(hist)
            expect_pos = torch.arange(n_valid - seq, n_valid)
            if position_ids is not None:
                assert torch.equal(position_ids[b].cpu(), expect_pos), (position_ids[b], expect_pos)
            else:
                assert n_valid == past + seq, "implicit positions need an unpadded cache"
            for i in range(seq):
                logits[b, i, self.next_token(hist[: n_valid - seq + i + 1])] = 1.0
            firsts.append(hist[0])
        self.calls.append((firsts[0] if bsz == 1 else tuple(firsts), seq))
        if self.clock is not None:
            self.clock.advance_ms(self.ms_per_token * max(bsz, seq) + 1.0)
        return SimpleNamespace(logits=logits, past_key_values=cache)

    def generate_alone(self, prompt: list[int], n: int) -> list[int]:
        """Ground truth straight from next_token, no cache involved."""
        hist, out = list(prompt), []
        for _ in range(n):
            out.append(self.next_token(hist))
            hist.append(out[-1])
        return out


class TableLM:
    """Returns fixed logits rows indexed by how many tokens were generated (canary)."""

    def __init__(self, prompt_len: int, rows: list[list[float]]):
        self.prompt_len = prompt_len
        self.rows = torch.tensor(rows, dtype=torch.float32)

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **_):
        cache = past_key_values if past_key_values is not None else FakeCache()
        cache.update(input_ids[:, None, :, None].float(), input_ids[:, None, :, None].float(), 0)
        row = self.rows[cache.get_seq_length() - self.prompt_len]
        logits = row.repeat(input_ids.shape[0], input_ids.shape[1], 1)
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
