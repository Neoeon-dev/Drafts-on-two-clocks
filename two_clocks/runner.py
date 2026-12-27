"""Model execution: the only module that touches the target model.

`forward` runs exactly one request per forward pass with that request's own KV
cache (the reference baseline path). `decode_batch` + `scatter` run one decode
step for several requests at once (M1), packing their independent caches into a
temporary left-padded batch cache and copying only the new K/V column back.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence


def greedy_argmax(logits: torch.Tensor) -> int:
    """Exact greedy choice over a 1-D logits row; ties resolve to the lowest ID.

    torch.argmax is documented to return the index of the first maximal value,
    which is exactly the lowest-ID tie-break the oracle requires. `.item()`
    synchronises with the device, so the returned int is host-ready.
    """
    return int(torch.argmax(logits, dim=-1).item())


def cache_layers(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(keys, values) per layer, each [batch, kv_heads, seq, head_dim]."""
    if hasattr(cache, "layers"):                       # Transformers >= 4.56 / 5.x
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))  # older DynamicCache


@dataclass
class PendingBatch:
    """Result of a batched decode forward whose cache columns are not yet scattered."""
    caches: list[Any]
    batch_cache: Any
    tokens: list[int]
    logits: torch.Tensor | None = None   # [B, vocab] last-position logits (tests/diagnostics)


@dataclass
class PendingPrefill:
    """Result of a batched prefill forward whose cache columns are not yet scattered."""
    caches: list[Any]           # per-request caches before the chunk (None = fresh)
    batch_cache: Any
    tokens: list[int]           # greedy token after each row's last real position
    logits: torch.Tensor        # [B, vocab] those rows' logits (tests/diagnostics)
    past_len: int               # P: padded past length shared by all rows
    chunk_lens: list[int]       # T_b


class _GpuTimer:
    """Accumulates CUDA-event timings without synchronising; resolved later."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.pending: dict[str, list[tuple[Any, Any]]] = {}

    def start(self):
        if not self.enabled:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def stop(self, name: str, start) -> None:
        if start is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.pending.setdefault(name, []).append((start, ev))

    def resolve(self) -> dict[str, float]:
        """Call only after the device is synchronised (e.g. after a replay)."""
        return {name: sum(s.elapsed_time(e) for s, e in pairs)
                for name, pairs in self.pending.items()}


class TargetRunner:
    """Runs forwards against a Hugging Face causal LM.

    `forward(cache, token_ids)` appends `token_ids` to one request's cache and
    returns (greedy next token after the last input position, updated cache).
    """

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = torch.device(device)
        self.forwards = 0
        self.tokens_processed = 0
        self.host_ms = {"pack": 0.0, "unpack": 0.0, "prefill_pack": 0.0, "prefill_unpack": 0.0}
        self._gpu = _GpuTimer(self.device.type == "cuda")

    # ---- single request (reference path) -------------------------------
    @torch.inference_mode()
    def forward(self, cache: Any, token_ids: list[int]) -> tuple[int, Any]:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        # past_key_values=None on the first chunk lets Transformers create a
        # fresh DynamicCache; later calls extend it. Positions are inferred
        # from the cache length, and with no padding the mask is plain causal.
        out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        token = greedy_argmax(out.logits[0, -1])
        self.forwards += 1
        self.tokens_processed += len(token_ids)
        return token, out.past_key_values

    # ---- batched decode (M1) -------------------------------------------
    @torch.inference_mode()
    def decode_batch(self, caches: list[Any], last_tokens: list[int],
                     kv_lens: list[int]) -> PendingBatch:
        """One decode step for B >= 1 requests with different cache lengths.

        Layout: each request's K/V is left-padded to max(kv_lens). The 2-D
        attention mask zeroes the padding, position_ids carry each request's
        logical position (its own kv_len), so RoPE and causality match a
        single-request decode. Padding never leaves this temporary batch cache.
        """
        bsz = len(caches)
        max_len = max(kv_lens)
        t0 = time.perf_counter()
        # Small host->device copies first: a pageable copy may wait for queued
        # GPU work, and the queue is empty here (the previous commit synced).
        lens = torch.tensor(kv_lens, dtype=torch.long, device=self.device)
        input_ids = torch.tensor(last_tokens, dtype=torch.long, device=self.device)[:, None]
        ev = self._gpu.start()
        batch_cache = type(caches[0])()
        per_req = [cache_layers(c) for c in caches]
        for layer in range(len(per_req[0])):
            # [1, H, L_b, D] -> [L_b, H, D] so pad_sequence pads along sequence.
            ks = [per_req[b][layer][0][0].transpose(0, 1) for b in range(bsz)]
            vs = [per_req[b][layer][1][0].transpose(0, 1) for b in range(bsz)]
            k = pad_sequence(ks, batch_first=True, padding_side="left").transpose(1, 2)
            v = pad_sequence(vs, batch_first=True, padding_side="left").transpose(1, 2)
            batch_cache.update(k.contiguous(), v.contiguous(), layer)
        cols = torch.arange(max_len + 1, device=self.device)
        attention_mask = (cols[None, :] >= (max_len - lens)[:, None]).long()  # [B, max_len+1]
        position_ids = lens[:, None]                                         # [B, 1]
        self._gpu.stop("pack", ev)
        self.host_ms["pack"] += (time.perf_counter() - t0) * 1000.0

        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         position_ids=position_ids, past_key_values=batch_cache, use_cache=True)
        # One device sync for the whole batch; first-max semantics per row.
        last = out.logits[:, -1, :]
        tokens = [int(t) for t in torch.argmax(last, dim=-1).tolist()]
        self.forwards += 1
        self.tokens_processed += bsz
        return PendingBatch(caches, out.past_key_values, tokens, last)

    @torch.inference_mode()
    def scatter(self, pending: PendingBatch, keep: list[bool]) -> None:
        """Append each kept request's new K/V column (the last position) to its own cache.

        Called after tokens were emitted, so cache bookkeeping never delays a
        commit. Finished requests (keep=False) are skipped: their caches are freed.
        """
        t0 = time.perf_counter()
        ev = self._gpu.start()
        for layer, (k, v) in enumerate(cache_layers(pending.batch_cache)):
            k_new, v_new = k[:, :, -1:, :], v[:, :, -1:, :]
            for b, cache in enumerate(pending.caches):
                if keep[b]:
                    cache.update(k_new[b:b + 1], v_new[b:b + 1], layer)
        pending.batch_cache = None
        self._gpu.stop("unpack", ev)
        self.host_ms["unpack"] += (time.perf_counter() - t0) * 1000.0

    # ---- batched prefill (M2) ------------------------------------------
    @torch.inference_mode()
    def prefill_batch(self, caches: list[Any], chunks: list[list[int]],
                      kv_lens: list[int]) -> PendingPrefill:
        """One forward over B >= 2 prompt chunks with ragged lengths and ragged caches.

        Row b's key/value sequence is laid out as
            [ left pad (P - kv_b) | past_b (kv_b) | chunk_b (T_b) | right pad (Tmax - T_b) ]
        with P = max kv_b and Tmax = max T_b. The past is left-padded inside a
        temporary batch cache, and the new tokens are right-padded in input_ids.
        Real queries never see padding: the past padding is masked, and the
        trailing padding sits after them, so the causal mask hides it. Padded
        queries always follow at least one real key in their row, so no
        attention row is fully masked (no NaN from an all -inf softmax).
        Position ids are each row's logical positions kv_b + i. Row b's
        first-token logits are at query index T_b - 1.
        """
        bsz = len(chunks)
        lens = [len(c) for c in chunks]
        t_max, p_max = max(lens), max(kv_lens)
        t0 = time.perf_counter()
        # Small host->device copies first (see decode_batch).
        input_ids = torch.tensor([c + [0] * (t_max - len(c)) for c in chunks],
                                 dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[kv + i for i in range(t_max)] for kv in kv_lens],
                                    dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(
            [[0] * (p_max - kv) + [1] * (kv + t) + [0] * (t_max - t) for kv, t in zip(kv_lens, lens)],
            dtype=torch.long, device=self.device)                         # [B, P + Tmax]
        last_idx = torch.tensor([t - 1 for t in lens], dtype=torch.long, device=self.device)
        rows = torch.arange(bsz, device=self.device)
        ev = self._gpu.start()
        batch_cache = None                       # all fresh: the model creates the cache
        if p_max > 0:
            ref = next(c for c in caches if c is not None and c.get_seq_length() > 0)
            ref_layers = cache_layers(ref)
            per_req = [cache_layers(c) if c is not None else None for c in caches]
            batch_cache = type(ref)()
            for layer, (rk, rv) in enumerate(ref_layers):
                ks, vs = [], []
                for b in range(bsz):
                    if per_req[b] is None:       # fresh request: empty past, all padding
                        ks.append(rk.new_zeros((0, rk.shape[1], rk.shape[3])))
                        vs.append(rv.new_zeros((0, rv.shape[1], rv.shape[3])))
                    else:
                        ks.append(per_req[b][layer][0][0].transpose(0, 1))
                        vs.append(per_req[b][layer][1][0].transpose(0, 1))
                k = pad_sequence(ks, batch_first=True, padding_side="left").transpose(1, 2)
                v = pad_sequence(vs, batch_first=True, padding_side="left").transpose(1, 2)
                batch_cache.update(k.contiguous(), v.contiguous(), layer)
        self._gpu.stop("prefill_pack", ev)
        self.host_ms["prefill_pack"] += (time.perf_counter() - t0) * 1000.0

        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         position_ids=position_ids, past_key_values=batch_cache, use_cache=True)
        last = out.logits[rows, last_idx]                                 # [B, vocab]
        tokens = [int(t) for t in torch.argmax(last, dim=-1).tolist()]   # one sync
        self.forwards += 1
        self.tokens_processed += sum(lens)
        return PendingPrefill(caches, out.past_key_values, tokens, last, p_max, lens)

    @torch.inference_mode()
    def scatter_prefill(self, pending: PendingPrefill, keep: list[bool]) -> list[Any]:
        """Append row b's real new K/V columns [P, P + T_b) to its own cache.

        Fresh requests get a new cache holding a compact copy, so no request
        cache aliases the padded batch tensors. Returns the per-request caches
        (None where keep is False).
        """
        t0 = time.perf_counter()
        ev = self._gpu.start()
        p = pending.past_len
        result: list[Any] = [None] * len(pending.caches)
        layers = cache_layers(pending.batch_cache)
        for b, cache in enumerate(pending.caches):
            if not keep[b]:
                continue
            t = pending.chunk_lens[b]
            if cache is None:
                cache = type(pending.batch_cache)()
            for layer, (k, v) in enumerate(layers):
                cache.update(k[b:b + 1, :, p:p + t, :].contiguous(),
                             v[b:b + 1, :, p:p + t, :].contiguous(), layer)
            result[b] = cache
        pending.batch_cache = None
        self._gpu.stop("prefill_unpack", ev)
        self.host_ms["prefill_unpack"] += (time.perf_counter() - t0) * 1000.0
        return result

    def timing_counters(self) -> dict[str, float]:
        """Pack/unpack overhead. GPU values need a prior device synchronisation."""
        out = {f"{name}_host_ms": ms for name, ms in self.host_ms.items()}
        for name, ms in self._gpu.resolve().items():
            out[f"{name}_gpu_ms"] = ms
        return out
