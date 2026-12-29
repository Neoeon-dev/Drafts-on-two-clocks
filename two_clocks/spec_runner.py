"""Speculative execution primitives (M6): batched greedy draft proposals and
multi-position target verification over ragged per-request caches.

`SpecRunner` extends TargetRunner (whose methods are inherited unchanged, so
the M2 prefill and M1 decode paths are the same code) with:

  propose(): one draft forward over each row's catch-up tokens (the committed
      tokens its draft cache lacks), then kmax - 1 single-token forwards, all
      on one temporary batch cache. Greedy tokens stay on the device; nothing
      is synchronised.
      Row layout:  [left pad | past (d_b) | catch-up (L_b) | right pad | y1 .. y_{kmax-1}]
  verify(): one target forward over [x, y1 .. y_k] per row (x = last emitted
      token, which the target cache does not yet hold), right-padded to
      kmax + 1. Argmax runs on the device at every position; one transfer
      brings back the predictions and proposals as Python ints.
      Row layout:  [left pad | past (kv_b) | x, y1..y_kb | right pad]
  scatter_*(): copy only the columns of accepted (committed) tokens into each
      request's own cache. Rejected columns are never copied, so rollback is
      "do not keep" and no cache is ever cropped.

Masks: 2-D, zero on every pad column; position ids are each row's logical
positions, so RoPE and causality match an unpadded single-request run. Pad
queries always follow a real key in their row (no fully masked softmax row).
All host-built tensors are created in `prepare_*` before any forward of the
step is launched: a pageable host->device copy waits for queued GPU work.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from .runner import TargetRunner, cache_layers


def pack_left(caches: list[Any], kv_lens: list[int]) -> tuple[Any, int]:
    """Left-pad per-request caches into one temporary batch cache (None if all empty)."""
    p_max = max(kv_lens)
    if p_max == 0:
        return None, 0
    ref = next(c for c, n in zip(caches, kv_lens) if c is not None and n > 0)
    per_req = [cache_layers(c) if (c is not None and n > 0) else None for c, n in zip(caches, kv_lens)]
    batch_cache = type(ref)()
    for layer, (rk, rv) in enumerate(cache_layers(ref)):
        ks, vs = [], []
        for b in range(len(caches)):
            if per_req[b] is None:
                ks.append(rk.new_zeros((0, rk.shape[1], rk.shape[3])))
                vs.append(rv.new_zeros((0, rv.shape[1], rv.shape[3])))
            else:
                ks.append(per_req[b][layer][0][0].transpose(0, 1))
                vs.append(per_req[b][layer][1][0].transpose(0, 1))
        k = pad_sequence(ks, batch_first=True, padding_side="left").transpose(1, 2)
        v = pad_sequence(vs, batch_first=True, padding_side="left").transpose(1, 2)
        batch_cache.update(k.contiguous(), v.contiguous(), layer)
    return batch_cache, p_max


def _append_columns(cache: Any, batch_cache: Any, row: int, spans: list[tuple[int, int]]) -> Any:
    """Append row `row`'s columns in `spans` of batch_cache to cache (new cache if None)."""
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return cache
    if cache is None:
        cache = type(batch_cache)()
    for layer, (k, v) in enumerate(cache_layers(batch_cache)):
        ks = [k[row:row + 1, :, a:b, :] for a, b in spans]
        vs = [v[row:row + 1, :, a:b, :] for a, b in spans]
        cache.update((torch.cat(ks, 2) if len(ks) > 1 else ks[0]).contiguous(),
                     (torch.cat(vs, 2) if len(vs) > 1 else vs[0]).contiguous(), layer)
    return cache


@dataclass
class ProposalInputs:
    d_lens: list[int]
    catch_lens: list[int]
    ids: torch.Tensor          # [B, Lmax]
    pos: torch.Tensor          # [B, Lmax]
    mask: torch.Tensor         # [B, P + Lmax]
    last_idx: torch.Tensor     # [B]
    next_pos: torch.Tensor     # [B, 1] position of y1


@dataclass
class DraftPending:
    caches: list[Any]
    batch_cache: Any
    past_len: int              # P
    catch_max: int             # Lmax
    catch_lens: list[int]
    proposals: torch.Tensor    # [B, kmax] on device


@dataclass
class VerifyInputs:
    kv_lens: list[int]
    n_props: list[int]         # k_b per row (0 = ordinary decode row)
    x: torch.Tensor            # [B, 1] last emitted tokens
    pos: torch.Tensor          # [B, kmax + 1]
    mask: torch.Tensor         # [B, P + kmax + 1]
    rows: torch.Tensor | None  # batch row of each draft row


@dataclass
class VerifyPending:
    caches: list[Any]
    batch_cache: Any
    past_len: int
    preds: list[list[int]]     # target argmax at each input position, per row (real positions only)
    proposals: list[list[int]] # y1..y_kb per row


class SpecRunner(TargetRunner):
    def __init__(self, model: Any, device: str):
        super().__init__(model, device)
        self.host_ms.update({"propose": 0.0, "verify": 0.0, "rollback": 0.0})

    # ---- draft proposals -------------------------------------------------
    def prepare_proposal(self, d_lens: list[int], catch: list[list[int]]) -> ProposalInputs:
        lens = [len(c) for c in catch]
        if min(lens) < 1:
            raise ValueError("every proposal row needs at least one catch-up token")
        l_max, p_max = max(lens), max(d_lens)
        dev = self.device
        return ProposalInputs(
            d_lens=list(d_lens), catch_lens=lens,
            ids=torch.tensor([c + [0] * (l_max - len(c)) for c in catch], dtype=torch.long, device=dev),
            pos=torch.tensor([[d + i for i in range(l_max)] for d in d_lens], dtype=torch.long, device=dev),
            mask=torch.tensor([[0] * (p_max - d) + [1] * (d + n) + [0] * (l_max - n)
                               for d, n in zip(d_lens, lens)], dtype=torch.long, device=dev),
            last_idx=torch.tensor([n - 1 for n in lens], dtype=torch.long, device=dev),
            next_pos=torch.tensor([[d + n] for d, n in zip(d_lens, lens)], dtype=torch.long, device=dev))

    @torch.inference_mode()
    def propose(self, caches: list[Any], inp: ProposalInputs, kmax: int) -> DraftPending:
        t0 = time.perf_counter()
        bsz = len(caches)
        batch_cache, p_max = pack_left(caches, inp.d_lens)
        rows = torch.arange(bsz, device=self.device)
        out = self.model(input_ids=inp.ids, attention_mask=inp.mask, position_ids=inp.pos,
                         past_key_values=batch_cache, use_cache=True)
        ys = [torch.argmax(out.logits[rows, inp.last_idx], dim=-1)]       # device, first-max
        cache, mask = out.past_key_values, inp.mask
        ones = torch.ones((bsz, 1), dtype=mask.dtype, device=self.device)
        for j in range(1, kmax):
            mask = torch.cat([mask, ones], dim=1)
            out = self.model(input_ids=ys[-1][:, None], attention_mask=mask,
                             position_ids=inp.next_pos + (j - 1), past_key_values=cache, use_cache=True)
            ys.append(torch.argmax(out.logits[:, -1], dim=-1))
            cache = out.past_key_values
        self.forwards += kmax
        self.tokens_processed += sum(inp.catch_lens) + bsz * (kmax - 1)
        self.host_ms["propose"] += (time.perf_counter() - t0) * 1000.0
        return DraftPending(caches, cache, p_max, max(inp.catch_lens), inp.catch_lens, torch.stack(ys, 1))

    @torch.inference_mode()
    def scatter_proposal(self, pending: DraftPending, keep_fed: list[int | None]) -> list[Any]:
        """Row b keeps its catch-up columns and its first keep_fed[b] fed proposals (None: drop)."""
        t0 = time.perf_counter()
        p, l_max = pending.past_len, pending.catch_max
        out: list[Any] = [None] * len(pending.caches)
        for b, keep in enumerate(keep_fed):
            if keep is None:
                continue
            out[b] = _append_columns(pending.caches[b], pending.batch_cache, b,
                                     [(p, p + pending.catch_lens[b]), (p + l_max, p + l_max + keep)])
        pending.batch_cache = None
        self.host_ms["rollback"] += (time.perf_counter() - t0) * 1000.0
        return out

    # ---- target verification ---------------------------------------------
    def prepare_verify(self, kv_lens: list[int], last_tokens: list[int], n_props: list[int],
                       draft_rows: list[int]) -> VerifyInputs:
        t = max(n_props) + 1
        p_max = max(kv_lens)
        dev = self.device
        return VerifyInputs(
            kv_lens=list(kv_lens), n_props=list(n_props),
            x=torch.tensor(last_tokens, dtype=torch.long, device=dev)[:, None],
            pos=torch.tensor([[kv + i for i in range(t)] for kv in kv_lens], dtype=torch.long, device=dev),
            mask=torch.tensor([[0] * (p_max - kv) + [1] * (kv + k + 1) + [0] * (t - k - 1)
                               for kv, k in zip(kv_lens, n_props)], dtype=torch.long, device=dev),
            rows=torch.tensor(draft_rows, dtype=torch.long, device=dev) if draft_rows else None)

    @torch.inference_mode()
    def verify(self, caches: list[Any], inp: VerifyInputs, proposals: torch.Tensor | None) -> VerifyPending:
        t0 = time.perf_counter()
        bsz, kmax = len(caches), max(inp.n_props)
        batch_cache, p_max = pack_left(caches, inp.kv_lens)
        if kmax > 0:
            full = torch.zeros((bsz, kmax), dtype=torch.long, device=self.device)
            full[inp.rows] = proposals[:, :kmax]
            ids = torch.cat([inp.x, full], dim=1)
        else:
            full, ids = None, inp.x
        out = self.model(input_ids=ids, attention_mask=inp.mask, position_ids=inp.pos,
                         past_key_values=batch_cache, use_cache=True)
        preds = torch.argmax(out.logits, dim=-1)                          # [B, kmax+1] on device
        flat = (torch.cat([preds.flatten(), full.flatten()]) if full is not None
                else preds.flatten()).tolist()                            # the one sync
        width = kmax + 1
        pred_rows = [flat[b * width:(b + 1) * width][:k + 1] for b, k in enumerate(inp.n_props)]
        base = bsz * width
        prop_rows = [flat[base + b * kmax:base + b * kmax + k] for b, k in enumerate(inp.n_props)]
        self.forwards += 1
        self.tokens_processed += sum(k + 1 for k in inp.n_props)
        self.host_ms["verify"] += (time.perf_counter() - t0) * 1000.0
        return VerifyPending(caches, out.past_key_values, p_max,
                             [[int(t) for t in r] for r in pred_rows], [[int(t) for t in r] for r in prop_rows])

    @torch.inference_mode()
    def scatter_verified(self, pending: VerifyPending, keep: list[int | None]) -> list[Any]:
        """Row b keeps its first keep[b] verified input columns (x, y1..y_a); None: drop."""
        t0 = time.perf_counter()
        p = pending.past_len
        out: list[Any] = [None] * len(pending.caches)
        for b, n in enumerate(keep):
            if n is not None:
                out[b] = _append_columns(pending.caches[b], pending.batch_cache, b, [(p, p + n)])
        pending.batch_cache = None
        self.host_ms["rollback"] += (time.perf_counter() - t0) * 1000.0
        return out
