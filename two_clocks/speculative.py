"""M6: exact greedy speculative decoding on the M2 schedule (variant `speculative_decode`).

Scheduling is M2's, unchanged: FIFO admission up to 8, every decoding request
advances in one target forward, then up to two 128-token prefill chunks
(<= 256 tokens) in one forward. Only the decode phase changes.

Token and KV invariants (C = prompt + emitted, the committed context):
  * target cache holds C[:-1]; the last emitted token x = C[-1] is consumed by
    the next target forward, at position kv_len = len(C) - 1 (as in M0-M2).
  * draft cache holds C[:d], d <= len(C) - 1, where d is tracked per request.
    The draft only ever contains committed tokens. A request whose draft is
    behind (ordinary decodes, first speculation) catches up from C.

Output budget (default): the judge limits each request to 8 commits per step;
  there is no limit across requests. Every eligible decoding request proposes
  k = min(K, remaining - 1, 7) draft tokens, so its correction or bonus token
  always fits: with K = 3 a request commits at most 4 tokens per step, and 8
  decoding requests may commit 32 tokens in one step. Final prefill chunks
  emit first tokens for other requests and take nothing from this.
  Requests with remaining = 1 are ordinary length-1 rows; if no request is
  eligible (or speculation is disabled) the step uses ordinary M1 batched decode.

Optional experimental global mode (SpecConfig.global_emit_budget = N; off by
  default): reserve 1 token per decoding request and per planned final prefill
  chunk, and hand the remaining N - reserved tokens to eligible requests one at
  a time, round robin from a rotating start (k = allocated extra tokens).

One speculative decode step:
  1. Draft preparation: a request whose draft lags by more than
     `max_inline_catchup` tokens is caught up to C[:-1] with draft prefill
     forwards (<= `catchup_chunk` tokens per row per forward).
  2. Proposals: one draft forward over each row's catch-up tokens C[d:], then
     k_max - 1 single-token forwards; greedy argmax with first-max ties.
  3. Verification: one target forward over [x, y1..y_k] for every decoding
     request (k = 0 rows are ordinary decodes in the same forward). Target
     argmax at x predicts y1, at y_i predicts y_{i+1}, at y_k the bonus token.
  4. Accept the longest prefix with y_i == target prediction; commit those
     and then the target's own token at the first mismatch (or the bonus).
     Every emitted token is a target argmax; nothing unverified is emitted.
  5. KV: the target cache gets the columns of x, y1..y_a (a = accepted), so it
     holds C_new[:-1]. The draft cache gets its catch-up columns and
     y1..y_min(a, k_max - 1) (y_k is never fed to the draft). Rejected
     columns are never copied: rollback is "do not keep".
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from .draft import DraftHandle, static_identity
from .engine import BatchedPrefillEngine, Emit
from .request import Phase, RequestState
from .runner import _GpuTimer
from .spec_runner import SpecRunner

MAX_COMMITS_PER_REQUEST_STEP = 8   # judge contract (per request, per step)


@dataclass(frozen=True)
class SpecConfig:
    max_draft_len: int = 3            # K
    # None (default): only the judge's per-request limit applies; every eligible decoding request
    # speculates with k = min(K, remaining - 1, 7). An integer turns on the optional experimental
    # global mode: at most that many tokens per step across all requests. Reserved tokens (one per
    # decoding request and per first token) are always emitted; round-robin speculation only uses
    # what is left.
    global_emit_budget: int | None = None
    enabled: bool = True
    max_inline_catchup: int = 4       # lag handled inside the first proposal forward
    catchup_chunk: int = 256          # draft catch-up tokens per row per forward

    def __post_init__(self):
        if self.max_draft_len < 1:
            raise ValueError("max_draft_len must be positive")
        if self.global_emit_budget is not None and self.global_emit_budget < 1:
            raise ValueError("global_emit_budget must be positive or None")
        if self.max_inline_catchup < 1 or self.catchup_chunk < 1:
            raise ValueError("catch-up limits must be positive")
        if self.max_draft_len + 1 > MAX_COMMITS_PER_REQUEST_STEP:
            raise ValueError("a request may commit at most 8 tokens per step: max_draft_len <= 7")


@dataclass
class DraftState:
    cache: Any = None
    length: int = 0                   # committed tokens held by the draft cache


def extra_capacity(budget: int, decoding: int, final_prefills: int) -> int:
    """Global mode only: output tokens left after reserving one per decoding request and per first token."""
    return budget - decoding - final_prefills


def proposal_cap(max_draft_len: int, remaining: int) -> int:
    """Draft tokens a request may propose this step: its correction/bonus token must still fit
    in both its output budget and the judge's limit of 8 commits per request per step."""
    return max(0, min(max_draft_len, remaining - 1, MAX_COMMITS_PER_REQUEST_STEP - 1))


def accepted_prefix(proposals: list[int], preds: list[int]) -> int:
    """Length of the longest prefix where each draft token equals the target's prediction."""
    a = 0
    while a < len(proposals) and proposals[a] == preds[a]:
        a += 1
    return a


class RoundRobinAllocator:
    """Token-level round robin over eligible requests (admission order), starting
    after the last request that received an extra token in the previous step."""

    def __init__(self):
        self.cursor = -1              # admit_seq of the last request served

    def allocate(self, eligible: list[tuple[RequestState, int]], extra: int) -> dict[int, int]:
        if extra <= 0 or not eligible:
            return {}
        order = sorted(eligible, key=lambda rc: rc[0].admit_seq)
        start = next((i for i, (r, _) in enumerate(order) if r.admit_seq > self.cursor), 0)
        order = order[start:] + order[:start]
        alloc = {r.seq: 0 for r, _ in order}
        progress = True
        while extra > 0 and progress:
            progress = False
            for r, cap in order:
                if extra == 0:
                    break
                if alloc[r.seq] < cap:
                    alloc[r.seq] += 1
                    extra -= 1
                    progress = True
                    self.cursor = r.admit_seq
        return {s: n for s, n in alloc.items() if n > 0}


class SpeculativeEngine(BatchedPrefillEngine):
    """M2 engine whose decode phase speculates with a draft model when the budget allows."""

    def __init__(self, runner: SpecRunner, scheduler, max_active: int = 8,
                 draft: DraftHandle | None = None, config: SpecConfig | None = None):
        super().__init__(runner, scheduler, max_active)
        if not isinstance(runner, SpecRunner):
            raise TypeError("SpeculativeEngine needs a SpecRunner")
        self.config = config or SpecConfig()
        self.draft = draft
        self.draft_runner = SpecRunner(draft.model, str(runner.device)) if draft is not None else None
        self.allocator = RoundRobinAllocator()
        self._drafts: dict[int, DraftState] = {}
        self._plan = None
        self._timer = _GpuTimer(runner.device.type == "cuda")
        self.counters.update({k: 0 for k in (
            "spec_steps", "spec_verify_forwards", "spec_verify_rows", "spec_verify_ordinary_rows",
            "spec_rows", "spec_proposed", "spec_accepted", "spec_rejected", "spec_discarded_suffix",
            "spec_committed_in_verify", "spec_committed_spec_rows", "spec_draft_prefill_forwards",
            "spec_draft_decode_forwards", "spec_catchup_tokens", "spec_ordinary_decode_steps",
            "spec_fallback_budget", "spec_fallback_ineligible")})
        self.counters.update({k: 0.0 for k in (
            "spec_draft_prepare_host_ms", "spec_draft_generate_host_ms", "spec_verify_host_ms",
            "spec_rollback_host_ms")})
        self.proposal_hist: dict[str, int] = {}
        self.accepted_hist: dict[str, int] = {}
        self.spec_batch_hist: dict[str, int] = {}

    # ---- step body -------------------------------------------------------
    def _execute(self, plan, emit: Emit) -> None:
        self._plan = plan                 # the decode phase needs the planned final prefills
        super()._execute(plan, emit)

    def _decode(self, reqs: list[RequestState], emit: Emit) -> None:
        cfg = self.config
        eligible = []
        if cfg.enabled and self.draft_runner is not None:
            eligible = [(r, proposal_cap(cfg.max_draft_len, r.remaining)) for r in reqs]
            eligible = [(r, c) for r, c in eligible if c > 0]
        if cfg.global_emit_budget is None:              # default: per-request limit only
            alloc = {r.seq: c for r, c in eligible}
        else:                                           # optional experimental global budget
            finals = sum(1 for ch in (self._plan.prefills if self._plan else []) if ch.is_final)
            extra = extra_capacity(cfg.global_emit_budget, len(reqs), finals)
            alloc = self.allocator.allocate(eligible, extra) if eligible else {}
        if not alloc:
            self.counters["spec_ordinary_decode_steps"] += 1
            self.counters["spec_fallback_budget" if eligible else "spec_fallback_ineligible"] += 1
            super()._decode(reqs, emit)
            return
        self._speculate(reqs, [alloc.get(r.seq, 0) for r in reqs], emit)

    def _commit(self, r: RequestState, token: int, emit: Emit) -> None:
        super()._commit(r, token, emit)
        if r.phase is Phase.FINISHED:
            self._drafts.pop(r.seq, None)   # target cache was released by the base class

    # ---- speculation -----------------------------------------------------
    def _speculate(self, reqs: list[RequestState], ks: list[int], emit: Emit) -> None:
        cfg, cnt = self.config, self.counters
        spec = [i for i, k in enumerate(ks) if k > 0]
        kmax = max(ks)
        states = [self._drafts.setdefault(reqs[i].seq, DraftState()) for i in spec]

        t0, ev = time.perf_counter(), self._timer.start()
        far = [(reqs[i], st) for i, st in zip(spec, states)
               if _ctx_len(reqs[i]) - st.length > cfg.max_inline_catchup]
        if far:
            self._catch_up(far)
        catch = [_ctx_slice(reqs[i], st.length, _ctx_len(reqs[i])) for i, st in zip(spec, states)]
        dprep = self.draft_runner.prepare_proposal([st.length for st in states], catch)
        vprep = self.runner.prepare_verify([r.kv_len for r in reqs], [r.last_token for r in reqs], ks, spec)
        self._timer.stop("spec_draft_prepare", ev)
        t1, ev = time.perf_counter(), self._timer.start()
        dp = self.draft_runner.propose([st.cache for st in states], dprep, kmax)
        self._timer.stop("spec_draft_generate", ev)
        t2, ev = time.perf_counter(), self._timer.start()
        vp = self.runner.verify([r.cache for r in reqs], vprep, dp.proposals)
        self._timer.stop("spec_verify", ev)
        t3 = time.perf_counter()

        accepted = []
        for i, r in enumerate(reqs):                 # admission order; tokens host-ready
            k = ks[i]
            props, preds = vp.proposals[i], vp.preds[i]
            a = accepted_prefix(props, preds[:k])
            for token in props[:a] + [preds[a]]:
                self._commit(r, token, emit)
            accepted.append(a)
            cnt["spec_committed_in_verify"] += a + 1
            if k:
                cnt["spec_rows"] += 1
                cnt["spec_proposed"] += k
                cnt["spec_accepted"] += a
                cnt["spec_rejected"] += k - a
                cnt["spec_discarded_suffix"] += max(0, k - a - 1)
                cnt["spec_committed_spec_rows"] += a + 1
                _bump(self.proposal_hist, k)
                _bump(self.accepted_hist, a)

        t4, ev = time.perf_counter(), self._timer.start()
        keep = [None if r.phase is Phase.FINISHED else a + 1 for r, a in zip(reqs, accepted)]
        for r, cache, n in zip(reqs, self.runner.scatter_verified(vp, keep), keep):
            if n is not None:
                r.cache, r.kv_len = cache, r.kv_len + n
        keep_d = [None if reqs[i].phase is Phase.FINISHED else min(accepted[i], kmax - 1) for i in spec]
        for st, cache, n, lc in zip(states, self.draft_runner.scatter_proposal(dp, keep_d), keep_d,
                                    dprep.catch_lens):
            if n is not None:
                st.cache, st.length = cache, st.length + lc + n
        self._timer.stop("spec_rollback", ev)
        t5 = time.perf_counter()

        cnt["spec_steps"] += 1
        cnt["spec_verify_forwards"] += 1
        cnt["spec_verify_rows"] += len(reqs)
        cnt["spec_verify_ordinary_rows"] += len(reqs) - len(spec)
        cnt["spec_draft_decode_forwards"] += kmax
        _bump(self.spec_batch_hist, len(spec))
        self._count_decode_batch(len(reqs))          # one target forward over all decoding rows
        cnt["spec_draft_prepare_host_ms"] += (t1 - t0) * 1000.0
        cnt["spec_draft_generate_host_ms"] += (t2 - t1) * 1000.0
        cnt["spec_verify_host_ms"] += (t3 - t2) * 1000.0
        cnt["spec_rollback_host_ms"] += (t5 - t4) * 1000.0

    def _catch_up(self, rows: list[tuple[RequestState, DraftState]]) -> None:
        """Feed C[d : len(C) - 1] to each row's draft (prefill forwards, batched across rows)."""
        dr = self.draft_runner
        while True:
            todo = [(r, st) for r, st in rows if st.length < _ctx_len(r) - 1]
            if not todo:
                return
            pieces = [_ctx_slice(r, st.length, min(st.length + self.config.catchup_chunk, _ctx_len(r) - 1))
                      for r, st in todo]
            if len(todo) == 1:
                _, todo[0][1].cache = dr.forward(todo[0][1].cache, pieces[0])
            else:
                pending = dr.prefill_batch([st.cache for _, st in todo], pieces, [st.length for _, st in todo])
                for (_, st), cache in zip(todo, dr.scatter_prefill(pending, [True] * len(todo))):
                    st.cache = cache
            for (_, st), piece in zip(todo, pieces):
                st.length += len(piece)
            self.counters["spec_draft_prefill_forwards"] += 1
            self.counters["spec_catchup_tokens"] += sum(map(len, pieces))

    # ---- reporting -------------------------------------------------------
    def final_counters(self) -> dict:
        c = super().final_counters()
        v, p = c["spec_verify_forwards"], c["spec_proposed"]
        c["spec_acceptance_fraction"] = c["spec_accepted"] / p if p else 0.0
        c["spec_accepted_per_verify"] = c["spec_accepted"] / v if v else 0.0
        c["spec_committed_per_verify"] = c["spec_committed_in_verify"] / v if v else 0.0
        c["spec_committed_per_spec_row"] = (c["spec_committed_spec_rows"] / c["spec_rows"]
                                            if c["spec_rows"] else 0.0)
        c["spec_batch_mean"] = c["spec_rows"] / v if v else 0.0
        c["spec_ordinary_decode_forwards"] = c["decode_batches"] - v
        c["spec_target_prefill_forwards"] = c["prefill_forwards"]
        c["spec_draft_forwards"] = self.draft_runner.forwards if self.draft_runner else 0
        c["spec_proposal_len_hist"] = _sorted(self.proposal_hist)
        c["spec_accepted_len_hist"] = _sorted(self.accepted_hist)
        c["spec_batch_hist"] = _sorted(self.spec_batch_hist)
        if self.draft_runner is not None:
            c.update({f"draft_{k}": val for k, val in self.draft_runner.timing_counters().items()})
        c.update({f"{k}_gpu_ms": ms for k, ms in self._timer.resolve().items()})
        return c

    def describe(self) -> dict:
        d = super().describe()
        d.update({"speculation": asdict(self.config),
                  "allocator": "per_request" if self.config.global_emit_budget is None else "token_round_robin",
                  "draft": static_identity()})
        if self.draft is not None:
            d["draft_loaded"] = dict(self.draft.identity)
        return d


def _ctx_len(r: RequestState) -> int:
    return len(r.prompt_ids) + len(r.emitted)


def _ctx_slice(r: RequestState, start: int, end: int) -> list[int]:
    """C[start:end] without materialising the whole committed context."""
    n = len(r.prompt_ids)
    if end <= n:
        return r.prompt_ids[start:end]
    if start >= n:
        return r.emitted[start - n:end - n]
    return r.prompt_ids[start:] + r.emitted[:end - n]


def _bump(hist: dict[str, int], key) -> None:
    hist[str(key)] = hist.get(str(key), 0) + 1


def _sorted(hist: dict[str, int]) -> dict[str, int]:
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
