"""Engine: owns request state and executes scheduler plans through a runner."""
from __future__ import annotations

from collections import deque
from typing import Callable

from .request import Phase, RequestState
from .runner import TargetRunner
from .scheduler import Scheduler, StepPlan

Emit = Callable[[str, int], None]


class Engine:
    """Implements the judge contract: `step(arrivals, emit) -> None`.

    The base class is the reference baseline: every decode is its own
    single-request forward, in admission order.
    """

    def __init__(self, runner: TargetRunner, scheduler: Scheduler, max_active: int = 8):
        self.runner = runner
        self.scheduler = scheduler
        self.max_active = max_active
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []
        self._arrival_seq = 0
        self._admit_seq = 0
        self.steps = 0
        self.counters = {"decode_batches": 0, "decoded_tokens": 0, "max_decode_batch": 0,
                         "prefill_chunks": 0, "prefill_tokens": 0, "emitted": 0, "finished": 0}

    # ---- contract -----------------------------------------------------
    def step(self, arrivals: list[dict], emit: Emit) -> None:
        for req in arrivals:
            self._enqueue(req)
        for r in self.scheduler.admit(self.waiting, self.active, self.max_active):
            r.phase = Phase.PREFILL
            r.admit_seq = self._admit_seq
            self._admit_seq += 1
            self.active.append(r)
        if self.active:
            self._execute(self.scheduler.plan(self.active), emit)
        self.steps += 1

    @property
    def idle(self) -> bool:
        return not self.waiting and not self.active

    def describe(self) -> dict:
        """The engine's actual configuration, read from the live objects."""
        sched = self.scheduler
        chunk = getattr(sched, "chunk_size", None)
        return {
            "engine": type(self).__name__,
            "scheduler": type(sched).__name__,
            "decode": "batched" if isinstance(self, BatchedDecodeEngine) else "per_request",
            "prefill": "batched" if isinstance(self, BatchedPrefillEngine) else "single_chunk",
            "prefill_chunk": chunk,
            "max_prefill_requests": getattr(sched, "max_prefill_requests", 1),
            "max_prefill_tokens": getattr(sched, "max_prefill_tokens", chunk),
            "max_active": self.max_active,
        }

    def final_counters(self) -> dict:
        """Counters for reports. Call after the device is synchronised."""
        c = dict(self.counters)
        c["target_forwards"] = self.runner.forwards
        c["decode_batch_size_avg"] = (c["decoded_tokens"] / c["decode_batches"]
                                      if c["decode_batches"] else 0.0)
        # Prefill counters. M0/M1 run one unpadded chunk per prefill forward;
        # M2 records its own values in self.counters.
        c.setdefault("prefill_forwards", c["prefill_chunks"])
        c.setdefault("max_prefill_batch", 1 if c["prefill_chunks"] else 0)
        c.setdefault("prefill_pad_tokens", 0)       # padded query slots in prefill inputs
        c.setdefault("prefill_kv_pad_tokens", 0)    # padded past-cache slots in prefill batches
        c["prefill_batch_size_avg"] = (c["prefill_chunks"] / c["prefill_forwards"]
                                       if c["prefill_forwards"] else 0.0)
        slots = c["prefill_tokens"] + c["prefill_pad_tokens"]
        c["prefill_padding_overhead"] = c["prefill_pad_tokens"] / slots if slots else 0.0
        c.update(self.runner.timing_counters())
        return c

    # ---- internals ----------------------------------------------------
    def _enqueue(self, req: dict) -> None:
        prompt = [int(t) for t in req["prompt_ids"]]
        n_out = int(req["output_tokens"])
        if not prompt or n_out < 1:
            raise ValueError(f"invalid request {req.get('request_id')!r}")
        self.waiting.append(RequestState(
            request_id=str(req["request_id"]), arrival_ms=float(req["arrival_ms"]),
            prompt_ids=prompt, output_tokens=n_out, seq=self._arrival_seq))
        self._arrival_seq += 1

    def _execute(self, plan: StepPlan, emit: Emit) -> None:
        if plan.decodes:
            self._decode(plan.decodes, emit)
        if plan.prefill is not None:
            chunk = plan.prefill
            r = chunk.request
            token, r.cache = self.runner.forward(r.cache, r.prompt_ids[chunk.start:chunk.end])
            r.prefill_pos = chunk.end
            r.kv_len = chunk.end
            self.counters["prefill_chunks"] += 1
            self.counters["prefill_tokens"] += chunk.end - chunk.start
            if chunk.is_final:
                # The first output token comes straight from the final chunk's logits.
                r.phase = Phase.DECODE
                self._commit(r, token, emit)
        self.active = [r for r in self.active if r.phase is not Phase.FINISHED]

    def _decode(self, reqs: list[RequestState], emit: Emit) -> None:
        """Reference path: one single-request forward per decoding request."""
        for r in reqs:
            token, r.cache = self.runner.forward(r.cache, [r.last_token])
            r.kv_len += 1
            self._count_decode_batch(1)
            self._commit(r, token, emit)

    def _count_decode_batch(self, size: int) -> None:
        self.counters["decode_batches"] += 1
        self.counters["decoded_tokens"] += size
        self.counters["max_decode_batch"] = max(self.counters["max_decode_batch"], size)

    def _commit(self, r: RequestState, token: int, emit: Emit) -> None:
        r.emitted.append(token)
        emit(r.request_id, token)  # immediately: token is host-ready
        self.counters["emitted"] += 1
        if r.remaining == 0:       # EOS is an ordinary token; only the budget ends a request
            r.phase = Phase.FINISHED
            r.release_cache()
            self.counters["finished"] += 1


class BatchedDecodeEngine(Engine):
    """M1: all decoding requests share one target forward per step.

    Admission, chunking and decode-before-prefill order are inherited unchanged.
    A batch of one uses the single-request path, identical to the baseline.
    """

    def _decode(self, reqs: list[RequestState], emit: Emit) -> None:
        if len(reqs) == 1:
            super()._decode(reqs, emit)
            return
        pending = self.runner.decode_batch([r.cache for r in reqs],
                                           [r.last_token for r in reqs],
                                           [r.kv_len for r in reqs])
        self._count_decode_batch(len(reqs))
        for r, token in zip(reqs, pending.tokens):   # admission order, all host-ready now
            self._commit(r, token, emit)
        # Cache bookkeeping after the commits. Finished requests already dropped
        # their cache, so only continuing requests receive the new column.
        keep = [r.phase is not Phase.FINISHED for r in reqs]
        self.runner.scatter(pending, keep)
        for r, k in zip(reqs, keep):
            if k:
                r.kv_len += 1


class BatchedPrefillEngine(BatchedDecodeEngine):
    """M2: M1 batched decode, then up to two prefill chunks in one forward.

    Order per step is unchanged: all decodes first (one batched forward), then
    the prefill phase. The scheduler picks prefilling requests in admission
    order (`batched_prefill`: up to two x 128 tokens, <= 256 useful tokens;
    M3 variants change only those limits).
    A single selected chunk uses the reference single-request path.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counters.update({"prefill_forwards": 0, "max_prefill_batch": 0,
                              "prefill_pad_tokens": 0, "prefill_kv_pad_tokens": 0})

    def _execute(self, plan: StepPlan, emit: Emit) -> None:
        if plan.decodes:
            self._decode(plan.decodes, emit)
        chunks = plan.prefills
        if len(chunks) == 1:
            self._prefill_single(chunks[0], emit)
        elif chunks:
            self._prefill_batched(chunks, emit)
        self.active = [r for r in self.active if r.phase is not Phase.FINISHED]

    def _count_prefill(self, chunks, pad: int, kv_pad: int) -> None:
        c = self.counters
        c["prefill_forwards"] += 1
        c["prefill_chunks"] += len(chunks)
        c["prefill_tokens"] += sum(ch.end - ch.start for ch in chunks)
        c["max_prefill_batch"] = max(c["max_prefill_batch"], len(chunks))
        c["prefill_pad_tokens"] += pad
        c["prefill_kv_pad_tokens"] += kv_pad

    def _prefill_single(self, chunk, emit: Emit) -> None:
        r = chunk.request
        token, r.cache = self.runner.forward(r.cache, r.prompt_ids[chunk.start:chunk.end])
        r.prefill_pos = r.kv_len = chunk.end
        self._count_prefill([chunk], 0, 0)
        if chunk.is_final:
            r.phase = Phase.DECODE
            self._commit(r, token, emit)

    def _prefill_batched(self, chunks, emit: Emit) -> None:
        reqs = [ch.request for ch in chunks]
        pieces = [ch.request.prompt_ids[ch.start:ch.end] for ch in chunks]
        kv_lens = [r.kv_len for r in reqs]
        pending = self.runner.prefill_batch([r.cache for r in reqs], pieces, kv_lens)
        t_max, p_max = max(map(len, pieces)), max(kv_lens)
        self._count_prefill(chunks, sum(t_max - len(x) for x in pieces),
                            sum(p_max - kv for kv in kv_lens))
        # Commit first tokens of completed prompts now, in admission order.
        for ch, token in zip(chunks, pending.tokens):
            r = ch.request
            r.prefill_pos = ch.end
            if ch.is_final:
                r.phase = Phase.DECODE
                self._commit(r, token, emit)
        keep = [r.phase is not Phase.FINISHED for r in reqs]
        caches = self.runner.scatter_prefill(pending, keep)
        for ch, r, k, cache in zip(chunks, reqs, keep, caches):
            if k:
                r.cache = cache
                r.kv_len = ch.end
