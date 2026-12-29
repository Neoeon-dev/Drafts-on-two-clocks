"""M6 exact greedy speculative decoding: acceptance, rejection, caches, budget. CPU only, deterministic.

The target is FakeCausalLM (next token = hash of the whole visible history; it
asserts on bad masks, positions, padding and layer mix-ups). The draft is the
same rule, except that it proposes a wrong token after chosen history lengths,
so acceptance patterns are forced exactly.
"""
from __future__ import annotations

import ast
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import two_clocks.draft as draft_mod  # noqa: E402
from practice.replay import replay  # noqa: E402
from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, FakeClock, context  # noqa: E402
from tests.test_engine import collect, mixed_workload, req, run_steps  # noqa: E402
from two_clocks.draft import DraftHandle, VocabMismatch, check_vocab_compatible  # noqa: E402
from two_clocks.request import Phase, RequestState  # noqa: E402
from two_clocks.scheduler import FifoBatchedPrefillScheduler  # noqa: E402
from two_clocks.spec_runner import SpecRunner  # noqa: E402
from two_clocks.speculative import (RoundRobinAllocator, SpecConfig, SpeculativeEngine,  # noqa: E402
                                    accepted_prefix, extra_capacity, proposal_cap)


class ScriptedDraft(FakeCausalLM):
    """Target rule, but after a visible history whose length is in `wrong_at` it proposes
    (target + 1) % vocab. `wrong` may also be a callable(history_len) -> bool."""

    def __init__(self, wrong_at=(), **kw):
        super().__init__(**kw)
        self.wrong = wrong_at if callable(wrong_at) else (lambda n, s=frozenset(wrong_at): n in s)

    def __call__(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, **kw):
        out = super().__call__(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               past_key_values=past_key_values, **kw)
        bsz, seq = input_ids.shape
        total = out.past_key_values.get_seq_length()
        past = total - seq
        mask = attention_mask if attention_mask is not None else torch.ones(bsz, total, dtype=torch.long)
        for b in range(bsz):
            valid = mask[b].tolist()
            n = sum(valid[:past])
            for i in range(seq):
                if valid[past + i]:
                    n += 1
                    if self.wrong(n):
                        t = int(torch.argmax(out.logits[b, i]))
                        out.logits[b, i].zero_()
                        out.logits[b, i, (t + 1) % self.vocab] = 1.0
        return out


def spec_engine(target=None, draft=None, config=None, max_active=8):
    target = target or FakeCausalLM()
    draft = draft if draft is not None else ScriptedDraft()
    sched = FifoBatchedPrefillScheduler(128, max_prefill_requests=2, max_prefill_tokens=256)
    return SpeculativeEngine(SpecRunner(target, "cpu"), sched, max_active=max_active,
                             draft=DraftHandle(draft, {"model": "fake-draft"}), config=config)


def committed(r: RequestState) -> list[int]:
    return r.prompt_ids + r.emitted


def cache_tokens(cache) -> list[int]:
    """FakeCausalLM caches encode token + 1 in layer 0, head 0 keys."""
    return [int(x) - 1 for x in cache.layers[0].keys[0, 0, :, 0].tolist()]


class CacheChecker:
    """Per-step check of the token/KV invariants for every active request."""

    def __init__(self, test):
        self.test = test

    def __call__(self, e):
        t = self.test
        for r in e.active:
            if r.phase is Phase.DECODE:
                ctx = committed(r)
                t.assertEqual(r.kv_len, len(ctx) - 1)
                t.assertEqual(r.cache.get_seq_length(), r.kv_len)
                t.assertEqual(cache_tokens(r.cache), ctx[:-1])           # target holds C[:-1]
                st = e._drafts.get(r.seq)
                if st is not None and st.length:
                    t.assertLessEqual(st.length, len(ctx) - 1)
                    t.assertEqual(st.cache.get_seq_length(), st.length)
                    t.assertEqual(cache_tokens(st.cache), ctx[:st.length])   # draft holds C[:d]
            elif r.phase is Phase.PREFILL and r.cache is not None:
                t.assertEqual(r.cache.get_seq_length(), r.prefill_pos)
        t.assertLessEqual(len(e.active), 8)


def truth(reqs):
    m = FakeCausalLM()
    return {r["request_id"]: m.generate_alone(r["prompt_ids"], r["output_tokens"]) for r in reqs}


PROMPT = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]          # 10 tokens; first output after history 10


class TestAcceptance(unittest.TestCase):
    """One request, K = 3. Step 0 prefills (first token); step 1 is the first speculative step:
    proposals follow histories of 11, 12 and 13 tokens."""

    def first_spec_step(self, wrong_at, out=12):
        e = spec_engine(draft=ScriptedDraft(wrong_at))
        log = run_steps(e, {0: [req("a", PROMPT, out)]}, on_step=CacheChecker(self))
        self.assertEqual(collect(log)["a"], FakeCausalLM().generate_alone(PROMPT, out))
        return e, log

    def test_1_5_all_accepted_plus_bonus(self):
        e, log = self.first_spec_step(())
        self.assertEqual(len(log[1]), 4)                     # y1..y3 + target bonus token
        c = e.final_counters()
        self.assertEqual(c["spec_rejected"], 0)
        self.assertEqual(c["spec_acceptance_fraction"], 1.0)

    def test_2_first_proposal_rejected(self):
        e, log = self.first_spec_step({11})
        self.assertEqual(len(log[1]), 1)                     # only the target's correction
        self.assertEqual(e.accepted_hist.get("0"), 1)

    def test_3_middle_proposal_rejected(self):
        e, log = self.first_spec_step({12})
        self.assertEqual(len(log[1]), 2)                     # y1 + correction

    def test_4_final_proposal_rejected(self):
        e, log = self.first_spec_step({13})
        self.assertEqual(len(log[1]), 3)                     # y1, y2 + correction
        c = e.final_counters()
        self.assertGreaterEqual(c["spec_rejected"], 1)

    def test_discarded_suffix_counted(self):
        e, _ = self.first_spec_step({11})
        c = e.final_counters()
        self.assertGreaterEqual(c["spec_discarded_suffix"], 2)   # y2, y3 after the first mismatch
        self.assertEqual(c["spec_rejected"], c["spec_proposed"] - c["spec_accepted"])

    def test_6_remaining_budget_one_uses_ordinary_decode(self):
        e = spec_engine()
        run_steps(e, {0: [req("a", PROMPT, 2)]})
        c = e.final_counters()
        self.assertEqual((c["spec_proposed"], c["spec_ordinary_decode_steps"]), (0, 1))
        self.assertEqual(e.draft_runner.forwards, 0)

    def test_7_partial_budget_near_completion(self):
        e = spec_engine()
        log = run_steps(e, {0: [req("a", PROMPT, 3)]})
        self.assertEqual(e.proposal_hist, {"1": 1})          # remaining 2 -> one proposal
        self.assertEqual([len(s) for s in log], [1, 2])
        self.assertEqual(collect(log)["a"], FakeCausalLM().generate_alone(PROMPT, 3))

    def test_8_9_target_and_draft_rollback(self):
        for wrong, a in (({11}, 0), ({12}, 1), ({13}, 2), ((), 3)):
            e = spec_engine(draft=ScriptedDraft(wrong))
            e.step([req("a", PROMPT, 20)], lambda *x: None)
            e.step([], lambda *x: None)
            r = e.active[0]
            self.assertEqual(len(r.emitted), 1 + a + 1)
            self.assertEqual(cache_tokens(r.cache), committed(r)[:-1])
            st = e._drafts[r.seq]
            # Draft caught up to C_old[:-1] (10 tokens), fed x, kept min(a, K - 1) proposals.
            self.assertEqual(st.length, 10 + 1 + min(a, 2))
            self.assertEqual(cache_tokens(st.cache), committed(r)[:st.length])
            self.assertEqual(len(committed(r)) - st.length, 1 if a < 3 else 2)

    def test_draft_catch_up_only_from_committed_context(self):
        e = spec_engine(config=SpecConfig(max_inline_catchup=1, catchup_chunk=4))
        run_steps(e, {0: [req("a", list(range(1, 40)), 6)]}, on_step=CacheChecker(self))
        c = e.final_counters()
        self.assertEqual(c["spec_draft_prefill_forwards"], 10)  # 39 prompt + 1 output - 1 = 39 tokens / 4
        self.assertEqual(c["spec_catchup_tokens"], 39)


class TestBatching(unittest.TestCase):
    def test_10_alternating_speculation_and_ordinary_decode(self):
        cfg = SpecConfig(global_emit_budget=3)
        e = spec_engine(draft=ScriptedDraft(lambda n: n % 3 == 0), config=cfg)
        reqs = [req("A", [5] * 7, 30), req("B", [6] * 12, 30), req("C", [7] * 300, 4)]
        log = run_steps(e, {0: reqs[:2], 6: reqs[2:]}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        c = e.final_counters()
        self.assertGreater(c["spec_verify_forwards"], 0)
        self.assertGreater(c["spec_fallback_budget"], 0)       # C's final chunk reserved the extra token
        self.assertGreater(c["spec_verify_ordinary_rows"], 0)  # k = 0 rows inside verification
        self.assertGreater(c["spec_ordinary_decode_steps"], 0)

    def test_11_variable_proposal_lengths_in_one_batch(self):
        e = spec_engine()
        reqs = [req("X", [1] * 5, 3), req("Y", [2] * 9, 20)]
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        self.assertEqual(e.spec_batch_hist.get("2"), 1)
        self.assertIn("1", e.proposal_hist)                    # X: remaining 2 -> k = 1
        self.assertIn("3", e.proposal_hist)                    # Y: k = K

    def test_12_variable_contexts_and_padding(self):
        for seed in range(3):
            reqs = mixed_workload(seed + 7)
            draft = ScriptedDraft(lambda n, s=seed: (n * 7 + s) % 4 == 0)
            e = spec_engine(draft=draft)
            sched = {0: reqs[:3], 3: reqs[3:8], 9: reqs[8:12], 20: reqs[12:]}
            log = run_steps(e, sched, on_step=CacheChecker(self))
            self.assertEqual(collect(log), truth(reqs))
            self.assertGreater(e.final_counters()["spec_rejected"], 0)

    def test_13_global_emission_limit(self):
        for budget in (8, 5):
            e = spec_engine(draft=ScriptedDraft(lambda n: n % 5 == 0), config=SpecConfig(global_emit_budget=budget))
            reqs = mixed_workload(11)
            log = run_steps(e, {0: reqs[:6], 2: reqs[6:]}, on_step=CacheChecker(self))
            self.assertEqual(collect(log), truth(reqs))
            self.assertGreater(e.final_counters()["spec_verify_forwards"], 0)
            for step in log:
                self.assertLessEqual(len(step), 8)                  # global mode: never more than 8 per step
                names = [r for r, _ in step]
                if len(step) > budget:
                    # Only reserved tokens (one per request) can exceed a budget below 8:
                    # speculation never adds tokens beyond the budget.
                    self.assertEqual(len(names), len(set(names)))

    def test_14_global_mode_first_token_reservation(self):
        # Optional global-budget mode (off by default) still reserves first tokens.
        self.assertEqual(extra_capacity(8, 4, 2), 2)
        e = spec_engine(config=SpecConfig(global_emit_budget=8))
        seen = []
        real = e.allocator.allocate
        e.allocator.allocate = lambda elig, extra: (seen.append((len(elig), extra)), real(elig, extra))[1]
        reqs = [req(f"s{i}", [i + 1] * 5, 30) for i in range(4)] + [req("n0", [9] * 5, 5), req("n1", [8] * 6, 5)]
        log = run_steps(e, {0: reqs[:4], 3: reqs[4:]}, on_step=CacheChecker(self))
        # Step 3: four decoding requests and two final prefill chunks -> 2 extra tokens.
        self.assertIn((4, 2), seen)
        self.assertLessEqual(len(log[3]), 8)
        self.assertEqual(collect(log), truth(reqs))

    def test_15_global_mode_eight_decoding_requests_leave_no_extra_capacity(self):
        e = spec_engine(config=SpecConfig(global_emit_budget=8))
        reqs = [req(f"r{i}", [i + 1] * (3 + i), 12) for i in range(8)]
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        c = e.final_counters()
        self.assertGreater(c["spec_fallback_budget"], 0)
        self.assertTrue(all(len(s) <= 8 for s in log))

    def test_17_max_active(self):
        e = spec_engine()
        reqs = mixed_workload(3)
        self.assertGreater(len(reqs), 8)
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))

    def test_replay_contract_and_exactness(self):
        clock = FakeClock()
        e = spec_engine(target=FakeCausalLM(clock=clock, ms_per_token=0.05),
                        draft=ScriptedDraft(lambda n: n % 4 == 1, clock=clock, ms_per_token=0.01))
        rng = random.Random(2)
        fixture = [{"request_id": f"x{i}", "arrival_ms": rng.choice([0, 0, 3, 40, 41]),
                    "prompt_ids": [rng.randrange(1, 64) for _ in range(rng.randint(1, 768))],
                    "output_tokens": rng.randint(1, 64)} for i in range(14)]
        res = replay(e, fixture, pressure=False, clock=clock, sleep=clock.sleep)   # checks callbacks
        m = FakeCausalLM()
        for r in fixture:
            self.assertEqual(res["token_ids"][r["request_id"]], m.generate_alone(r["prompt_ids"], r["output_tokens"]))


def per_request_counts(step):
    counts = {}
    for rid, _ in step:
        counts[rid] = counts.get(rid, 0) + 1
    return counts


class TestPerRequestBudget(unittest.TestCase):
    """Default mode: only the judge's limit of 8 commits per request per step applies."""

    def test_default_has_no_global_budget(self):
        self.assertIsNone(SpecConfig().global_emit_budget)
        self.assertEqual(SpecConfig().max_draft_len, 3)
        self.assertEqual(proposal_cap(3, 20), 3)
        self.assertEqual(proposal_cap(3, 3), 2)
        self.assertEqual(proposal_cap(3, 1), 0)
        self.assertEqual(proposal_cap(7, 64), 7)
        self.assertEqual(proposal_cap(50, 64), 7)          # 7 proposals + 1 target token = 8

    def test_eight_decoding_requests_all_speculate_32_tokens_in_one_step(self):
        e = spec_engine()                                  # perfect draft
        reqs = [req(f"r{i}", [i + 1] * (3 + i), 20) for i in range(8)]
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        self.assertEqual(e.spec_batch_hist.get("8", 0) > 0, True)     # all 8 in one verification
        full = [s for s in log if len(s) == 32]
        self.assertTrue(full, [len(s) for s in log])                  # 8 requests x (3 + bonus)
        for step in full:
            self.assertEqual(set(per_request_counts(step).values()), {4})
        self.assertEqual(e.final_counters()["spec_fallback_budget"], 0)

    def test_per_request_limit_for_every_supported_k(self):
        for k in range(1, 8):
            e = spec_engine(config=SpecConfig(max_draft_len=k))
            reqs = mixed_workload(4 + k)
            log = run_steps(e, {0: reqs[:8], 3: reqs[8:]}, on_step=CacheChecker(self))
            self.assertEqual(collect(log), truth(reqs), k)
            peak = max(max(per_request_counts(s).values()) for s in log if s)
            self.assertLessEqual(peak, min(8, k + 1), k)
            self.assertEqual(peak, k + 1, k)                  # perfect draft reaches the cap

    def test_final_prefills_do_not_reduce_speculation(self):
        e = spec_engine()
        reqs = [req(f"s{i}", [i + 1] * 5, 30) for i in range(4)] + [req("n0", [9] * 5, 5), req("n1", [8] * 6, 5)]
        log = run_steps(e, {0: reqs[:4], 3: reqs[4:]}, on_step=CacheChecker(self))
        counts = per_request_counts(log[3])
        self.assertEqual((counts["n0"], counts["n1"]), (1, 1))            # first tokens
        self.assertEqual([counts[f"s{i}"] for i in range(4)], [4, 4, 4, 4])  # full K for every decoder
        self.assertEqual(collect(log), truth(reqs))

    def test_short_output_budgets(self):
        e = spec_engine()
        reqs = [req("one", [1] * 4, 1), req("two", [2] * 4, 2), req("three", [3] * 4, 3),
                req("four", [6] * 4, 4), req("five", [4] * 4, 5), req("long", [5] * 4, 30)]
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        for step in log:
            for rid, n in per_request_counts(step).items():
                self.assertLessEqual(n, 4)
        c = e.final_counters()
        # remaining = 1: an ordinary row inside a verification, or an ordinary decode step
        self.assertGreater(c["spec_verify_ordinary_rows"] + c["spec_ordinary_decode_steps"], 0)
        self.assertIn("1", e.proposal_hist)                               # "three": 2 left -> k = 1
        self.assertIn("2", e.proposal_hist)                               # "four": 3 left -> k = 2

    def test_rejection_and_rollback_with_eight_speculating_rows(self):
        e = spec_engine(draft=ScriptedDraft(lambda n: n % 3 == 0))
        reqs = [req(f"r{i}", [i + 2] * (5 + 13 * i), 24) for i in range(8)]
        log = run_steps(e, {0: reqs}, on_step=CacheChecker(self))
        self.assertEqual(collect(log), truth(reqs))
        c = e.final_counters()
        self.assertGreater(c["spec_rejected"], 0)
        self.assertGreater(c["spec_accepted"], 0)
        self.assertIn("8", e.spec_batch_hist)
        for step in log:
            self.assertTrue(all(n <= 4 for n in per_request_counts(step).values()))

    def test_replay_contract_with_32_token_steps(self):
        clock = FakeClock()
        e = spec_engine(target=FakeCausalLM(clock=clock, ms_per_token=0.05),
                        draft=ScriptedDraft(clock=clock, ms_per_token=0.01))
        fixture = [{"request_id": f"p{i}", "arrival_ms": 0, "prompt_ids": [i + 1] * (4 + i),
                    "output_tokens": 40} for i in range(8)]
        res = replay(e, fixture, pressure=False, clock=clock, sleep=clock.sleep)   # per-request check
        self.assertEqual(res["token_ids"], truth(fixture))


class TestAllocator(unittest.TestCase):
    def reqs(self, n):
        return [RequestState(f"r{i}", 0.0, [1], 10, seq=i, admit_seq=i) for i in range(n)]

    def test_16_fair_round_robin(self):
        rs = self.reqs(4)
        alloc = RoundRobinAllocator()
        got = [alloc.allocate([(r, 3) for r in rs], 2) for _ in range(4)]
        self.assertEqual(got, [{0: 1, 1: 1}, {2: 1, 3: 1}, {0: 1, 1: 1}, {2: 1, 3: 1}])
        served = {}
        alloc = RoundRobinAllocator()
        for _ in range(12):
            for s, n in alloc.allocate([(r, 3) for r in rs], 3).items():
                served[s] = served.get(s, 0) + n
        self.assertEqual(set(served.values()), {9})

    def test_caps_respected_and_spread(self):
        rs = self.reqs(3)
        alloc = RoundRobinAllocator()
        self.assertEqual(alloc.allocate([(rs[0], 1), (rs[1], 3), (rs[2], 0)], 6), {0: 1, 1: 3})
        self.assertEqual(alloc.allocate([(rs[0], 3)], 0), {})

    def test_accepted_prefix(self):
        self.assertEqual(accepted_prefix([1, 2, 3], [1, 2, 3, 4]), 3)
        self.assertEqual(accepted_prefix([1, 2, 3], [9, 2, 3, 4]), 0)
        self.assertEqual(accepted_prefix([1, 2, 3], [1, 9, 3, 4]), 1)
        self.assertEqual(accepted_prefix([], [5]), 0)


class TieLM(FakeCausalLM):
    """Logits with ties: ids 3 and 7 share the maximum at every position."""

    def __call__(self, input_ids, **kw):
        out = super().__call__(input_ids, **kw)
        out.logits.zero_()
        out.logits[..., 3] = 2.0
        out.logits[..., 7] = 2.0
        return out


class TestTokens(unittest.TestCase):
    def test_18_eos_is_ordinary_and_ties_take_lowest_id(self):
        reqs = mixed_workload(2)
        e = spec_engine()
        log = run_steps(e, {0: reqs})
        out = collect(log)
        self.assertEqual(out, truth(reqs))
        self.assertTrue(any(0 in toks[:-1] for toks in out.values()))     # EOS mid-stream continues
        self.assertTrue(all(len(out[r["request_id"]]) == r["output_tokens"] for r in reqs))
        # Ties: verification and proposals both take the lowest maximal id.
        e = spec_engine(target=TieLM(), draft=TieLM())
        log = run_steps(e, {0: [req("t", [1] * 4, 8)]})
        self.assertEqual(collect(log)["t"], [3] * 8)
        self.assertEqual(e.final_counters()["spec_acceptance_fraction"], 1.0)

    def test_19_caches_released_on_completion(self):
        e = spec_engine()
        states = []
        reqs = [req("a", [1] * 9, 7), req("b", [2] * 20, 3)]

        def keep(engine):
            states.extend(r for r in engine.active if r not in states)
        run_steps(e, {0: reqs}, on_step=keep)
        self.assertTrue(states)
        for r in states:
            self.assertIs(r.cache, None)
        self.assertEqual(e._drafts, {})


def fake_loader(target_model_draft=None):
    def load(context):
        return DraftHandle(target_model_draft or ScriptedDraft(lambda n: n % 3 == 0), {"model": "fake"})
    return load


class TestLifecycle(unittest.TestCase):
    def test_20_fresh_state_between_trials_weights_reused(self):
        before = draft_mod.loads
        with draft_mod.use_loader(fake_loader()):
            ctx = context(FakeCausalLM())
            e1 = make_engine(ctx, "speculative_decode")
            run_steps(e1, {0: mixed_workload(1)[:4]})
            e2 = make_engine(ctx, "speculative_decode")
            self.assertEqual(draft_mod.loads - before, 1)               # loaded once
            self.assertIs(e2.draft.model, e1.draft.model)              # immutable weights shared
            self.assertIsNot(e2.allocator, e1.allocator)
            self.assertEqual(e2._drafts, {})
            self.assertTrue(all(v == 0 for v in e2.counters.values()))
            self.assertEqual(e2.draft_runner.forwards, 0)
            self.assertGreater(e1.draft_runner.forwards, 0)

    def test_21_other_variants_never_load_a_draft(self):
        def refuse(context):
            raise AssertionError("draft loaded")
        with draft_mod.use_loader(refuse):
            from two_clocks.variants import VARIANTS, describe_variant, uses_draft
            for v in VARIANTS:
                if uses_draft(v):
                    describe_variant(v)                                  # describe never loads
                    continue
                e = make_engine(context(FakeCausalLM()), v)
                run_steps(e, {0: mixed_workload(1)[:3]})
                self.assertFalse(any(k.startswith("spec_") for k in e.final_counters()), v)
            self.assertEqual(sorted(v for v in VARIANTS if uses_draft(v)), ["speculative_decode"])

    def test_22_existing_variant_configs_unchanged(self):
        expect = {"baseline": ("Engine", 128, 1, 128), "batched_decode": ("BatchedDecodeEngine", 128, 1, 128),
                  "batched_prefill": ("BatchedPrefillEngine", 128, 2, 256),
                  "chunk64": ("BatchedPrefillEngine", 64, 2, 128), "chunk256": ("BatchedPrefillEngine", 256, 2, 512),
                  "optimized": ("Engine", 128, 1, 128), "ablation": ("Engine", 128, 1, 128)}
        for v, (eng, chunk, reqs_, tokens) in expect.items():
            d = make_engine(context(FakeCausalLM()), v).describe()
            self.assertEqual((d["engine"], d["prefill_chunk"], d["max_prefill_requests"], d["max_prefill_tokens"]),
                             (eng, chunk, reqs_, tokens), v)
        with draft_mod.use_loader(fake_loader()):
            d = make_engine(context(FakeCausalLM()), "speculative_decode").describe()
        self.assertEqual((d["prefill_chunk"], d["max_prefill_requests"], d["max_prefill_tokens"]), (128, 2, 256))
        self.assertEqual(d["speculation"]["max_draft_len"], 3)
        self.assertEqual(d["draft"]["revision"], "060db6499f32faf8b98477b0a26969ef7d8b9987")

    def test_23_reference_oracle_independent(self):
        src = (ROOT / "practice" / "reference.py").read_text(encoding="utf-8")
        mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(any(m and ("two_clocks" in m or "draft" in m) for m in mods))
        self.assertNotIn("draft", src.lower())
        policy = (ROOT / "two_clocks" / "speculative.py").read_text(encoding="utf-8")
        self.assertNotIn("reference", policy.lower().replace("references", ""))
        self.assertNotIn("request_id", {n.attr for n in ast.walk(ast.parse(policy)) if isinstance(n, ast.Attribute)})

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SpecConfig(max_draft_len=8)
        with self.assertRaises(ValueError):
            SpecConfig(global_emit_budget=0)
        e = spec_engine(config=SpecConfig(enabled=False))
        reqs = mixed_workload(1)[:4]
        self.assertEqual(collect(run_steps(e, {0: reqs})), truth(reqs))
        self.assertEqual(e.draft_runner.forwards, 0)


class FakeTok:
    def __init__(self, vocab, special=(0,), eos=0):
        self._v = dict(vocab)
        self.all_special_ids = list(special)
        self.eos_token_id, self.pad_token_id, self.bos_token_id = eos, None, None

    def get_vocab(self):
        return dict(self._v)


class TestVocabCheck(unittest.TestCase):
    def test_token_maps_compared_not_just_sizes(self):
        v = {"a": 0, "b": 1, "c": 2}
        info = check_vocab_compatible(FakeTok(v), FakeTok(v), 4, 4)
        self.assertEqual(info["tokens"], 3)
        with self.assertRaises(VocabMismatch):                    # same size, different mapping
            check_vocab_compatible(FakeTok(v), FakeTok({"a": 0, "b": 2, "c": 1}), 4, 4)
        with self.assertRaises(VocabMismatch):
            check_vocab_compatible(FakeTok(v), FakeTok(v, special=(1,)), 4, 4)
        with self.assertRaises(VocabMismatch):
            check_vocab_compatible(FakeTok(v), FakeTok(v), 4, 2)

    def test_loader_uses_pinned_revision_and_target_dtype(self):
        calls = {}

        class FakeModelCls:
            @staticmethod
            def from_pretrained(src, **kw):
                calls["model"] = (src, kw)
                m = torch.nn.Linear(1, 1)
                m.config = SimpleNamespace(vocab_size=4)
                return m

        class FakeTokCls:
            @staticmethod
            def from_pretrained(src, **kw):
                calls.setdefault("tok", []).append((src, kw))
                return FakeTok({"a": 0, "b": 1})
        target = torch.nn.Linear(1, 1).half()
        target.config = SimpleNamespace(vocab_size=4, _name_or_path="Qwen/Qwen2.5-1.5B")
        fake_tf = SimpleNamespace(AutoTokenizer=FakeTokCls, Qwen2ForCausalLM=FakeModelCls)
        with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
            h = draft_mod.load_pretrained(SimpleNamespace(target=target, device="cpu"))
        src, kw = calls["model"]
        self.assertEqual((src, kw["revision"], kw["dtype"], kw["attn_implementation"]),
                         ("Qwen/Qwen2.5-0.5B", draft_mod.DRAFT_REVISION, torch.float16, "sdpa"))
        self.assertEqual(calls["tok"][0], ("Qwen/Qwen2.5-1.5B", {"revision": draft_mod.TARGET_REVISION}))
        self.assertEqual(calls["tok"][1], ("Qwen/Qwen2.5-0.5B", {"revision": draft_mod.DRAFT_REVISION}))
        self.assertEqual(h.identity["dtype"], "float16")
        self.assertFalse(h.model.training)
        self.assertFalse(any(p.requires_grad for p in h.model.parameters()))


if __name__ == "__main__":
    unittest.main()
