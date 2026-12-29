"""Real Transformers Qwen2 path (random tiny weights, float32). Skipped without transformers.

* Engine variants vs the independent reference (practice/reference.py) and a
  no-cache full-sequence recomputation.
* Batched decode on real DynamicCaches with different context lengths:
  logits and scattered K/V must match single-request decode numerically.
* Dynamic admission (staggered arrivals, > 8 requests) and completion inside a batch.
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ImportError:  # pragma: no cover
    Qwen2ForCausalLM = None

from practice.reference import reference_generate  # noqa: E402
from submission import make_engine  # noqa: E402
from two_clocks.runner import TargetRunner, cache_layers  # noqa: E402


def tiny_model(attn: str):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, attn_implementation=attn)
    return Qwen2ForCausalLM(cfg).eval()


def run_engine(engine, schedule, max_steps=5000):
    got = {}
    for i in range(max_steps):
        engine.step(schedule.get(i, []), lambda rid, t: got.setdefault(rid, []).append(t))
        if engine.idle and i >= max(schedule):
            return got
    raise AssertionError("did not finish")


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model("sdpa")
        cls.ctx = SimpleNamespace(target=cls.model, device="cpu", eos_id=0, max_active=8)

    def requests(self, seed, lengths):
        rng = random.Random(seed)
        return [{"request_id": f"r{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 14),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate(lengths)]

    def test_reference_matches_full_recompute(self):
        with torch.inference_mode():
            for r in self.requests(1, [1, 130, 256, 9, 300]):
                ref = reference_generate(self.model, r["prompt_ids"], r["output_tokens"], "cpu")
                hist = list(r["prompt_ids"])
                for _ in range(r["output_tokens"]):
                    logits = self.model(input_ids=torch.tensor([hist])).logits[0, -1]
                    hist.append(int(torch.argmax(logits)))
                self.assertEqual(ref, hist[len(r["prompt_ids"]):])

    def test_variants_match_reference_dynamic(self):
        reqs = self.requests(2, [1, 130, 256, 9, 300, 64, 129, 2, 17, 400, 5])  # 11 > max_active
        reqs[3]["output_tokens"] = 1                                             # finishes at prefill
        ref = {r["request_id"]: reference_generate(self.model, r["prompt_ids"],
                                                   r["output_tokens"], "cpu") for r in reqs}
        schedule = {0: reqs[:3], 2: reqs[3:6], 5: reqs[6:9], 30: reqs[9:]}
        for variant in ("baseline", "batched_decode", "batched_prefill"):
            engine = make_engine(self.ctx, variant)
            self.assertEqual(run_engine(engine, schedule), ref, variant)
            if variant != "baseline":
                c = engine.final_counters()
                self.assertGreater(c["max_decode_batch"], 1)
                self.assertLess(c["decode_batches"], c["decoded_tokens"])
        self.assertEqual(c["max_prefill_batch"], 2)
        self.assertGreater(c["prefill_pad_tokens"], 0)

    def test_batched_logits_and_cache_match_single(self):
        for attn in ("sdpa", "eager"):
            model = tiny_model(attn)
            runner = TargetRunner(model, "cpu")
            prompts = [[3] * 1, list(range(1, 140)), [7, 8, 9] * 50, list(range(200, 256))]
            caches_b, caches_s, last, lens = [], [], [], []
            for p in prompts:
                tok, c1 = runner.forward(None, p)
                _, c2 = runner.forward(None, p)          # identical copy for the single path
                caches_b.append(c1)
                caches_s.append(c2)
                last.append(tok)
                lens.append(len(p))
            for _ in range(3):                           # several steps: growing, ragged caches
                pending = runner.decode_batch(caches_b, last, lens)
                single_logits, single_tokens = [], []
                with torch.inference_mode():
                    for b, c in enumerate(caches_s):
                        out = model(input_ids=torch.tensor([[last[b]]]), past_key_values=c,
                                    use_cache=True)
                        single_logits.append(out.logits[0, -1])
                        single_tokens.append(int(torch.argmax(out.logits[0, -1])))
                torch.testing.assert_close(pending.logits, torch.stack(single_logits),
                                           atol=1e-4, rtol=1e-4, msg=attn)
                self.assertEqual(pending.tokens, single_tokens, attn)
                runner.scatter(pending, [True] * len(prompts))
                for cb, cs, n in zip(caches_b, caches_s, lens):
                    self.assertEqual(cb.get_seq_length(), n + 1)
                    for (kb, vb), (ks, vs) in zip(cache_layers(cb), cache_layers(cs)):
                        self.assertEqual(kb.shape, ks.shape)            # no padding kept
                        torch.testing.assert_close(kb, ks, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(vb, vs, atol=1e-5, rtol=1e-5)
                last = pending.tokens
                lens = [n + 1 for n in lens]

    def test_finished_request_left_out_of_scatter(self):
        runner = TargetRunner(self.model, "cpu")
        _, c1 = runner.forward(None, [1, 2, 3])
        _, c2 = runner.forward(None, list(range(50)))
        pending = runner.decode_batch([c1, c2], [4, 5], [3, 50])
        runner.scatter(pending, [False, True])
        self.assertEqual((c1.get_seq_length(), c2.get_seq_length()), (3, 51))


def prefix_cache(runner, tokens):
    """Cache after chunked (128) single-request prefill of `tokens`; None if empty."""
    cache = None
    for start in range(0, len(tokens), 128):
        _, cache = runner.forward(cache, tokens[start:start + 128])
    return cache


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwenBatchedPrefill(unittest.TestCase):
    # (already-prefilled prompt tokens, chunk length) per row
    CASES = [
        [(0, 128), (0, 5)],        # two fresh caches, ragged chunks
        [(128, 50), (0, 128)],     # cached + fresh
        [(256, 128), (128, 2)],    # both cached, ragged past and chunk
        [(0, 1), (384, 77)],       # one-token fresh chunk next to a long past
        [(130, 128), (7, 128)],    # non-aligned pasts, equal chunks (no input padding)
        [(64, 64), (0, 64)],       # chunk64 shapes
        [(192, 64), (64, 3)],      # chunk64, ragged
        [(256, 256), (0, 200)],    # chunk256 shapes
        [(512, 256), (256, 44)],   # chunk256 final chunks of 768- and 300-token prompts
    ]

    def test_ragged_prefill_matches_single(self):
        rng = random.Random(3)
        for attn in ("sdpa", "eager"):
            model = tiny_model(attn)
            runner = TargetRunner(model, "cpu")
            for case in self.CASES:
                prompts = [[rng.randrange(256) for _ in range(p + t + 20)] for p, t in case]
                batch_caches = [prefix_cache(runner, pr[:p]) for pr, (p, _) in zip(prompts, case)]
                single_caches = [prefix_cache(runner, pr[:p]) for pr, (p, _) in zip(prompts, case)]
                chunks = [pr[p:p + t] for pr, (p, t) in zip(prompts, case)]
                pending = runner.prefill_batch(batch_caches, chunks, [p for p, _ in case])
                new_caches = runner.scatter_prefill(pending, [True] * len(case))
                for b, ((p, t), chunk) in enumerate(zip(case, chunks)):
                    with torch.inference_mode():
                        out = model(input_ids=torch.tensor([chunk]), past_key_values=single_caches[b],
                                    use_cache=True)
                    msg = f"{attn} {case} row {b}"
                    torch.testing.assert_close(pending.logits[b], out.logits[0, -1],
                                               atol=1e-4, rtol=1e-4, msg=msg)
                    self.assertEqual(pending.tokens[b], int(torch.argmax(out.logits[0, -1])), msg)
                    self.assertEqual(new_caches[b].get_seq_length(), p + t, msg)
                    for (kb, vb), (ks, vs) in zip(cache_layers(new_caches[b]),
                                                  cache_layers(out.past_key_values)):
                        self.assertEqual(kb.shape, ks.shape, msg)          # no padding kept
                        torch.testing.assert_close(kb, ks, atol=1e-5, rtol=1e-5, msg=msg)
                        torch.testing.assert_close(vb, vs, atol=1e-5, rtol=1e-5, msg=msg)
                    if batch_caches[b] is not None:
                        self.assertIs(new_caches[b], batch_caches[b])       # same owner object

    def test_partial_prompts_continue_exactly(self):
        """Two long prompts advance 128 tokens per step side by side, with offset starts."""
        model, rng = self.__class__._model(), random.Random(4)
        ctx = SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)
        reqs = [{"request_id": f"L{i}", "arrival_ms": 0, "output_tokens": 6,
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([700, 333, 129, 768])]
        ref = {r["request_id"]: reference_generate(model, r["prompt_ids"], r["output_tokens"], "cpu")
               for r in reqs}
        engine = make_engine(ctx, "batched_prefill")
        self.assertEqual(run_engine(engine, {0: reqs[:1], 2: reqs[1:]}), ref)
        c = engine.final_counters()
        self.assertGreater(c["prefill_kv_pad_tokens"], 0)
        self.assertLess(c["prefill_forwards"], c["prefill_chunks"])

    def test_chunk_variants_match_same_chunk_reference(self):
        """chunk64/chunk256 against reference_generate run with their chunk size.

        (The official oracle stays at 128; on the T4 these variants are compared
        with it, and a different chunk grid may change FP16 rounding.)
        """
        model, rng = self.__class__._model(), random.Random(5)
        ctx = SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)
        reqs = [{"request_id": f"q{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 8),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([768, 300, 1, 64, 65, 257, 511, 130, 9, 640])]
        for variant, chunk in (("chunk64", 64), ("chunk256", 256)):
            ref = {r["request_id"]: reference_generate(model, r["prompt_ids"], r["output_tokens"],
                                                       "cpu", chunk=chunk) for r in reqs}
            engine = make_engine(ctx, variant)
            self.assertEqual(run_engine(engine, {0: reqs[:3], 2: reqs[3:7], 9: reqs[7:]}), ref, variant)
            c = engine.final_counters()
            self.assertEqual(c["max_prefill_batch"], 2, variant)
            self.assertEqual(engine.describe()["prefill_chunk"], chunk)

    def test_finished_rows_not_scattered(self):
        runner = TargetRunner(self.__class__._model(), "cpu")
        cached = prefix_cache(runner, list(range(1, 129)))
        pending = runner.prefill_batch([cached, None], [[5, 6, 7], [8] * 10], [128, 0])
        caches = runner.scatter_prefill(pending, [True, False])
        self.assertEqual(caches[0].get_seq_length(), 131)
        self.assertIsNone(caches[1])

    @staticmethod
    def _model():
        return tiny_model("sdpa")


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwenAdaptiveChunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model("sdpa")
        cls.ctx = SimpleNamespace(target=cls.model, device="cpu", eos_id=0, max_active=8)

    def test_exact_vs_unchanged_128_reference(self):
        rng = random.Random(6)
        reqs = [{"request_id": f"a{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 10),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([768, 300, 1, 129, 640, 255, 512, 37, 700, 9])]   # 10 > max_active
        ref = {r["request_id"]: reference_generate(self.model, r["prompt_ids"], r["output_tokens"], "cpu")
               for r in reqs}                                     # default chunk = 128
        engine = make_engine(self.ctx, "adaptive_chunk")
        self.assertEqual(run_engine(engine, {0: reqs[:2], 3: reqs[2:5], 8: reqs[5:]}), ref)
        c = engine.final_counters()
        self.assertEqual(set(c["adaptive_selected_chunk_hist"]), {"128", "256"})
        self.assertGreater(c["adaptive_chunk_transitions"], 0)

    def test_cache_after_transitions_matches_128_chunked(self):
        """Prompts whose prefill switches 256 -> 128 -> 256: caches equal a plain 128-chunk prefill."""
        rng = random.Random(7)
        runner = TargetRunner(self.model, "cpu")
        long_a = [rng.randrange(256) for _ in range(700)]
        long_b = [rng.randrange(256) for _ in range(650)]
        short = [rng.randrange(256) for _ in range(20)]
        reqs = [{"request_id": "A", "arrival_ms": 0, "prompt_ids": long_a, "output_tokens": 2},
                {"request_id": "S", "arrival_ms": 0, "prompt_ids": short, "output_tokens": 3},
                {"request_id": "B", "arrival_ms": 0, "prompt_ids": long_b, "output_tokens": 2}]
        engine = make_engine(self.ctx, "adaptive_chunk")
        captured, chunks_seen = {}, []
        schedule = {0: reqs[:2], 4: reqs[2:]}
        for i in range(500):
            engine.step(schedule.get(i, []), lambda rid, t: None)
            if engine.scheduler.last_decision is not None:
                chunks_seen.append(engine.scheduler.last_decision.shape.chunk)
            for r in engine.active:
                if r.phase.name == "DECODE" and r.request_id not in captured and len(r.emitted) == 1:
                    captured[r.request_id] = [(k.clone(), v.clone()) for k, v in cache_layers(r.cache)]
            if engine.idle and i > 4:
                break
        self.assertIn(256, chunks_seen)
        self.assertIn(128, chunks_seen)
        for rid, prompt in (("A", long_a), ("B", long_b)):
            ref_cache = prefix_cache(runner, prompt)
            for (k, v), (rk, rv) in zip(captured[rid], cache_layers(ref_cache)):
                self.assertEqual(k.shape, rk.shape, rid)
                torch.testing.assert_close(k, rk, atol=1e-4, rtol=1e-4, msg=rid)
                torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-4, msg=rid)


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwenDualClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model("sdpa")
        cls.ctx = SimpleNamespace(target=cls.model, device="cpu", eos_id=0, max_active=8)

    @staticmethod
    def engines(model):
        """dual_clock with the real clock/estimator, plus fixed-cost estimators that force
        64-only, 128-capped and 256-while-decoding chunk choices."""
        from tests.test_dual_clock import TableEstimator
        from two_clocks.dual_clock import DualClockConfig, DualClockEngine, DualClockScheduler
        from two_clocks.runner import TargetRunner as TR
        yield "default", make_engine(SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8),
                                     "dual_clock")
        for name, table in (("64", {64: 40, 128: 75, 256: 120, 512: 200}),
                            ("128", {64: 30, 128: 50, 256: 80, 512: 150}),
                            ("256", {64: 15, 128: 25, 256: 40, 512: 90}),
                            ("forced", {64: 80, 128: 120, 256: 200, 512: 400})):
            tick = [0.0]

            def clock(tick=tick):
                tick[0] += 1.0
                return tick[0]
            yield name, DualClockEngine(TR(model, "cpu"), DualClockScheduler(DualClockConfig()),
                                        max_active=8, clock=clock, estimator=TableEstimator(table))

    def test_exact_vs_unchanged_128_reference_dynamic(self):
        rng = random.Random(8)
        reqs = [{"request_id": f"d{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 12),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([768, 300, 1, 129, 640, 255, 512, 37, 700, 9, 64])]
        ref = {r["request_id"]: reference_generate(self.model, r["prompt_ids"], r["output_tokens"], "cpu")
               for r in reqs}                                      # default chunk = 128
        for name, engine in self.engines(self.model):
            got = run_engine(engine, {0: reqs[:2], 3: reqs[2:5], 8: reqs[5:]})
            self.assertEqual(got, ref, name)
            c = engine.final_counters()
            self.assertEqual(c["prefill_tokens"], sum(len(r["prompt_ids"]) for r in reqs), name)
            if name == "64":
                self.assertIn("64", c["dual_processed_chunk_hist"])
            if name == "256":
                self.assertGreater(c["dual_256_selected_while_decoding"], 0)
            if name == "forced":
                self.assertGreater(c["dual_forced_prefills"], 0)

    def test_caches_after_mixed_chunks_match_128_chunked(self):
        rng = random.Random(9)
        runner = TargetRunner(self.model, "cpu")
        prompts = {"A": [rng.randrange(256) for _ in range(700)],
                   "B": [rng.randrange(256) for _ in range(333)]}
        for name, engine in self.engines(self.model):
            reqs = [{"request_id": "S", "arrival_ms": 0, "prompt_ids": [3] * 9, "output_tokens": 30},
                    {"request_id": "A", "arrival_ms": 0, "prompt_ids": prompts["A"], "output_tokens": 2},
                    {"request_id": "B", "arrival_ms": 0, "prompt_ids": prompts["B"], "output_tokens": 2}]
            captured = {}
            schedule = {0: reqs[:1], 1: reqs[1:]}
            for i in range(1000):
                engine.step(schedule.get(i, []), lambda rid, t: None)
                for r in engine.active:
                    if r.request_id in prompts and r.phase.name == "DECODE" and r.request_id not in captured:
                        captured[r.request_id] = [(k.clone(), v.clone()) for k, v in cache_layers(r.cache)]
                if engine.idle and i > 1:
                    break
            for rid, prompt in prompts.items():
                for (k, v), (rk, rv) in zip(captured[rid], cache_layers(prefix_cache(runner, prompt))):
                    self.assertEqual(k.shape, rk.shape, (name, rid))
                    torch.testing.assert_close(k, rk, atol=1e-4, rtol=1e-4, msg=f"{name} {rid}")
                    torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-4, msg=f"{name} {rid}")


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwenBalancedDualClock(TestTinyQwenDualClock):
    """Same exactness and cache checks for dual_clock_balanced (M5.1)."""

    @staticmethod
    def engines(model):
        from tests.test_dual_clock import TableEstimator
        from two_clocks.balanced import BalancedDualClockConfig, BalancedDualClockEngine, BalancedDualClockScheduler
        from two_clocks.runner import TargetRunner as TR
        yield "b-default", make_engine(SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8),
                                       "dual_clock_balanced")
        for name, table in (("b-128", {128: 50, 256: 120, 512: 200}),
                            ("b-256", {128: 25, 256: 40, 512: 90}),
                            ("b-fallback", {128: 200, 256: 300, 512: 500})):
            tick = [0.0]

            def clock(tick=tick):
                tick[0] += 1.0
                return tick[0]
            yield name, BalancedDualClockEngine(TR(model, "cpu"), BalancedDualClockScheduler(BalancedDualClockConfig()),
                                                max_active=8, clock=clock, estimator=TableEstimator(table))

    def test_balanced_paths_exercised(self):
        rng = random.Random(10)
        reqs = [{"request_id": f"e{i}", "arrival_ms": 0, "output_tokens": rng.randint(2, 10),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([9, 700, 333, 600])]
        for name, engine in self.engines(self.model):
            run_engine(engine, {0: reqs[:1], 2: reqs[1:]})
            c = engine.final_counters()
            self.assertEqual(c["dual_prefill_deferrals"], 0, name)
            if name == "b-256":
                self.assertGreater(c["dual_256_selected_while_decoding"], 0)
            if name == "b-fallback":
                self.assertGreater(c["balanced_fallback_over_budget"], 0)


@unittest.skipIf(Qwen2ForCausalLM is None, "transformers not installed")
class TestTinyQwenSpeculative(unittest.TestCase):
    """M6 on real Qwen2 modules: target-only reference outputs and K/V contents after rejection."""

    @classmethod
    def setUpClass(cls):
        cls.target = tiny_model("sdpa")
        torch.manual_seed(1)
        cfg = Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048,
                          attn_implementation="sdpa")
        cls.unrelated = Qwen2ForCausalLM(cfg).eval()             # mismatching draft
        cls.noisy = tiny_model("sdpa")                           # target + noise: partial acceptance
        with torch.no_grad():
            g = torch.Generator().manual_seed(2)
            for p in cls.noisy.parameters():
                p.add_(torch.randn(p.shape, generator=g) * 0.02)

    def engine(self, draft, **cfg):
        from two_clocks.draft import DraftHandle
        from two_clocks.scheduler import FifoBatchedPrefillScheduler
        from two_clocks.spec_runner import SpecRunner
        from two_clocks.speculative import SpecConfig, SpeculativeEngine
        return SpeculativeEngine(SpecRunner(self.target, "cpu"),
                                 FifoBatchedPrefillScheduler(128, 2, 256), max_active=8,
                                 draft=DraftHandle(draft, {"model": "tiny"}), config=SpecConfig(**cfg))

    def test_exact_vs_reference_with_matching_and_mismatching_drafts(self):
        rng = random.Random(12)
        reqs = [{"request_id": f"s{i}", "arrival_ms": 0, "output_tokens": rng.randint(1, 20),
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]}
                for i, n in enumerate([300, 9, 1, 129, 640, 37, 256, 5, 700, 64, 2])]
        ref = {r["request_id"]: reference_generate(self.target, r["prompt_ids"], r["output_tokens"], "cpu")
               for r in reqs}
        for name, draft, cfg in (("same", self.target, {}), ("noisy", self.noisy, {}),
                                 ("unrelated", self.unrelated, {}),
                                 ("unrelated-k5", self.unrelated, {"max_draft_len": 5}),
                                 ("noisy-catchup", self.noisy, {"max_inline_catchup": 1, "catchup_chunk": 64})):
            engine = self.engine(draft, **cfg)
            got = run_engine(engine, {0: reqs[:3], 2: reqs[3:6], 6: reqs[6:]})
            self.assertEqual(got, ref, name)
            c = engine.final_counters()
            self.assertGreater(c["spec_proposed"], 0, name)
            if name == "same":
                self.assertEqual(c["spec_acceptance_fraction"], 1.0)
            else:
                self.assertGreater(c["spec_rejected"], 0, name)
            if name == "noisy":
                self.assertGreater(c["spec_accepted"], 0)

    def test_caches_after_rejection_match_fresh_prefill(self):
        rng = random.Random(13)
        reqs = [{"request_id": f"c{i}", "arrival_ms": 0, "output_tokens": 16,
                 "prompt_ids": [rng.randrange(256) for _ in range(n)]} for i, n in enumerate([200, 7, 70])]
        for draft in (self.noisy, self.unrelated):
            engine = self.engine(draft)
            t_runner, d_runner = TargetRunner(self.target, "cpu"), TargetRunner(draft, "cpu")
            checked = 0
            sched = {0: reqs}
            for i in range(200):
                engine.step(sched.get(i, []), lambda rid, t: None)
                for r in engine.active:
                    if r.phase.name != "DECODE":
                        continue
                    ctx = r.prompt_ids + r.emitted
                    self.assertEqual(r.cache.get_seq_length(), len(ctx) - 1)
                    for (k, v), (rk, rv) in zip(cache_layers(r.cache), cache_layers(prefix_cache(t_runner, ctx[:-1]))):
                        torch.testing.assert_close(k, rk, atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-4)
                    st = engine._drafts.get(r.seq)
                    if st is not None and st.length:
                        self.assertEqual(st.cache.get_seq_length(), st.length)
                        for (k, v), (rk, rv) in zip(cache_layers(st.cache),
                                                    cache_layers(prefix_cache(d_runner, ctx[:st.length]))):
                            torch.testing.assert_close(k, rk, atol=1e-4, rtol=1e-4)
                            torch.testing.assert_close(v, rv, atol=1e-4, rtol=1e-4)
                        checked += 1
                if engine.idle:
                    break
            self.assertGreater(checked, 0)
            self.assertGreater(engine.final_counters()["spec_rejected"], 0)


if __name__ == "__main__":
    unittest.main()
