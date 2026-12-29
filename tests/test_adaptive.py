"""M4 adaptive chunked prefill: policy, scheduler, engine, counters. CPU only."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, context  # noqa: E402
from tests.test_engine import collect, mixed_workload, req, run_steps  # noqa: E402
from two_clocks.adaptive import (AdaptiveChunkEngine, AdaptiveChunkScheduler,  # noqa: E402
                                 DecodeAwareChunkPolicy, PrefillShape)
from two_clocks.request import Phase, RequestState  # noqa: E402
from two_clocks.runner import TargetRunner  # noqa: E402


def state(i, n, phase, pos=0, emitted=0):
    r = RequestState(f"r{i}", 0.0, [1] * n, 8, seq=i, phase=phase, admit_seq=i)
    r.prefill_pos = r.kv_len = pos
    r.emitted = [5] * emitted
    return r


def truth_for(reqs):
    m = FakeCausalLM()
    return {r["request_id"]: m.generate_alone(r["prompt_ids"], r["output_tokens"]) for r in reqs}


class TestPolicy(unittest.TestCase):
    def test_default_selection(self):
        p = DecodeAwareChunkPolicy()
        self.assertEqual(p.select([state(0, 500, Phase.PREFILL)]), PrefillShape(256, 2, 512))
        self.assertEqual(p.select([state(0, 500, Phase.PREFILL), state(1, 9, Phase.DECODE, 9, 1)]),
                         PrefillShape(128, 2, 256))
        self.assertEqual(p.select([]), PrefillShape(256, 2, 512))

    def test_configurable_and_validated(self):
        p = DecodeAwareChunkPolicy(idle_chunk=128, busy_chunk=64)
        self.assertEqual(p.select([state(0, 9, Phase.DECODE, 9, 1)]), PrefillShape(64, 2, 128))
        with self.assertRaises(ValueError):
            DecodeAwareChunkPolicy(idle_chunk=512)
        with self.assertRaises(ValueError):
            PrefillShape(0, 2, 2)

    def test_default_never_selects_64(self):
        p = DecodeAwareChunkPolicy()
        self.assertIn(64, p.allowed_chunks)
        self.assertNotIn(64, (p.idle_chunk, p.busy_chunk))


class TestScheduler(unittest.TestCase):
    def test_no_decoding_requests_uses_256(self):
        sch = AdaptiveChunkScheduler(DecodeAwareChunkPolicy())
        plan = sch.plan([state(0, 700, Phase.PREFILL), state(1, 300, Phase.PREFILL, pos=256),
                         state(2, 50, Phase.PREFILL)])
        self.assertEqual(plan.decodes, [])
        self.assertEqual([(c.request.request_id, c.start, c.end) for c in plan.prefills],
                         [("r0", 0, 256), ("r1", 256, 300)])
        self.assertEqual((sch.last_decision.shape.chunk, sch.last_decision.decoding,
                          sch.last_decision.prefilling), (256, 0, 3))

    def test_decoding_requests_use_128(self):
        sch = AdaptiveChunkScheduler(DecodeAwareChunkPolicy())
        for n_dec in (1, 3):
            active = [state(10 + i, 5, Phase.DECODE, 5, 1) for i in range(n_dec)]
            active += [state(0, 700, Phase.PREFILL, pos=256), state(1, 90, Phase.PREFILL)]
            plan = sch.plan(active)
            self.assertEqual(len(plan.decodes), n_dec)
            self.assertEqual([(c.start, c.end) for c in plan.prefills], [(256, 384), (0, 90)])
            self.assertEqual(sch.last_decision.shape, PrefillShape(128, 2, 256))

    def test_uses_live_state_each_iteration(self):
        sch = AdaptiveChunkScheduler(DecodeAwareChunkPolicy())
        a, b = state(0, 600, Phase.PREFILL), state(1, 10, Phase.DECODE, 10, 1)
        self.assertEqual(sch.plan([a, b]).prefills[0].end, 128)
        b.phase = Phase.FINISHED                      # stream left: back to idle
        self.assertEqual(sch.plan([a]).prefills[0].end, 256)


class TestEngine(unittest.TestCase):
    def test_transition_256_to_128_mid_prompt(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "adaptive_chunk")
        long, short = req("L", [1] * 700, 3), req("S", [2] * 40, 4)
        log = run_steps(engine, {0: [long, short]})
        self.assertEqual(model.calls[:4], [
            ((1, 2), 256),          # step0: idle -> 256: L[0:256], S[0:40] (S final -> decoding)
            (2, 1), (1, 128),       # step1: S decodes -> 128: L[256:384]  (transition 256->128)
            (2, 1),                 # step2: S decode, then L[384:512]
        ])
        self.assertEqual(model.calls[4], (1, 128))
        self.assertEqual(collect(log), truth_for([long, short]))
        c = engine.final_counters()
        self.assertGreaterEqual(c["adaptive_chunk_transitions"], 1)

    def test_transition_128_to_256_mid_prompt(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "adaptive_chunk")
        s, long = req("S", [2] * 10, 2), req("L", [1] * 600, 2)
        # S prefills alone first (256, idle); then L arrives while S decodes (128),
        # S finishes, and L continues at 256 from a 128-aligned position.
        log = run_steps(engine, {0: [s], 1: [long]})
        self.assertEqual(model.calls, [
            (2, 10),                # step0: idle -> 256: S[0:10] (final)
            (2, 1), (1, 128),       # step1: S decode (S finishes) -> 128: L[0:128]
            (1, 256),               # step2: idle again -> 256: L[128:384]
            (1, 216),               # step3: L[384:600] (final)
            (1, 1),                 # step4: L decode
        ])
        c = engine.final_counters()
        self.assertEqual(c["adaptive_selected_chunk_hist"], {"128": 1, "256": 3})
        self.assertEqual(c["adaptive_processed_chunk_hist"], {"10": 1, "128": 1, "216": 1, "256": 1})
        self.assertEqual(c["adaptive_chunk_transitions"], 2)
        self.assertEqual((c["adaptive_prefill_iters_with_decode"],
                          c["adaptive_prefill_iters_without_decode"]), (1, 3))
        self.assertEqual(c["adaptive_prefill_iterations"], c["prefill_forwards"])
        self.assertAlmostEqual(c["adaptive_selected_chunk_avg"], (128 + 3 * 256) / 4)
        self.assertEqual(collect(log), truth_for([s, long]))

    def test_steps_without_prefill_not_counted(self):
        engine = make_engine(context(FakeCausalLM()), "adaptive_chunk")
        run_steps(engine, {0: [req("a", [3] * 5, 20)]})
        c = engine.final_counters()
        self.assertEqual(c["adaptive_prefill_iterations"], 1)       # 1 prefill step, 19 decode-only
        self.assertEqual(c["adaptive_selected_chunk_hist"], {"256": 1})

    def test_dynamic_mixed_workload_exact_and_cache_lengths(self):
        reqs = mixed_workload(3)
        rng = random.Random(3)
        for r in reqs:
            r["output_tokens"] = rng.randint(1, 30)
        engine = make_engine(context(FakeCausalLM()), "adaptive_chunk")
        seen_chunks = set()

        def check(e):
            d = e.scheduler.last_decision
            if d is not None:
                seen_chunks.add(d.shape.chunk)
            for r in e.active:
                if r.cache is not None:
                    self.assertEqual(r.cache.get_seq_length(), r.kv_len, r.request_id)
                    self.assertTrue(all(bool((layer.keys > 0).all()) for layer in r.cache.layers))
                    if r.phase is Phase.PREFILL:
                        self.assertEqual(r.kv_len, r.prefill_pos)
                        self.assertEqual(r.prefill_pos % 128, 0)   # 256/128 grid stays 128-aligned
        log = run_steps(engine, {0: reqs[:3], 4: reqs[3:8], 9: reqs[8:12], 30: reqs[12:]},
                        on_step=check)
        self.assertEqual(seen_chunks, {128, 256})
        self.assertEqual(collect(log), truth_for(reqs))
        self.assertLessEqual(engine.final_counters()["max_prefill_batch"], 2)

    def test_config_reported(self):
        d = make_engine(context(FakeCausalLM()), "adaptive_chunk").describe()
        self.assertEqual(d["engine"], "AdaptiveChunkEngine")
        self.assertEqual(d["adaptive_policy"], {"policy": "decode_aware", "idle_chunk": 256,
                                                "busy_chunk": 128, "max_requests": 2,
                                                "budget_factor": 2, "allowed_chunks": [64, 128, 256]})
        self.assertIsNone(d["prefill_chunk"])

    def test_reuses_m2_engine_and_runner(self):
        engine = make_engine(context(FakeCausalLM()), "adaptive_chunk")
        self.assertIsInstance(engine, AdaptiveChunkEngine)
        from two_clocks.engine import BatchedPrefillEngine
        self.assertIsInstance(engine, BatchedPrefillEngine)
        self.assertIs(type(engine.runner), TargetRunner)
        for name in ("_decode", "_prefill_single", "_prefill_batched"):
            self.assertIs(getattr(AdaptiveChunkEngine, name), getattr(BatchedPrefillEngine, name))

    def test_rejects_non_adaptive_scheduler(self):
        from two_clocks.scheduler import FifoBatchedPrefillScheduler
        with self.assertRaises(TypeError):
            AdaptiveChunkEngine(TargetRunner(FakeCausalLM(), "cpu"), FifoBatchedPrefillScheduler())


class TestEarlierVariantsUnchanged(unittest.TestCase):
    def test_m2_m3_configs_and_traces_unchanged(self):
        expect = {"batched_prefill": (128, 2, 256), "chunk64": (64, 2, 128), "chunk256": (256, 2, 512)}
        for v, cfg in expect.items():
            d = make_engine(context(FakeCausalLM()), v).describe()
            self.assertEqual((d["prefill_chunk"], d["max_prefill_requests"], d["max_prefill_tokens"]), cfg)
            self.assertNotIn("adaptive_policy", d)
            c = make_engine(context(FakeCausalLM()), v).final_counters()
            self.assertFalse(any(k.startswith("adaptive_") for k in c), v)


if __name__ == "__main__":
    unittest.main()
