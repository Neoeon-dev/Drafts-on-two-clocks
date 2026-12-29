"""M5.1 balanced dual-clock scheduling: decisions, fallback, counters, engine. CPU only, deterministic."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, FakeClock, context  # noqa: E402
from tests.test_dual_clock import TableEstimator, decide, shape, st  # noqa: E402
from tests.test_engine import collect, mixed_workload, req, run_steps  # noqa: E402
from two_clocks.balanced import (BalancedDualClockConfig, BalancedDualClockEngine,  # noqa: E402
                                 BalancedDualClockScheduler)
from two_clocks.cost_model import CostEstimator  # noqa: E402
from two_clocks.dual_clock import DualClockScheduler  # noqa: E402
from two_clocks.request import Phase  # noqa: E402
from two_clocks.runner import TargetRunner  # noqa: E402

NOTHING_FITS = {128: 200, 256: 300, 512: 500}


def bdecide(active, est, **kw):
    kw.setdefault("sched", BalancedDualClockScheduler())
    return decide(active, est, **kw)


def bbuild(model, clock, est=None, cfg=None, max_active=8):
    return BalancedDualClockEngine(TargetRunner(model, "cpu"),
                                   BalancedDualClockScheduler(cfg or BalancedDualClockConfig()),
                                   max_active=max_active, clock=lambda: clock.t * 1000.0,
                                   estimator=est if est is not None else CostEstimator())


def busy(*prefills):
    """One decoding request (last commit at `now`) plus the given prefilling requests."""
    return [st(9, 20, Phase.DECODE, emitted=3), *prefills]


LAST = {9: 1000.0}     # slack = ITL target 140 ms; decode estimate 20, margin 10 -> fits if prefill <= 110


class TestBalancedDecisions(unittest.TestCase):
    def test_1_256_selected_with_enough_slack(self):
        est = TableEstimator({128: 25, 256: 40, 512: 90})
        d, _ = bdecide(busy(st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)), est, last=LAST)
        self.assertEqual(shape(d), ("fit", 256, 2, [(0, 0, 256), (1, 0, 256)]))
        self.assertAlmostEqual(d.slack_ms, 140.0)

    def test_2_128_when_256_too_expensive(self):
        est = TableEstimator({128: 50, 256: 120, 512: 200})
        d, _ = bdecide(busy(st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)), est, last=LAST)
        self.assertEqual(shape(d), ("fit", 128, 1, [(0, 0, 128)]))

    def test_3_two_request_batch_preferred_on_equal_tokens(self):
        # 2 x 128 and 1 x 256 both fit with 256 useful and 256 padded tokens: larger batch wins.
        est = TableEstimator({128: 30, 256: 60, 512: 150})
        d, _ = bdecide(busy(st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)), est, last=LAST)
        self.assertEqual(shape(d), ("fit", 128, 2, [(0, 0, 128), (1, 0, 128)]))

    def test_4_m2_fallback_when_nothing_fits(self):
        est = TableEstimator(NOTHING_FITS)
        d, _ = bdecide(busy(st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL), st(2, 50, Phase.PREFILL)),
                       est, last=LAST)
        self.assertEqual(shape(d), ("fallback", 128, 2, [(0, 0, 128), (1, 0, 128)]))
        self.assertGreater(d.est_prefill_ms + d.est_next_decode_ms + 10.0, d.slack_ms)
        d, _ = bdecide(busy(st(0, 700, Phase.PREFILL)), est, last=LAST)      # one request available
        self.assertEqual(shape(d), ("fallback", 128, 1, [(0, 0, 128)]))

    def test_5_never_defers(self):
        sched = BalancedDualClockScheduler()
        est = TableEstimator(NOTHING_FITS)
        for _ in range(5):
            d, _ = bdecide(busy(st(0, 700, Phase.PREFILL)), est, last=LAST, sched=sched)
            self.assertEqual(d.reason, "fallback")
            self.assertTrue(d.chunks)

    def test_7_short_remaining_prompts_not_padded(self):
        est = TableEstimator({128: 25, 256: 40, 512: 90})
        d, _ = bdecide(busy(st(0, 300, Phase.PREFILL, pos=256), st(1, 10, Phase.PREFILL)), est, last=LAST)
        self.assertEqual([(c.start, c.end) for c in d.chunks], [(256, 300), (0, 10)])
        self.assertEqual((d.padded_tokens, d.chunk), (2 * 44, 128))
        d, _ = bdecide(busy(st(0, 300, Phase.PREFILL, pos=256)), est, last=LAST)
        self.assertEqual((d.padded_tokens, d.batch), (44, 1))                 # no pad up to 128
        d, _ = bdecide(busy(st(0, 300, Phase.PREFILL, pos=256)), TableEstimator(NOTHING_FITS), last=LAST)
        self.assertEqual(shape(d), ("fallback", 128, 1, [(0, 256, 300)]))

    def test_8_new_decoders_included_in_next_decode(self):
        est = TableEstimator({128: 20, 256: 30, 512: 60})
        est.estimate_decode = lambda b, ctx: 45.0 * b
        active = busy(st(0, 40, Phase.PREFILL), st(1, 50, Phase.PREFILL))
        d, _ = bdecide(active, est, last=LAST)
        # Both prompts complete: 20 + 3 x 45 + 10 = 165 > 140. One: 20 + 2 x 45 + 10 = 120 fits.
        self.assertEqual(shape(d)[2:], (1, [(0, 0, 40)]))
        self.assertEqual(d.est_next_decode_ms, 90.0)
        est.estimate_decode = lambda b, ctx: 30.0 * b                         # 20 + 90 + 10 fits
        d, _ = bdecide(active, est, last=LAST)
        self.assertEqual((d.batch, d.est_next_decode_ms), (2, 90.0))

    def test_idle_is_work_conserving(self):
        est = TableEstimator({128: 5000, 256: 9000, 512: 20000})
        d, _ = bdecide([st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)], est)
        self.assertEqual(shape(d), ("idle", 256, 2, [(0, 0, 256), (1, 0, 256)]))

    def test_most_urgent_first(self):
        est = TableEstimator(NOTHING_FITS)
        active = busy(st(0, 300, Phase.PREFILL), st(1, 300, Phase.PREFILL), st(2, 300, Phase.PREFILL))
        d, _ = bdecide(active, est, arrivals={0: 900.0, 1: 500.0, 2: 700.0}, last=LAST)
        self.assertEqual([c.request.seq for c in d.chunks], [1, 2])

    def test_config(self):
        cfg = BalancedDualClockConfig()
        self.assertEqual((cfg.itl_target_ms, cfg.chunk_sizes, cfg.max_prefill_requests,
                          cfg.fallback_chunk, cfg.fallback_max_tokens), (140.0, (128, 256), 2, 128, 256))
        with self.assertRaises(ValueError):
            BalancedDualClockConfig(fallback_max_tokens=64)
        with self.assertRaises(TypeError):
            BalancedDualClockEngine(TargetRunner(FakeCausalLM(), "cpu"), DualClockScheduler())


class TestBalancedEngine(unittest.TestCase):
    def test_6_and_9_progress_and_fallback_counters(self):
        clock = FakeClock()
        engine = bbuild(FakeCausalLM(clock=clock), clock, est=TableEstimator(NOTHING_FITS))
        seen = []
        real = engine.scheduler.plan_prefill

        def spy(active, *a):
            had = [(r.seq, r.prefill_pos) for r in active if r.phase is Phase.PREFILL]
            d = real(active, *a)
            seen.append((had, d))
            return d
        engine.scheduler.plan_prefill = spy
        log = run_steps(engine, {0: [req("s", [1] * 10, 20)], 2: [req("L", [2] * 300, 2)]})
        for had, d in seen:                       # every step with prefill work makes progress
            self.assertEqual(bool(had), bool(d.chunks))
            self.assertNotIn(d.reason, ("deferred", "forced"))
        c = engine.final_counters()
        # s prefills idle (10 tokens); L prefills 128, 128, 44 while s decodes, all via fallback.
        # Each: est prefill 200 (padded 128) + decode 20 + margin 10 = 230 vs slack 140 -> +90.
        self.assertEqual((c["balanced_idle_decisions"], c["balanced_fit_decisions"],
                          c["balanced_fallback_decisions"], c["balanced_fallback_over_budget"]), (1, 0, 3, 3))
        self.assertAlmostEqual(c["balanced_overshoot_mean_ms"], 90.0)
        self.assertEqual((c["dual_prefill_deferrals"], c["dual_forced_prefills"]), (0, 0))
        self.assertEqual(c["dual_processed_chunk_hist"], {"10": 1, "44": 1, "128": 2})
        self.assertEqual((c["balanced_single_prefills"], c["balanced_batched_prefills"]), (4, 0))
        self.assertAlmostEqual(c["balanced_prefill_batch_mean"], 1.0)
        self.assertAlmostEqual(c["balanced_useful_tokens_per_prefill"], 310 / 4)
        self.assertEqual(c["dual_prefill_iterations"], c["prefill_forwards"])
        self.assertEqual(collect(log)["L"], FakeCausalLM().generate_alone([2] * 300, 2))

    def test_256_while_decoding_and_batched_counted(self):
        clock = FakeClock()
        engine = bbuild(FakeCausalLM(clock=clock), clock, est=TableEstimator({128: 25, 256: 40, 512: 90}))
        run_steps(engine, {0: [req("s", [1] * 10, 12)], 2: [req("A", [2] * 700, 2), req("B", [3] * 600, 2)]})
        c = engine.final_counters()
        self.assertGreater(c["dual_256_selected_while_decoding"], 0)
        self.assertGreater(c["balanced_batched_prefills"], 0)
        self.assertEqual(c["balanced_fallback_decisions"], 0)
        self.assertEqual(c["balanced_overshoot_mean_ms"], 0.0)
        self.assertEqual(c["balanced_single_prefills"] + c["balanced_batched_prefills"],
                         c["dual_prefill_iterations"])

    def test_10_11_variable_length_caches_and_exactness(self):
        clock = FakeClock()
        reqs = mixed_workload(5)
        for est in (CostEstimator(), TableEstimator({128: 50, 256: 120, 512: 200}),
                    TableEstimator({128: 25, 256: 40, 512: 90}), TableEstimator(NOTHING_FITS)):
            engine = bbuild(FakeCausalLM(clock=clock, ms_per_token=0.02), clock, est=est)

            def check(e):
                for r in e.active:
                    if r.cache is not None:
                        self.assertEqual(r.cache.get_seq_length(), r.kv_len)
                        self.assertTrue(all(bool((layer.keys > 0).all()) for layer in r.cache.layers))
                        if r.phase is Phase.PREFILL:
                            self.assertEqual(r.kv_len, r.prefill_pos)
                self.assertLessEqual(len(e.active), 8)
            log = run_steps(engine, {0: reqs[:3], 4: reqs[3:8], 9: reqs[8:12], 30: reqs[12:]}, on_step=check)
            truth = FakeCausalLM()
            self.assertEqual(collect(log), {r["request_id"]: truth.generate_alone(r["prompt_ids"],
                                                                                r["output_tokens"])
                                            for r in reqs})
            for step in log:
                names = [r for r, _ in step]
                self.assertEqual(len(names), len(set(names)))
            self.assertEqual(engine.final_counters()["dual_prefill_deferrals"], 0)

    def test_12_fresh_state_per_engine(self):
        ctx = context(FakeCausalLM())
        e1 = make_engine(ctx, "dual_clock_balanced")
        run_steps(e1, {0: mixed_workload(4)[:5]})
        self.assertGreater(e1.estimator.summary()["decode_ops_observed"], 0)
        e2 = make_engine(ctx, "dual_clock_balanced")
        self.assertIsInstance(e2, BalancedDualClockEngine)
        self.assertIsNot(e2.estimator, e1.estimator)
        self.assertIsNot(e2.scheduler, e1.scheduler)
        self.assertEqual((e2.estimator.bucket_ms, e2.estimator.ratio), ({}, {"decode": 1.0, "prefill": 1.0}))
        self.assertEqual((e2._t0, e2._commit_clock), (None, {}))
        self.assertTrue(all(v == 0 for v in e2.counters.values()))

    def test_trace_off_by_default(self):
        clock = FakeClock()
        off = bbuild(FakeCausalLM(), clock)
        run_steps(off, {0: [req("a", [1] * 300, 3)]})
        self.assertEqual(off.trace, [])
        on = bbuild(FakeCausalLM(), clock, cfg=BalancedDualClockConfig(trace=True))
        run_steps(on, {0: [req("a", [1] * 300, 3)]})
        self.assertEqual([t["reason"] for t in on.trace][:2], ["idle", "idle"])

    def test_described_config(self):
        d = make_engine(context(FakeCausalLM()), "dual_clock_balanced").describe()
        self.assertEqual((d["engine"], d["dual_clock_policy"]), ("BalancedDualClockEngine", "balanced"))
        self.assertEqual(d["dual_clock"]["chunk_sizes"], [128, 256])
        self.assertEqual(d["dual_clock"]["itl_target_ms"], 140.0)
        self.assertEqual(d["cost_model"]["alpha"], 0.25)                    # estimator unchanged
        self.assertEqual(d["cost_model"]["prefill_ms"], [[64, 30.0], [128, 50.0], [256, 85.0]])

    def test_request_ids_do_not_affect_schedule(self):
        reqs = mixed_workload(6)
        renamed = [dict(r, request_id=f"zz-{len(reqs) - i}") for i, r in enumerate(reqs)]
        calls = []
        for batch in (reqs, renamed):
            clock = FakeClock()
            model = FakeCausalLM(clock=clock, ms_per_token=0.03)
            run_steps(bbuild(model, clock), {0: batch[:6], 5: batch[6:]})
            calls.append(model.calls)
        self.assertEqual(calls[0], calls[1])
        tree = ast.parse((ROOT / "two_clocks" / "balanced.py").read_text(encoding="utf-8"))
        self.assertNotIn("request_id", {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)})


class TestOriginalM5Unchanged(unittest.TestCase):
    def test_13_dual_clock_still_m5(self):
        e = make_engine(context(FakeCausalLM()), "dual_clock")
        self.assertEqual(type(e).__name__, "DualClockEngine")
        d = e.describe()
        self.assertNotIn("dual_clock_policy", d)
        self.assertEqual((d["dual_clock"]["itl_target_ms"], d["dual_clock"]["chunk_sizes"]), (100.0, [64, 128, 256]))
        self.assertFalse(any(k.startswith("balanced_") for k in e.final_counters()))
        est = TableEstimator({64: 80, 128: 120, 256: 200, 512: 400})        # M5 still defers then forces 64
        d1, sched = decide(busy(st(0, 700, Phase.PREFILL)), est, last=LAST)
        d2, _ = decide(busy(st(0, 700, Phase.PREFILL)), est, last=LAST, sched=sched)
        self.assertEqual((d1.reason, shape(d2)), ("deferred", ("forced", 64, 1, [(0, 0, 64)])))

    def test_14_other_variants_have_no_balanced_counters(self):
        for v in ("baseline", "batched_decode", "batched_prefill", "chunk64", "chunk256",
                  "adaptive_chunk", "optimized", "ablation"):
            e = make_engine(context(FakeCausalLM()), v)
            self.assertFalse(any(k.startswith(("balanced_", "dual_")) for k in e.final_counters()), v)


if __name__ == "__main__":
    unittest.main()
