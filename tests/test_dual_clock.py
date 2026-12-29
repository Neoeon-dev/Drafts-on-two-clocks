"""M5 dual-clock scheduling: decisions, clocks, estimator, engine. CPU only, deterministic."""
from __future__ import annotations

import ast
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from practice.replay import replay  # noqa: E402
from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, FakeClock, context  # noqa: E402
from tests.test_engine import collect, mixed_workload, req, run_steps  # noqa: E402
from two_clocks.cost_model import CostConfig, CostEstimator  # noqa: E402
from two_clocks.dual_clock import DualClockConfig, DualClockEngine, DualClockScheduler  # noqa: E402
from two_clocks.request import Phase, RequestState  # noqa: E402
from two_clocks.runner import TargetRunner  # noqa: E402


class TableEstimator(CostEstimator):
    """Fixed costs: prefill by padded tokens (smallest table key >= tokens), flat decode."""

    def __init__(self, prefill: dict[int, float], decode: float = 20.0):
        super().__init__()
        self.prefill_table = dict(sorted(prefill.items()))
        self.decode_cost = decode

    def estimate_prefill(self, padded_tokens, batch, context):
        for k, v in self.prefill_table.items():
            if padded_tokens <= k:
                return v
        return math.inf

    def estimate_decode(self, batch, context):
        return self.decode_cost if batch > 0 else 0.0


def st(seq, n, phase, pos=0, out=8, emitted=0):
    r = RequestState(f"r{seq}", 0.0, [1] * n, out, seq=seq, phase=phase, admit_seq=seq)
    r.prefill_pos = r.kv_len = pos if phase is Phase.PREFILL else n + max(0, emitted - 1)
    r.emitted = [5] * emitted
    return r


def decide(active, est, now=1000.0, arrivals=None, last=None, cfg=None, sched=None):
    sched = sched or DualClockScheduler(cfg or DualClockConfig())
    arrivals = arrivals or {}
    last = last or {}
    d = sched.plan_prefill(active, now, lambda r: arrivals.get(r.seq, now),
                           lambda r: last.get(r.seq), est)
    return d, sched


def shape(d):
    return (d.reason, d.chunk, d.batch, [(c.request.seq, c.start, c.end) for c in d.chunks])


class TestDecisions(unittest.TestCase):
    """Itl 100, margin 10, decode estimate 20 unless stated: fits if prefill <= 70 ms."""

    def test_1_no_decoding_selects_256(self):
        est = TableEstimator({64: 500, 128: 900, 256: 2000, 512: 4000})   # costs irrelevant when idle
        d, _ = decide([st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)], est)
        self.assertEqual(shape(d), ("idle", 256, 2, [(0, 0, 256), (1, 0, 256)]))

    def test_2_256_with_decoding_when_slack_allows(self):
        est = TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0})
        self.assertEqual(shape(d), ("fit", 256, 1, [(0, 0, 256)]))    # 256x2 = 512 tokens -> 90: too slow
        self.assertAlmostEqual(d.slack_ms, 100.0)

    def test_3_128_when_256_too_expensive(self):
        est = TableEstimator({64: 30, 128: 50, 256: 80, 512: 150})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL), st(1, 400, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0})
        self.assertEqual(shape(d), ("fit", 128, 1, [(0, 0, 128)]))

    def test_4_64_when_128_too_expensive(self):
        est = TableEstimator({64: 40, 128: 75, 256: 120, 512: 200})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0})
        self.assertEqual(shape(d), ("fit", 64, 1, [(0, 0, 64)]))

    def test_slack_shrinks_with_time_since_last_commit(self):
        est = TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(8, 20, Phase.DECODE, emitted=3),
                  st(0, 700, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0, 8: 960.0})      # 40 ms since r8's last token
        self.assertAlmostEqual(d.slack_ms, 60.0)
        self.assertEqual((d.chunk, d.batch), (128, 1))              # 25 + 20 + 10 <= 60; 256 (40) is not

    def test_next_decode_counts_requests_that_join(self):
        est = TableEstimator({64: 10, 128: 20, 256: 30, 512: 60})
        # Decode cost: 25 ms per decoding request (estimate grows with joiners).
        est.estimate_decode = lambda b, ctx: 25.0 * b
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 40, Phase.PREFILL), st(1, 50, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0})
        # Both prompts complete with any chunk: padded 100 tokens (20 ms) + next decode of
        # 3 requests (75 ms) + 10 > 100. One prompt (40 tokens, 10 ms) + 2 x 25 + 10 = 70 fits.
        self.assertEqual(shape(d)[2:], (1, [(0, 0, 40)]))
        self.assertEqual(d.est_next_decode_ms, 50.0)
        est.estimate_decode = lambda b, ctx: 20.0 * b              # now batch 2: 20 + 60 + 10 = 90 fits
        d, _ = decide(active, est, last={9: 1000.0})
        self.assertEqual(d.batch, 2)

    def test_5_and_6_deferral_then_forced_progress(self):
        est = TableEstimator({64: 80, 128: 120, 256: 200, 512: 400})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL)]
        d1, sched = decide(active, est, last={9: 1000.0})
        self.assertEqual((d1.reason, d1.chunks), ("deferred", []))
        d2, _ = decide(active, est, last={9: 1000.0}, sched=sched)
        self.assertEqual(shape(d2), ("forced", 64, 1, [(0, 0, 64)]))
        d3, _ = decide(active, est, last={9: 1000.0}, sched=sched)     # counter reset after forcing
        self.assertEqual(d3.reason, "deferred")

    def test_forced_immediately_when_ttft_overdue(self):
        est = TableEstimator({64: 80, 128: 120, 256: 200, 512: 400})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL)]
        d, _ = decide(active, est, now=5000.0, arrivals={0: 2500.0}, last={9: 5000.0})
        self.assertEqual(d.reason, "forced")
        cfg = DualClockConfig(force_on_ttft_overdue=False)
        d, _ = decide(active, est, now=5000.0, arrivals={0: 2500.0}, last={9: 5000.0}, cfg=cfg)
        self.assertEqual(d.reason, "deferred")

    def test_zero_deferrals_forces_at_once(self):
        est = TableEstimator({64: 80, 128: 120, 256: 200, 512: 400})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 700, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0}, cfg=DualClockConfig(max_consecutive_deferrals=0))
        self.assertEqual(d.reason, "forced")

    def test_7_most_urgent_prefill_first_with_deterministic_ties(self):
        est = TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 300, Phase.PREFILL),
                  st(1, 300, Phase.PREFILL), st(2, 300, Phase.PREFILL)]
        d, _ = decide(active, est, arrivals={0: 900.0, 1: 500.0, 2: 700.0}, last={9: 1000.0})
        self.assertEqual(d.chunks[0].request.seq, 1)               # waited longest
        d, _ = decide(active, est, arrivals={0: 700.0, 1: 900.0, 2: 700.0}, last={9: 1000.0})
        self.assertEqual(d.chunks[0].request.seq, 0)               # tie -> admission order

    def test_remaining_length_used(self):
        est = TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})
        active = [st(9, 20, Phase.DECODE, emitted=3), st(0, 300, Phase.PREFILL, pos=256),
                  st(1, 10, Phase.PREFILL)]
        d, _ = decide(active, est, last={9: 1000.0})
        self.assertEqual([(c.start, c.end) for c in d.chunks], [(256, 300), (0, 10)])
        self.assertEqual(d.padded_tokens, 2 * 44)

    def test_no_prefill_work_no_decision(self):
        d, _ = decide([st(9, 20, Phase.DECODE, emitted=3)], TableEstimator({64: 1}), last={9: 1000.0})
        self.assertEqual((d.reason, d.chunks), ("none", []))


class TestEstimator(unittest.TestCase):
    def test_10_cold_start_and_ema_update(self):
        e = CostEstimator(CostConfig(alpha=0.25))
        self.assertAlmostEqual(e.estimate_decode(1, 0), 30.0)
        self.assertAlmostEqual(e.estimate_decode(5, 2000), 30.0 * 1.2 + 2.0)
        self.assertAlmostEqual(e.estimate_prefill(128, 1, 0), 50.0)
        self.assertAlmostEqual(e.estimate_prefill(192, 1, 0), 67.5)               # interpolated
        self.assertAlmostEqual(e.estimate_prefill(256, 2, 0), 85.0 + 5.0)          # batch overhead
        self.assertAlmostEqual(e.estimate_prefill(512, 1, 0), 155.0)               # extrapolated
        self.assertAlmostEqual(e.estimate_prefill(32, 1, 0), 22.5)
        self.assertEqual(e.estimate_decode(0, 0), 0.0)

        before = e.observe_decode(1, 0, 60.0)
        self.assertAlmostEqual(before, 30.0)
        self.assertAlmostEqual(e.estimate_decode(1, 0), 60.0)                      # bucket now known
        self.assertAlmostEqual(e.ratio["decode"], 0.75 * 1.0 + 0.25 * 2.0)
        self.assertAlmostEqual(e.estimate_decode(3, 0), 1.25 * 30.0 * 1.1)         # unseen: scaled prior
        e.observe_decode(1, 0, 40.0)
        self.assertAlmostEqual(e.estimate_decode(1, 0), 0.75 * 60.0 + 0.25 * 40.0)
        s = e.summary()
        self.assertEqual(s["decode_ops_observed"], 2)
        self.assertAlmostEqual(s["decode_obs_ms_mean"], 50.0)
        self.assertAlmostEqual(s["decode_abs_err_ms_mean"], (30.0 + 20.0) / 2)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            CostConfig(alpha=0)
        with self.assertRaises(ValueError):
            CostConfig(prefill_ms=((128, 50.0), (64, 30.0)))


def build(model, clock, est=None, cfg=None, max_active=8):
    return DualClockEngine(TargetRunner(model, "cpu"), DualClockScheduler(cfg or DualClockConfig()),
                           max_active=max_active, clock=lambda: clock.t * 1000.0,
                           estimator=est if est is not None else CostEstimator())


class TestClocks(unittest.TestCase):
    def test_8_commit_clock_updates_only_after_emit(self):
        clock = FakeClock()
        model = FakeCausalLM(clock=clock, ms_per_token=0.1)
        engine = build(model, clock)
        seen = []

        def emit(rid, tok):
            clock.advance_ms(3.0)                     # callback takes time
            seen.append(clock.t * 1000.0)
        engine.step([req("a", [1] * 300, 3)], emit)    # first chunk only: no commit yet
        self.assertEqual(engine._commit_clock, {})
        while not engine.idle:
            engine.step([], emit)
        r_first, r_last = engine._commit_clock[0]
        self.assertEqual(r_first, seen[0])            # recorded after the callback returned
        self.assertEqual(r_last, seen[-1])

    def test_9_ttft_clock_includes_queue_and_delivery_wait(self):
        clock = FakeClock()
        clock.t = 1.0                                 # engine clock 1000 ms at replay start
        engine = build(FakeCausalLM(), clock, max_active=1)
        engine.step([req("a", [1] * 5, 30, t=0.0)], lambda r, t: None)
        clock.t = 1.5                                 # delivered at 1500 ms, released at 300 ms
        engine.step([req("b", [2] * 5, 2, t=300.0)], lambda r, t: None)
        b = next(r for r in engine.waiting if r.request_id == "b")
        self.assertEqual(engine.arrival_of(b), 1300.0)
        while b.phase is Phase.WAITING:               # waits for admission (max_active=1)
            clock.t += 0.05
            engine.step([], lambda r, t: None)
        self.assertEqual(engine.arrival_of(b), 1300.0)  # admission did not reset it
        self.assertLessEqual(engine.arrival_of(b), 1500.0)

    def test_target_violation_counters(self):
        clock = FakeClock()
        engine = build(FakeCausalLM(clock=clock, ms_per_token=1.0), clock,
                       cfg=DualClockConfig(ttft_target_ms=50.0, itl_target_ms=5.0))
        run_steps(engine, {0: [req("a", [1] * 300, 3)]})
        c = engine.final_counters()
        self.assertEqual((c["dual_first_tokens"], c["dual_inter_token_gaps"]), (1, 2))
        self.assertEqual(c["dual_ttft_target_violations"], 1)      # ~300 ms of prefill > 50
        self.assertEqual(c["dual_itl_target_violations"], 0)       # decodes are ~2 ms


class TestEngine(unittest.TestCase):
    def test_counters_and_histograms(self):
        clock = FakeClock()
        est = TableEstimator({64: 40, 128: 75, 256: 120, 512: 200})   # with decoding: 64 fits
        engine = build(FakeCausalLM(clock=clock), clock, est=est)
        log = run_steps(engine, {0: [req("s", [1] * 10, 12)], 2: [req("L", [2] * 300, 2)]})
        c = engine.final_counters()
        # s (10 tokens) prefills idle; any cap gives the same chunk, so it is labelled with the
        # smallest one (64). L (300 tokens) prefills while s decodes: 64 is the only cap that fits.
        self.assertEqual(c["dual_selected_chunk_hist"], {"64": 6})
        self.assertEqual((c["dual_prefill_iters_with_decode"], c["dual_prefill_iterations"]), (5, 6))
        self.assertEqual(sum(c["dual_selected_batch_hist"].values()), c["dual_prefill_iterations"])
        self.assertEqual(c["dual_prefill_iterations"], c["prefill_forwards"])
        self.assertEqual(sum(int(k) * v for k, v in c["dual_processed_chunk_hist"].items()), 310)
        self.assertEqual(c["dual_cost_decode_ops_observed"], c["decode_batches"])
        self.assertEqual(c["dual_cost_prefill_ops_observed"], c["prefill_forwards"])
        self.assertAlmostEqual(c["dual_slack_mean_ms"], 100.0)      # fake clock: no time passes
        self.assertEqual(collect(log)["L"], FakeCausalLM().generate_alone([2] * 300, 2))

    def test_deferrals_and_forced_counted(self):
        clock = FakeClock()
        est = TableEstimator({64: 80, 128: 120, 256: 200, 512: 400})  # nothing fits while decoding
        engine = build(FakeCausalLM(clock=clock), clock, est=est)
        log = run_steps(engine, {0: [req("s", [1] * 10, 20)], 2: [req("L", [2] * 300, 2)]})
        c = engine.final_counters()
        self.assertGreater(c["dual_prefill_deferrals"], 0)
        self.assertGreater(c["dual_forced_prefills"], 0)
        self.assertEqual(c["dual_forced_est_itl_violations"], c["dual_forced_prefills"])
        self.assertLessEqual(c["dual_prefill_deferrals"], c["dual_forced_prefills"] + 1)  # bounded
        self.assertGreaterEqual(c["dual_decode_only_iterations"], c["dual_prefill_deferrals"])
        self.assertEqual(collect(log)["L"], FakeCausalLM().generate_alone([2] * 300, 2))

    def test_256_while_decoding_counted(self):
        clock = FakeClock()
        est = TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})
        engine = build(FakeCausalLM(clock=clock), clock, est=est)
        run_steps(engine, {0: [req("s", [1] * 10, 12)], 2: [req("L", [2] * 700, 2)]})
        self.assertGreater(engine.final_counters()["dual_256_selected_while_decoding"], 0)

    def test_11_fresh_state_per_engine(self):
        ctx = context(FakeCausalLM())
        e1 = make_engine(ctx, "dual_clock")
        run_steps(e1, {0: mixed_workload(4)[:5]})
        self.assertGreater(e1.estimator.summary()["decode_ops_observed"], 0)
        e2 = make_engine(ctx, "dual_clock")
        self.assertIsNot(e2.estimator, e1.estimator)
        self.assertIsNot(e2.scheduler, e1.scheduler)
        self.assertEqual(e2.estimator.bucket_ms, {})
        self.assertEqual(e2.estimator.ratio, {"decode": 1.0, "prefill": 1.0})
        self.assertEqual((e2._t0, e2._commit_clock, e2.scheduler.consecutive_deferrals), (None, {}, 0))
        self.assertTrue(all(v == 0 for k, v in e2.counters.items()))

    def test_12_callback_and_active_limits_in_replay(self):
        clock = FakeClock()
        model = FakeCausalLM(clock=clock, ms_per_token=0.05)
        engine = build(model, clock)
        rng = random.Random(1)
        fixture = [{"request_id": f"x{i}", "arrival_ms": rng.choice([0, 0, 3, 40, 41]),
                    "prompt_ids": [rng.randrange(1, 64) for _ in range(rng.randint(1, 768))],
                    "output_tokens": rng.randint(1, 64)} for i in range(14)]
        peak = [0]
        real_step = engine.step

        def step(arrivals, emit):
            real_step(arrivals, emit)
            peak[0] = max(peak[0], len(engine.active))
        engine.step = step
        res = replay(engine, fixture, pressure=False, clock=clock, sleep=clock.sleep)  # checks limits
        self.assertLessEqual(peak[0], 8)
        truth = FakeCausalLM()
        for r in fixture:
            self.assertEqual(res["token_ids"][r["request_id"]],
                             truth.generate_alone(r["prompt_ids"], r["output_tokens"]))

    def test_13_14_dynamic_arrivals_exact_and_caches_consistent(self):
        clock = FakeClock()
        reqs = mixed_workload(5)
        for est in (CostEstimator(), TableEstimator({64: 40, 128: 75, 256: 120, 512: 200}),
                    TableEstimator({64: 15, 128: 25, 256: 40, 512: 90})):
            engine = build(FakeCausalLM(clock=clock, ms_per_token=0.02), clock, est=est)

            def check(e):
                for r in e.active:
                    if r.cache is not None:
                        self.assertEqual(r.cache.get_seq_length(), r.kv_len)
                        self.assertTrue(all(bool((layer.keys > 0).all()) for layer in r.cache.layers))
                        if r.phase is Phase.PREFILL:
                            self.assertEqual(r.kv_len, r.prefill_pos)
            log = run_steps(engine, {0: reqs[:3], 4: reqs[3:8], 9: reqs[8:12], 30: reqs[12:]},
                            on_step=check)
            truth = FakeCausalLM()
            self.assertEqual(collect(log), {r["request_id"]: truth.generate_alone(r["prompt_ids"],
                                                                                r["output_tokens"])
                                            for r in reqs})
            for step in log:                                    # <= 1 commit per request per step
                names = [r for r, _ in step]
                self.assertEqual(len(names), len(set(names)))

    def test_trace_optional(self):
        clock = FakeClock()
        off = build(FakeCausalLM(), clock)
        run_steps(off, {0: [req("a", [1] * 300, 3)]})
        self.assertEqual(off.trace, [])
        on = build(FakeCausalLM(), clock, cfg=DualClockConfig(trace=True))
        run_steps(on, {0: [req("a", [1] * 300, 3)]})
        self.assertEqual([t["reason"] for t in on.trace][:3], ["idle", "idle", "none"])

    def test_config_reported(self):
        d = make_engine(context(FakeCausalLM()), "dual_clock").describe()
        self.assertEqual(d["engine"], "DualClockEngine")
        self.assertEqual(d["dual_clock"]["ttft_target_ms"], 2000.0)
        self.assertEqual(d["dual_clock"]["itl_target_ms"], 100.0)
        self.assertEqual(d["dual_clock"]["chunk_sizes"], [64, 128, 256])
        self.assertEqual(d["cost_model"]["prefill_ms"], [[64, 30.0], [128, 50.0], [256, 85.0]])
        self.assertEqual(d["cost_model"]["alpha"], 0.25)


class TestNoWorkloadAssumptions(unittest.TestCase):
    def test_16_request_ids_do_not_affect_schedule(self):
        reqs = mixed_workload(6)
        renamed = [dict(r, request_id=f"zz-{len(reqs) - i}") for i, r in enumerate(reqs)]
        calls = []
        for batch in (reqs, renamed):
            clock = FakeClock()
            model = FakeCausalLM(clock=clock, ms_per_token=0.03)
            run_steps(build(model, clock), {0: batch[:6], 5: batch[6:]})
            calls.append(model.calls)
        self.assertEqual(calls[0], calls[1])

    def test_16_policy_code_never_reads_request_id(self):
        src = (ROOT / "two_clocks" / "dual_clock.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertNotIn("request_id", attrs)
        self.assertNotIn("steady", src)


class TestEarlierVariantsUnchanged(unittest.TestCase):
    def test_15_configs_and_counters(self):
        expect = {"baseline": (128, 1, 128), "batched_decode": (128, 1, 128),
                  "batched_prefill": (128, 2, 256), "chunk64": (64, 2, 128), "chunk256": (256, 2, 512)}
        for v, cfg in expect.items():
            e = make_engine(context(FakeCausalLM()), v)
            d = e.describe()
            self.assertEqual((d["prefill_chunk"], d["max_prefill_requests"], d["max_prefill_tokens"]), cfg, v)
            self.assertFalse(any(k.startswith("dual_") for k in e.final_counters()), v)
        self.assertEqual(make_engine(context(FakeCausalLM()), "adaptive_chunk").describe()["adaptive_policy"]
                         ["idle_chunk"], 256)
        for v in ("optimized", "ablation"):
            self.assertEqual(make_engine(context(FakeCausalLM()), v).describe()["engine"], "Engine")


if __name__ == "__main__":
    unittest.main()
