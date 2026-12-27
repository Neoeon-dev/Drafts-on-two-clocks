"""Practice driver and metric checks with a fake clock. CPU only."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from practice.metrics import nearest_rank, trial_metrics  # noqa: E402
from practice.replay import ReplayError, replay  # noqa: E402
from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, FakeClock, context  # noqa: E402


def fixture_req(rid, n_prompt, n_out, t, steady=False, tok=1):
    return {"request_id": rid, "arrival_ms": t, "prompt_ids": [tok] * n_prompt,
            "output_tokens": n_out, "steady": steady}


def run(fixture, pressure, ms_per_token=0.05):
    clock = FakeClock()
    model = FakeCausalLM(clock=clock, ms_per_token=ms_per_token)
    engine = make_engine(context(model), "baseline")
    return replay(engine, fixture, pressure=pressure, clock=clock, sleep=clock.sleep)


class TestMetrics(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(nearest_rank(list(range(1, 13))), 12)   # burst: 12th of 12
        self.assertEqual(nearest_rank([4, 1, 3, 2]), 4)           # pressure: 4th of 4
        self.assertEqual(nearest_rank(list(range(1, 21))), 19)    # ceil(0.95*20)=19


class TestReplay(unittest.TestCase):
    def test_burst_timing_and_budgets(self):
        fx = [fixture_req("a", 128, 4, 0), fixture_req("b", 300, 4, 0, tok=2),
              fixture_req("late", 10, 3, 500, tok=3)]
        res = run(fx, pressure=False)
        self.assertEqual({k: len(v) for k, v in res["token_ids"].items()}, {"a": 4, "b": 4, "late": 3})
        self.assertEqual(res["scheduled_arrival_ms"], {"a": 0.0, "b": 0.0, "late": 500.0})
        # Engine went idle before 500 ms, so the driver waited for the release.
        self.assertGreaterEqual(res["commit_ms"]["late"][0], 500.0)
        for c in res["commit_ms"].values():
            self.assertEqual(c, sorted(c))
        m = trial_metrics(res)
        self.assertAlmostEqual(m["makespan_ms"], max(c[-1] for c in res["commit_ms"].values()))

    def test_pressure_trigger(self):
        fx = [fixture_req(f"s{i}", 128, 12, 0, steady=True, tok=i + 1) for i in range(4)]
        fx += [fixture_req("p0", 768, 4, 0, tok=9), fixture_req("p1", 768, 4, 40, tok=10)]
        res = run(fx, pressure=True)
        trig = res["trigger_ms"]
        fourth = min(res["commit_ms"][f"s{i}"][3] for i in range(4))
        self.assertEqual(trig, fourth)
        self.assertEqual(res["scheduled_arrival_ms"]["p0"], trig)
        self.assertEqual(res["scheduled_arrival_ms"]["p1"], trig + 40)
        self.assertGreater(res["commit_ms"]["p1"][0], trig + 40)
        m = trial_metrics(res, res["steady_ids"])
        self.assertEqual(set(m["steady_worst_gap_ms"]), {"s0", "s1", "s2", "s3"})
        self.assertEqual(m["pressure_worst_gap_p95_ms"], max(m["steady_worst_gap_ms"].values()))

    def test_callback_violation_detected(self):
        class Bad:
            def step(self, arrivals, emit):
                for a in arrivals:
                    for _ in range(a["output_tokens"] + 1):
                        emit(a["request_id"], 1)
        with self.assertRaises(ReplayError):
            replay(Bad(), [fixture_req("x", 1, 2, 0)], pressure=False)

    def test_numpy_style_token_rejected(self):
        class Bad:
            def step(self, arrivals, emit):
                for a in arrivals:
                    emit(a["request_id"], 1.0)
        with self.assertRaises(ReplayError):
            replay(Bad(), [fixture_req("x", 1, 1, 0)], pressure=False)


if __name__ == "__main__":
    unittest.main()
