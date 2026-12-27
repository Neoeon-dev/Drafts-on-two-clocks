"""Engine correctness: ordering, chunking, budgets, EOS, ties. CPU only."""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from practice.oracle import oracle_tokens  # noqa: E402
from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, TableLM, context  # noqa: E402
from two_clocks import greedy_argmax  # noqa: E402


def req(rid, prompt, n, t=0.0):
    return {"request_id": rid, "arrival_ms": t, "prompt_ids": list(prompt), "output_tokens": n}


def run_steps(engine, arrivals_by_step, max_steps=10_000):
    """Drive an engine; returns list of per-step emission lists."""
    log = []
    for i in range(max_steps):
        emitted = []
        engine.step(arrivals_by_step.get(i, []), lambda r, t: emitted.append((r, t)))
        log.append(emitted)
        if engine.idle and i >= max(arrivals_by_step, default=0):
            return log
    raise AssertionError("engine did not finish")


class TestGreedy(unittest.TestCase):
    def test_tie_lowest_id(self):
        for dtype in (torch.float32, torch.float16):
            self.assertEqual(greedy_argmax(torch.tensor([0, 4, 0, 4, 1], dtype=dtype)), 1)
            self.assertEqual(greedy_argmax(torch.tensor([7, 7, 7], dtype=dtype)), 0)

    def test_returns_python_int(self):
        self.assertIs(type(greedy_argmax(torch.tensor([0.0, 1.0]))), int)


class TestCanary(unittest.TestCase):
    def test_adapter_canary(self):
        canary = json.loads((ROOT / "adapter-canary.json").read_text())
        r = canary["request"]
        model = TableLM(len(r["prompt_ids"]), canary["next_token_logits"])
        engine = make_engine(context(model), "optimized")
        log = run_steps(engine, {0: [dict(r)]})
        tokens = [t for step in log for (_, t) in step]
        # Includes an argmax tie (2 vs 6 -> 2) and EOS (0) that must not stop generation.
        self.assertEqual(tokens, canary["expected_token_ids"])


class TestSchedule(unittest.TestCase):
    def test_step_order_and_chunks(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "baseline")
        a = req("A", [1, 2, 3], 3)
        b = req("B", [2] + [5] * 199, 2)
        log = run_steps(engine, {0: [a, b]})
        self.assertEqual([[r for r, _ in s] for s in log],
                         [["A"], ["A"], ["A", "B"], ["B"]])
        # (request first token, n input tokens) for each forward, in order.
        self.assertEqual(model.calls, [(1, 3),            # step 0: A final prefill
                                       (1, 1), (2, 128),  # step 1: A decode, B chunk 1
                                       (1, 1), (2, 72),   # step 2: A decode, B final chunk
                                       (2, 1)])           # step 3: B decode

    def test_decodes_in_admission_order_then_one_prefill(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "baseline")
        reqs = [req(f"r{i}", [10 + i] * 5, 4) for i in range(3)]
        log = run_steps(engine, {0: reqs[:1], 1: reqs[1:]})
        # step0: r0 prefill | step1: r0 dec, r1 prefill | step2: r0, r1 dec, r2 prefill
        # step3: r0 (last), r1, r2 dec | step4: r1 (last), r2 dec | step5: r2 (last)
        self.assertEqual([[r for r, _ in s] for s in log],
                         [["r0"], ["r0", "r1"], ["r0", "r1", "r2"], ["r0", "r1", "r2"],
                          ["r1", "r2"], ["r2"]])
        self.assertEqual(model.calls[:5], [(10, 5), (10, 1), (11, 5), (10, 1), (11, 1)])

    def test_fifo_and_max_active(self):
        model = FakeCausalLM()
        ctx = context(model, max_active=8)
        engine = make_engine(ctx, "baseline")
        reqs = [req(f"r{i}", [i + 1] * 3, 5) for i in range(11)]
        first_seen, peak_active, step = [], 0, 0
        pending = {0: reqs}
        while True:
            em = []
            engine.step(pending.pop(step, []), lambda r, t: em.append(r))
            peak_active = max(peak_active, len(engine.active))
            for r in em:
                if r not in first_seen:
                    first_seen.append(r)
            step += 1
            if engine.idle:
                break
        self.assertLessEqual(peak_active, 8)
        self.assertEqual(first_seen, [r["request_id"] for r in reqs])

    def test_budget_eos_and_single_token(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "baseline")
        reqs = [req("one", [3], 1), req("long", [4] * 129, 64), req("mid", [9] * 128, 17)]
        log = run_steps(engine, {0: reqs})
        out = {}
        for step in log:
            per_step = {}
            for r, t in step:
                out.setdefault(r, []).append(t)
                per_step[r] = per_step.get(r, 0) + 1
            self.assertTrue(all(v <= 1 for v in per_step.values()))
        self.assertEqual({k: len(v) for k, v in out.items()}, {"one": 1, "long": 64, "mid": 17})
        self.assertIn(0, out["long"])  # EOS (id 0) appeared and generation continued


class TestMatchesRunAlone(unittest.TestCase):
    def test_concurrent_equals_isolated(self):
        rng = random.Random(0)
        lengths = [1, 2, 127, 128, 129, 255, 256, 300, 768, 64, 5, 700]
        reqs = [req(f"q{i}", [rng.randrange(1, 64) for _ in range(n)], rng.randint(1, 64))
                for i, n in enumerate(lengths)]
        # Also a repeated prompt and a shared prefix.
        reqs.append(req("dup", reqs[8]["prompt_ids"], 10))
        reqs.append(req("pref", reqs[8]["prompt_ids"][:400] + [1, 2, 3], 12))
        model = FakeCausalLM()
        ref = oracle_tokens(lambda: make_engine(context(FakeCausalLM()), "baseline"), reqs)
        # Independent check of the reference: recompute greedy over the full history.
        for r in reqs:
            hist = list(r["prompt_ids"])
            expect = []
            for _ in range(r["output_tokens"]):
                expect.append(model.next_token(hist))
                hist.append(expect[-1])
            self.assertEqual(ref[r["request_id"]], expect, r["request_id"])
        engine = make_engine(context(model), "baseline")
        staggered = {0: reqs[:4], 3: reqs[4:9], 7: reqs[9:]}
        got = {}
        for step in run_steps(engine, staggered):
            for r, t in step:
                got.setdefault(r, []).append(t)
        self.assertEqual(got, ref)


if __name__ == "__main__":
    unittest.main()
