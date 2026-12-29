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

from practice.reference import reference_generate  # noqa: E402
from submission import make_engine  # noqa: E402
from tests.fake_model import FakeCausalLM, TableLM, context  # noqa: E402
from two_clocks import greedy_argmax  # noqa: E402

VARIANTS = ("baseline", "batched_decode", "batched_prefill", "chunk64", "chunk256", "adaptive_chunk",
            "dual_clock", "dual_clock_balanced")


def req(rid, prompt, n, t=0.0):
    return {"request_id": rid, "arrival_ms": t, "prompt_ids": list(prompt), "output_tokens": n}


def run_steps(engine, arrivals_by_step, max_steps=10_000, on_step=None):
    """Drive an engine; returns list of per-step emission lists."""
    log = []
    for i in range(max_steps):
        emitted = []
        engine.step(arrivals_by_step.get(i, []), lambda r, t: emitted.append((r, t)))
        log.append(emitted)
        if on_step:
            on_step(engine)
        if engine.idle and i >= max(arrivals_by_step, default=0):
            return log
    raise AssertionError("engine did not finish")


def collect(log):
    out = {}
    for step in log:
        for r, t in step:
            out.setdefault(r, []).append(t)
    return out


class TestGreedy(unittest.TestCase):
    def test_tie_lowest_id(self):
        for dtype in (torch.float32, torch.float16):
            self.assertEqual(greedy_argmax(torch.tensor([0, 4, 0, 4, 1], dtype=dtype)), 1)
            self.assertEqual(greedy_argmax(torch.tensor([7, 7, 7], dtype=dtype)), 0)
            batch = torch.tensor([[0, 3, 3], [5, 5, 1]], dtype=dtype)
            self.assertEqual(torch.argmax(batch, dim=-1).tolist(), [1, 0])  # batched path

    def test_returns_python_int(self):
        self.assertIs(type(greedy_argmax(torch.tensor([0.0, 1.0]))), int)


class TestCanary(unittest.TestCase):
    def test_adapter_canary(self):
        canary = json.loads((ROOT / "adapter-canary.json").read_text())
        r = canary["request"]
        for variant in ("optimized", "ablation") + VARIANTS:
            model = TableLM(len(r["prompt_ids"]), canary["next_token_logits"])
            log = run_steps(make_engine(context(model), variant), {0: [dict(r)]})
            # Includes an argmax tie (2 vs 6 -> 2) and EOS (0) that must not stop generation.
            self.assertEqual(collect(log)["adapter-canary"], canary["expected_token_ids"], variant)


class TestBaselineSchedule(unittest.TestCase):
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


class TestCommonBehaviour(unittest.TestCase):
    """Properties every variant must keep."""

    def test_fifo_and_max_active(self):
        for variant in VARIANTS:
            engine = make_engine(context(FakeCausalLM(), max_active=8), variant)
            reqs = [req(f"r{i}", [i + 1] * 3, 5) for i in range(11)]
            first_seen, peak = [], [0]

            def watch(e):
                peak[0] = max(peak[0], len(e.active))
            for step in run_steps(engine, {0: reqs}, on_step=watch):
                for r, _ in step:
                    if r not in first_seen:
                        first_seen.append(r)
            self.assertLessEqual(peak[0], 8, variant)
            self.assertEqual(first_seen, [r["request_id"] for r in reqs], variant)

    def test_budget_eos_and_single_token(self):
        for variant in VARIANTS:
            engine = make_engine(context(FakeCausalLM()), variant)
            reqs = [req("one", [3], 1), req("long", [4] * 129, 64), req("mid", [9] * 128, 17)]
            log = run_steps(engine, {0: reqs})
            for step in log:
                names = [r for r, _ in step]
                self.assertEqual(len(names), len(set(names)))   # <= 1 commit per request per step
            out = collect(log)
            self.assertEqual({k: len(v) for k, v in out.items()},
                             {"one": 1, "long": 64, "mid": 17}, variant)
            self.assertIn(0, out["long"])  # EOS (id 0) appeared and generation continued


def mixed_workload(seed=0):
    rng = random.Random(seed)
    lengths = [1, 2, 127, 128, 129, 255, 256, 300, 768, 64, 5, 700]
    reqs = [req(f"q{i}", [rng.randrange(1, 64) for _ in range(n)], rng.randint(1, 64))
            for i, n in enumerate(lengths)]
    reqs.append(req("dup", reqs[8]["prompt_ids"], 10))                       # repeated prompt
    reqs.append(req("pref", reqs[8]["prompt_ids"][:400] + [1, 2, 3], 12))    # shared prefix
    reqs.append(req("tiny", [7], 1))
    return reqs


class TestExactness(unittest.TestCase):
    def test_reference_matches_ground_truth(self):
        model = FakeCausalLM()
        for r in mixed_workload():
            self.assertEqual(reference_generate(model, r["prompt_ids"], r["output_tokens"], "cpu"),
                             model.generate_alone(r["prompt_ids"], r["output_tokens"]))

    def test_variants_match_ground_truth_with_dynamic_arrivals(self):
        reqs = mixed_workload()
        truth = {r["request_id"]: FakeCausalLM().generate_alone(r["prompt_ids"], r["output_tokens"])
                 for r in reqs}
        staggered = {0: reqs[:4], 3: reqs[4:9], 7: reqs[9:13], 40: reqs[13:]}
        logs = {}
        for variant in VARIANTS:
            logs[variant] = run_steps(make_engine(context(FakeCausalLM()), variant), staggered)
            self.assertEqual(collect(logs[variant]), truth, variant)
        # Same scheduling: identical per-step emission order (same commits, same steps).
        self.assertEqual(logs["baseline"], logs["batched_decode"])


class TestBatchedDecode(unittest.TestCase):
    def test_one_forward_per_decode_step(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "batched_decode")
        reqs = [req(f"r{i}", [10 + i] * (5 + 40 * i), 4) for i in range(3)]
        log = run_steps(engine, {0: reqs[:1], 1: reqs[1:]})
        self.assertEqual([[r for r, _ in s] for s in log],
                         [["r0"], ["r0", "r1"], ["r0", "r1", "r2"], ["r0", "r1", "r2"],
                          ["r1", "r2"], ["r2"]])
        self.assertEqual(model.calls, [
            (10, 5),                                  # step0: r0 prefill
            (10, 1), (11, 45),                        # step1: batch of one -> single path; r1 prefill
            ((10, 11), 1), (12, 85),                  # step2: batched decode (r0, r1); r2 prefill
            ((10, 11, 12), 1),                        # step3: r0 finishes inside the batch
            ((11, 12), 1),                            # step4: r1 finishes
            (12, 1),                                  # step5: r2 alone
        ])
        c = engine.final_counters()
        self.assertEqual(c["target_forwards"], len(model.calls))
        self.assertEqual(c["decode_batches"], 5)
        self.assertEqual(c["decoded_tokens"], 9)
        self.assertAlmostEqual(c["decode_batch_size_avg"], 9 / 5)
        self.assertEqual(c["max_decode_batch"], 3)
        self.assertIn("pack_host_ms", c)

    def test_caches_stay_unpadded_and_lengths_track(self):
        for variant in ("batched_decode", "batched_prefill", "chunk64", "chunk256", "adaptive_chunk",
                        "dual_clock", "dual_clock_balanced"):
            self._check_unpadded(variant)

    def _check_unpadded(self, variant):
        engine = make_engine(context(FakeCausalLM()), variant)
        reqs = mixed_workload(1)

        def check(e):
            for r in e.active:
                if r.cache is None:
                    continue
                self.assertEqual(r.cache.get_seq_length(), r.kv_len, r.request_id)
                for layer in r.cache.layers:
                    self.assertEqual(layer.keys.shape[0], 1)          # own batch row only
                    self.assertTrue(bool((layer.keys > 0).all()))     # no zero padding inside
                expect = r.prefill_pos + max(0, len(r.emitted) - 1)
                self.assertEqual(r.kv_len, expect, r.request_id)
        run_steps(engine, {0: reqs[:8], 5: reqs[8:]}, on_step=check)

    def test_fewer_forwards_than_baseline(self):
        reqs = [req(f"s{i}", [i + 1] * 128, 48) for i in range(4)] + \
               [req(f"p{i}", [i + 9] * 768, 16) for i in range(2)]
        forwards = {}
        for variant in VARIANTS:
            engine = make_engine(context(FakeCausalLM()), variant)
            run_steps(engine, {0: reqs[:4], 6: reqs[4:]})
            forwards[variant] = engine.final_counters()["target_forwards"]
        self.assertLess(forwards["batched_decode"], forwards["baseline"])


class TestBatchedPrefill(unittest.TestCase):
    def test_scheduler_picks_two_oldest_prefills(self):
        from two_clocks.request import Phase, RequestState
        from two_clocks.scheduler import FifoBatchedPrefillScheduler

        def state(i, n, phase, pos=0):
            r = RequestState(f"r{i}", 0.0, [1] * n, 4, seq=i, phase=phase, admit_seq=i)
            r.prefill_pos = pos
            return r
        active = [state(3, 50, Phase.PREFILL), state(0, 10, Phase.DECODE),
                  state(1, 400, Phase.PREFILL, pos=128), state(2, 300, Phase.PREFILL),
                  state(4, 9, Phase.DECODE)]
        plan = FifoBatchedPrefillScheduler(128, 2, 256).plan(active)
        self.assertEqual([r.request_id for r in plan.decodes], ["r0", "r4"])
        self.assertEqual([(c.request.request_id, c.start, c.end) for c in plan.prefills],
                         [("r1", 128, 256), ("r2", 0, 128)])
        self.assertIs(plan.prefill, plan.prefills[0])
        small = FifoBatchedPrefillScheduler(128, 2, 256).plan([state(5, 3, Phase.PREFILL),
                                                               state(6, 1, Phase.PREFILL)])
        self.assertEqual([(c.start, c.end) for c in small.prefills], [(0, 3), (0, 1)])

    def test_step_trace_ragged_chunks_and_counters(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "batched_prefill")
        a, b, c = req("A", [1] * 5, 3), req("B", [2] * 300, 2), req("C", [3] * 130, 2)
        log = run_steps(engine, {0: [a, b, c]})
        self.assertEqual([[r for r, _ in s] for s in log], [["A"], ["A"], ["A", "B", "C"], ["B", "C"]])
        self.assertEqual(model.calls, [
            ((1, 2), 128),               # step0: A[0:5] (final) + B[0:128], both fresh caches
            (1, 1), ((2, 3), 128),       # step1: A decode; B[128:256] + C[0:128] (C fresh, B cached)
            (1, 1), ((2, 3), 44),        # step2: A last decode; B[256:300] + C[128:130], both final
            ((2, 3), 1),                 # step3: B, C batched decode
        ])
        k = engine.final_counters()
        self.assertEqual(k["prefill_forwards"], 3)
        self.assertEqual(k["prefill_chunks"], 6)
        self.assertEqual(k["prefill_tokens"], 5 + 128 + 128 + 128 + 44 + 2)
        self.assertEqual(k["prefill_pad_tokens"], (128 - 5) + 0 + (44 - 2))
        self.assertEqual(k["prefill_kv_pad_tokens"], 0 + 128 + 128)
        self.assertEqual(k["max_prefill_batch"], 2)
        self.assertAlmostEqual(k["prefill_batch_size_avg"], 2.0)
        self.assertAlmostEqual(k["prefill_padding_overhead"], 165 / (435 + 165))
        self.assertEqual(k["target_forwards"], len(model.calls))
        truth = FakeCausalLM()
        for r in (a, b, c):
            self.assertEqual(collect(log)[r["request_id"]],
                             truth.generate_alone(r["prompt_ids"], r["output_tokens"]))

    def test_single_token_requests_finish_inside_batched_prefill(self):
        reqs = [req("x", [4] * 7, 1), req("y", [5] * 200, 1), req("z", [6] * 3, 5)]
        log = run_steps(make_engine(context(FakeCausalLM()), "batched_prefill"), {0: reqs})
        truth = FakeCausalLM()
        self.assertEqual(collect(log), {r["request_id"]: truth.generate_alone(r["prompt_ids"],
                                                                            r["output_tokens"])
                                        for r in reqs})

    def test_baseline_counters_report_unbatched_prefill(self):
        engine = make_engine(context(FakeCausalLM()), "baseline")
        run_steps(engine, {0: [req("a", [1] * 300, 2)]})
        k = engine.final_counters()
        self.assertEqual((k["prefill_forwards"], k["prefill_chunks"], k["prefill_pad_tokens"]), (3, 3, 0))
        self.assertAlmostEqual(k["prefill_batch_size_avg"], 1.0)

    def test_fewer_forwards_than_batched_decode(self):
        reqs = [req(f"b{i}", [i + 1] * n, 24) for i, n in enumerate([128, 512, 512, 256] * 3)]
        forwards = {}
        for variant in ("batched_decode", "batched_prefill"):
            engine = make_engine(context(FakeCausalLM()), variant)
            run_steps(engine, {0: reqs[:4], 3: reqs[4:8], 6: reqs[8:]})
            forwards[variant] = engine.final_counters()["target_forwards"]
        self.assertLess(forwards["batched_prefill"], forwards["batched_decode"])


class TestChunkSizeVariants(unittest.TestCase):
    def test_configs_recorded(self):
        expect = {"batched_prefill": (128, 2, 256), "chunk64": (64, 2, 128), "chunk256": (256, 2, 512),
                  "baseline": (128, 1, 128), "batched_decode": (128, 1, 128)}
        for variant, (chunk, reqs, budget) in expect.items():
            d = make_engine(context(FakeCausalLM()), variant).describe()
            self.assertEqual((d["prefill_chunk"], d["max_prefill_requests"], d["max_prefill_tokens"]),
                             (chunk, reqs, budget), variant)
        self.assertEqual(make_engine(context(FakeCausalLM()), "chunk64").describe()["decode"], "batched")

    def test_unknown_variant_rejected(self):
        from two_clocks.variants import validate_variants
        validate_variants(["chunk64", "chunk256", "batched_prefill"])
        with self.assertRaises(ValueError) as cm:
            validate_variants(["chunk64", "chunk128", "nope"])
        self.assertIn("chunk128", str(cm.exception))
        self.assertIn("nope", str(cm.exception))

    def test_chunk64_trace(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "chunk64")
        a, b = req("A", [1] * 150, 2), req("B", [2] * 70, 2)
        log = run_steps(engine, {0: [a, b]})
        self.assertEqual(model.calls, [
            ((1, 2), 64),                # step0: A[0:64] + B[0:64]   (128-token budget)
            ((1, 2), 64),                # step1: A[64:128] + B[64:70] (final for B -> B0)
            (2, 1), (1, 22),             # step2: B decode (B finishes); A[128:150] alone (final -> A0)
            (1, 1),                      # step3: A decode (A finishes)
        ])
        self.assertEqual([[r for r, _ in s] for s in log], [[], ["B"], ["B", "A"], ["A"]])
        k = engine.final_counters()
        self.assertEqual((k["prefill_forwards"], k["prefill_chunks"], k["prefill_tokens"]), (3, 5, 220))
        self.assertEqual(k["prefill_pad_tokens"], 64 - 6)

    def test_chunk256_trace(self):
        model = FakeCausalLM()
        engine = make_engine(context(model), "chunk256")
        a, b, c = req("A", [1] * 768, 1), req("B", [2] * 300, 3), req("C", [3] * 10, 2)
        log = run_steps(engine, {0: [a, b, c]})
        self.assertEqual(model.calls[:3], [
            ((1, 2), 256),               # step0: A[0:256] + B[0:256]  (512-token budget)
            ((1, 2), 256),               # step1: A[256:512] + B[256:300] (B final)
            (2, 1),                      # step2: B decode, then A[512:768] (final) + C[0:10]
        ])
        self.assertEqual(model.calls[3], ((1, 3), 256))
        k = engine.final_counters()
        self.assertEqual(k["max_prefill_batch"], 2)
        self.assertLessEqual(k["prefill_tokens"], 512 * k["prefill_forwards"])
        truth = FakeCausalLM()
        self.assertEqual(collect(log), {r["request_id"]: truth.generate_alone(r["prompt_ids"],
                                                                            r["output_tokens"])
                                        for r in (a, b, c)})

    def test_budget_never_exceeded(self):
        for variant, budget in (("chunk64", 128), ("chunk256", 512), ("batched_prefill", 256)):
            model = FakeCausalLM()
            run_steps(make_engine(context(model), variant), {0: mixed_workload(2)})
            prefill_rows = [c for c in model.calls if c[1] > 1]
            for firsts, t in prefill_rows:
                rows = len(firsts) if isinstance(firsts, tuple) else 1
                self.assertLessEqual(rows, 2, variant)
                self.assertLessEqual(t, budget // 2, variant)   # per-request chunk cap


if __name__ == "__main__":
    unittest.main()
