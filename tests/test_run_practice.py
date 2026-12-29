"""Practice runner reliability: upfront validation, incremental saves, resume. CPU only."""
from __future__ import annotations

import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import practice.run_practice as rp  # noqa: E402
from tests.fake_model import FakeCausalLM, context  # noqa: E402

ENV = {"gpu": "cpu-fake", "torch": "n/a", "transformers": "n/a", "target": rp.TARGET,
       "dtype": "fake", "target_revision": rp.TARGET_REVISION, "official_environment": False}


def tiny_inputs(path: Path) -> None:
    rng = random.Random(0)

    def r(rid, n, out, t, steady=False):
        return {"request_id": rid, "arrival_ms": t, "prompt_ids": [rng.randrange(1, 64) for _ in range(n)],
                "output_tokens": out, "steady": steady}
    path.write_text(json.dumps({
        "burst": [r("b0", 40, 3, 0), r("b1", 150, 3, 0), r("b2", 9, 2, 5)],
        "pressure": [r(f"s{i}", 20, 12, 0, True) for i in range(4)] + [r("p0", 200, 3, 0)],
    }))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.inputs = self.dir / "inputs.json"
        tiny_inputs(self.inputs)
        self.out = self.dir / "out.json"
        self.loads = 0

        def fake_load(*_):
            self.loads += 1
            return context(FakeCausalLM(), 8)
        self.patches = [mock.patch.object(rp, "load_context", fake_load),
                        mock.patch.object(rp, "environment", lambda *a: dict(ENV))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def run_main(self, *extra):
        argv = ["--device", "cpu", "--trials", "2", "--inputs", str(self.inputs),
                "--out", str(self.out), "--reference-cache", str(self.dir / "ref.json"), *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = rp.main(argv)
        return code, err.getvalue()


class TestValidation(RunnerTest):
    def test_bad_variant_rejected_before_model_load(self):
        code, err = self.run_main("--variants", "batched_prefill,chunk128,bogus")
        self.assertEqual(code, 2)
        self.assertIn("chunk128", err)
        self.assertEqual(self.loads, 0)
        self.assertFalse(self.out.exists())

    def test_other_bad_arguments(self):
        for extra in (["--variants", "chunk64,chunk64"], ["--workloads", "burst,other"],
                      ["--trials", "0"]):
            code, _ = self.run_main(*extra)
            self.assertEqual(code, 2, extra)
        self.assertEqual(self.loads, 0)


class TestIncrementalSave(RunnerTest):
    def test_completed_trials_survive_a_failure(self):
        real = rp.timed_trial
        calls = {"n": 0}

        def flaky(make, fixture, pressure, device):
            calls["n"] += 1
            if calls["n"] == 4:                       # chunk256's 2nd burst trial
                raise RuntimeError("simulated CUDA OOM")
            return real(make, fixture, pressure, device)
        with mock.patch.object(rp, "timed_trial", flaky):
            code, err = self.run_main("--variants", "chunk64,chunk256")
        self.assertEqual(code, 1)
        self.assertIn("simulated CUDA OOM", err)
        data = json.loads(self.out.read_text())
        burst = data["workloads"]["burst"]
        self.assertEqual((burst["chunk64"]["status"], len(burst["chunk64"]["trials"])), ("complete", 2))
        self.assertEqual((burst["chunk256"]["status"], len(burst["chunk256"]["trials"])), ("failed", 1))
        self.assertIn("simulated CUDA OOM", burst["chunk256"]["error"])
        # The run continued with the next workload.
        self.assertEqual(data["workloads"]["pressure"]["chunk256"]["status"], "complete")
        # Required raw trial fields and recorded configuration.
        trial = burst["chunk64"]["trials"][0]
        self.assertEqual(set(trial), {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"})
        self.assertEqual(burst["chunk256"]["config"]["prefill_chunk"], 256)
        self.assertEqual(burst["chunk64"]["config"]["max_prefill_tokens"], 128)
        self.assertEqual(data["config"]["reference_chunk"], 128)
        self.assertEqual(burst["chunk64"]["summary_median"]["exact_fraction"], 1.0)
        self.assertFalse(self.out.with_name(self.out.name + ".tmp").exists())

    def test_saved_after_each_trial(self):
        snapshots = []
        real_replace = rp.os.replace

        def spy(src, dst):
            real_replace(src, dst)
            snapshots.append(json.loads(Path(dst).read_text()))
        with mock.patch.object(rp.os, "replace", spy):
            code, _ = self.run_main("--variants", "batched_prefill", "--workloads", "burst")
        self.assertEqual(code, 0)
        counts = [len(s["workloads"].get("burst", {}).get("batched_prefill", {}).get("trials", []))
                  for s in snapshots]
        self.assertIn(1, counts)                      # a save happened between the two trials
        self.assertEqual(counts[-1], 2)

    def test_resume_keeps_completed_entries(self):
        self.run_main("--variants", "batched_prefill,chunk64", "--workloads", "burst")
        first = json.loads(self.out.read_text())["workloads"]["burst"]
        calls = {"n": 0}
        real = rp.timed_trial

        def counting(*a):
            calls["n"] += 1
            return real(*a)
        with mock.patch.object(rp, "timed_trial", counting):
            code, _ = self.run_main("--variants", "batched_prefill,chunk64,chunk256",
                                    "--workloads", "burst", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual(calls["n"], 2)               # only chunk256 ran
        again = json.loads(self.out.read_text())["workloads"]["burst"]
        self.assertEqual(again["chunk64"], first["chunk64"])
        self.assertEqual(len(again["chunk256"]["trials"]), 2)


class TestResumeCompatibility(RunnerTest):
    """--resume reuses an entry only when everything it depends on matches."""

    def first_run(self):
        code, _ = self.run_main("--variants", "batched_prefill,adaptive_chunk", "--workloads", "burst,pressure")
        self.assertEqual(code, 0)
        return json.loads(self.out.read_text())

    def resumed_trials(self, *extra):
        calls = {"n": 0}
        real = rp.timed_trial

        def counting(*a):
            calls["n"] += 1
            return real(*a)
        with mock.patch.object(rp, "timed_trial", counting):
            code, err = self.run_main("--variants", "batched_prefill,adaptive_chunk",
                                      "--workloads", "burst,pressure", "--resume", *extra)
        self.assertEqual(code, 0)
        return calls["n"], err

    def edit_out(self, fn):
        data = json.loads(self.out.read_text())
        fn(data)
        self.out.write_text(json.dumps(data))

    def test_fingerprints_and_configs_recorded(self):
        data = self.first_run()
        self.assertEqual(set(data["fingerprints"]), {"engine_impl", "driver_impl", "warmup", "inputs"})
        self.assertEqual(set(data["fingerprints"]["inputs"]), {"burst", "pressure"})
        entry = data["workloads"]["burst"]["adaptive_chunk"]
        self.assertEqual(entry["config"]["adaptive_policy"]["idle_chunk"], 256)
        self.assertEqual(len(entry["config_fingerprint"]), 64)
        counters = entry["trial_info"][0]["engine_counters"]
        for key in ("adaptive_selected_chunk_hist", "adaptive_processed_chunk_hist",
                    "adaptive_selected_chunk_avg", "adaptive_chunk_transitions",
                    "adaptive_prefill_iters_with_decode", "adaptive_prefill_iters_without_decode"):
            self.assertIn(key, counters)
        self.assertIn("engine_adaptive_selected_chunk_avg", entry["summary_median"])

    def test_compatible_resume_runs_nothing(self):
        self.first_run()
        n, _ = self.resumed_trials()
        self.assertEqual(n, 0)

    def test_input_change_reruns_that_workload_only(self):
        self.first_run()
        data = json.loads(self.inputs.read_text())
        data["pressure"][0]["prompt_ids"][0] += 1
        self.inputs.write_text(json.dumps(data))
        n, err = self.resumed_trials()
        self.assertEqual(n, 2 * 2)                    # 2 variants x 2 trials, pressure only
        self.assertIn("pressure: input content changed", err)

    def test_run_level_mismatches_start_fresh(self):
        cases = {
            "engine implementation": lambda d: d["fingerprints"].__setitem__("engine_impl", "x"),
            "driver implementation": lambda d: d["fingerprints"].__setitem__("driver_impl", "x"),
            "warmup configuration": lambda d: d["fingerprints"].__setitem__("warmup", "x"),
            "reference metadata": lambda d: d["reference"]["meta"].__setitem__("chunk", 64),
            "environment": lambda d: d["environment"].__setitem__("gpu", "other"),
        }
        for why, edit in cases.items():
            self.first_run()
            self.edit_out(edit)
            n, err = self.resumed_trials()
            self.assertEqual(n, 8, why)               # everything reran
            self.assertIn(why, err)

    def test_old_file_without_fingerprints_not_reused(self):
        self.first_run()
        self.edit_out(lambda d: d.pop("fingerprints"))
        n, _ = self.resumed_trials()
        self.assertEqual(n, 8)

    def test_entry_level_mismatches_rerun_only_that_entry(self):
        for edit, why in (
            (lambda e: e.__setitem__("config_fingerprint", "x"), "configuration changed"),
            (lambda e: e.__setitem__("status", "failed"), "status 'failed'"),
            (lambda e: e["trials"].pop(), "incomplete trials"),
            (lambda e: e.pop("status"), "status None"),
        ):
            self.first_run()
            self.edit_out(lambda d: edit(d["workloads"]["burst"]["adaptive_chunk"]))
            n, err = self.resumed_trials()
            self.assertEqual(n, 2, why)
            self.assertIn(why, err)

    def test_kept_entries_saved_before_new_work(self):
        self.first_run()
        before = json.loads(self.out.read_text())["workloads"]["pressure"]["batched_prefill"]

        def boom(*a):
            raise RuntimeError("fails immediately")
        with mock.patch.object(rp, "timed_trial", boom):
            self.run_main("--variants", "batched_prefill,chunk64", "--workloads", "burst,pressure", "--resume")
        data = json.loads(self.out.read_text())
        self.assertEqual(data["workloads"]["pressure"]["batched_prefill"], before)
        self.assertEqual(data["workloads"]["burst"]["chunk64"]["status"], "failed")
        # A compatible entry for a variant not requested this time is preserved too.
        self.assertEqual(data["workloads"]["burst"]["adaptive_chunk"]["status"], "complete")


class TestM5RunnerChanges(RunnerTest):
    def test_driver_fingerprint_covers_run_practice(self):
        self.run_main("--variants", "dual_clock", "--workloads", "burst")
        fp1 = json.loads(self.out.read_text())["fingerprints"]["driver_impl"]
        real = rp.source_fingerprint
        seen = []

        def spy(paths):
            seen.append([p.name for p in paths])
            return real(paths)
        with mock.patch.object(rp, "source_fingerprint", spy):
            self.run_main("--variants", "dual_clock", "--workloads", "burst")
        self.assertIn(["replay.py", "metrics.py", "run_practice.py"], seen)
        self.assertEqual(json.loads(self.out.read_text())["fingerprints"]["driver_impl"], fp1)

    def test_only_requested_or_resumed_variants_are_described(self):
        import two_clocks.variants as tv
        described = []
        real = tv.describe_variant

        def spy(name, max_active=8):
            described.append(name)
            return real(name, max_active)
        with mock.patch.object(tv, "describe_variant", spy):
            self.run_main("--variants", "dual_clock,batched_prefill", "--workloads", "burst")
        self.assertEqual(sorted(set(described)), ["batched_prefill", "dual_clock"])

    def test_describe_variant_needs_no_model(self):
        from two_clocks.variants import describe_variant
        d = describe_variant("dual_clock")
        self.assertEqual(d["engine"], "DualClockEngine")
        self.assertEqual(self.loads, 0)

    def test_dual_clock_entry_and_counters(self):
        code, _ = self.run_main("--variants", "dual_clock")
        self.assertEqual(code, 0)
        data = json.loads(self.out.read_text())
        entry = data["workloads"]["pressure"]["dual_clock"]
        self.assertEqual(entry["status"], "complete")
        self.assertEqual(entry["summary_median"]["exact_fraction"], 1.0)
        self.assertEqual(set(entry["trials"][0]),
                         {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"})
        counters = entry["trial_info"][0]["engine_counters"]
        for k in ("dual_selected_chunk_hist", "dual_processed_chunk_hist", "dual_selected_batch_hist",
                  "dual_decode_only_iterations", "dual_prefill_deferrals", "dual_forced_prefills",
                  "dual_256_selected_while_decoding", "dual_slack_mean_ms", "dual_cost_decode_est_ms_mean",
                  "dual_cost_decode_obs_ms_mean", "dual_cost_prefill_abs_err_ms_mean",
                  "dual_ttft_target_violations", "dual_itl_target_violations"):
            self.assertIn(k, counters)

    def test_dual_clock_balanced_entry_and_counters(self):
        code, _ = self.run_main("--variants", "batched_prefill,dual_clock_balanced")
        self.assertEqual(code, 0)
        data = json.loads(self.out.read_text())
        entry = data["workloads"]["pressure"]["dual_clock_balanced"]
        self.assertEqual(entry["status"], "complete")
        self.assertEqual(entry["summary_median"]["exact_fraction"], 1.0)
        self.assertEqual(set(entry["trials"][0]),
                         {"peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"})
        self.assertEqual(entry["config"]["dual_clock_policy"], "balanced")
        counters = entry["trial_info"][0]["engine_counters"]
        self.assertEqual(counters["dual_prefill_deferrals"], 0)
        for k in ("balanced_fit_decisions", "balanced_fallback_decisions", "balanced_fallback_over_budget",
                  "balanced_overshoot_mean_ms", "balanced_prefill_batch_mean",
                  "balanced_useful_tokens_per_prefill", "balanced_single_prefills",
                  "balanced_batched_prefills", "dual_256_selected_while_decoding"):
            self.assertIn(k, counters)

    def test_portable_reference_meta(self):
        meta = rp.portable_reference_meta(dict(ENV))
        lf = (ROOT / "practice" / "reference.py").read_bytes().replace(b"\r\n", b"\n")
        import hashlib
        self.assertEqual(meta["reference_impl_sha256"], hashlib.sha256(lf).hexdigest())
        crlf_copy = self.dir / "crlf.py"
        crlf_copy.write_bytes(lf.replace(b"\n", b"\r\n"))
        self.assertEqual(hashlib.sha256(crlf_copy.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                         meta["reference_impl_sha256"])


if __name__ == "__main__":
    unittest.main()
