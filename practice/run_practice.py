"""Practice replay: warmup + N timed trials per (workload, variant), raw JSON out.

Development:  python -m practice.run_practice --trials 1 --variants baseline
M1 check:     python -m practice.run_practice --trials 1 --variants baseline,batched_decode
M2 check:     python -m practice.run_practice --trials 1 --variants baseline,batched_decode,batched_prefill
M3 check:     python -m practice.run_practice --trials 1 --variants batched_prefill,chunk64,chunk256
M6 check:     python -m practice.run_practice --trials 1 --variants batched_prefill,speculative_decode
Final:        python -m practice.run_practice --trials 3

Exactness is always measured against practice/reference.py, an implementation
independent of the engine. It is never taken from a candidate variant's output.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from practice.metrics import exact_fraction, median_summary, trial_metrics  # noqa: E402
from practice.reference import ReferenceStore, reference_meta  # noqa: E402
from practice.replay import replay  # noqa: E402

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
WARMUP = [
    {"request_id": "warmup-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warmup-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


def load_context(device: str, dtype_name: str, model_path: str | None):
    import torch
    from transformers import Qwen2ForCausalLM

    dtype = {"float16": torch.float16, "float32": torch.float32}[dtype_name]
    src = model_path or TARGET
    kwargs = {} if model_path else {"revision": TARGET_REVISION}
    model = Qwen2ForCausalLM.from_pretrained(src, dtype=dtype, attn_implementation="sdpa", **kwargs)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos = model.config.eos_token_id
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    return SimpleNamespace(target=model, device=device, eos_id=int(eos), max_active=8)


def environment(device: str, dtype_name: str, model_path: str | None) -> dict:
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    official = (gpu.split()[-1] == "T4" and dtype_name == "float16" and model_path is None
                and torch.__version__ == "2.12.0+cu126" and transformers.__version__ == "5.15.1")
    return {"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION, "target": TARGET, "dtype": dtype_name,
            "cuda": torch.version.cuda, "official_environment": official}


def timed_trial(make, fixture: list[dict], pressure: bool, device: str) -> dict:
    import torch

    engine = make()                      # fresh engine state, outside the timed region
    gc.collect()
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    result = replay(engine, fixture, pressure=pressure)
    peak = None
    if cuda:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
    record = {"peak_allocated_mib": peak, "token_ids": result["token_ids"],
              "scheduled_arrival_ms": result["scheduled_arrival_ms"],
              "commit_ms": result["commit_ms"]}
    extra = {"trigger_ms": result["trigger_ms"], "steps": result["steps"],
             "steady_ids": result["steady_ids"], "engine_counters": engine.final_counters()}
    return record, extra


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json",
                    help="output of benchmark/prepare_inputs.py")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--trials", type=int, default=3, help="1 for development, 3 for final runs")
    ap.add_argument("--workloads", default="burst,pressure")
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                    help="float16 is the pinned precision; float32 only for CPU debugging")
    ap.add_argument("--model-path", default=None, help="local checkpoint dir (debug only)")
    ap.add_argument("--reference-cache", type=Path, default=ROOT / "results" / "reference-cache.json",
                    help="stored reference outputs, reused only when model/precision/impl/inputs match")
    ap.add_argument("--no-reference-cache", action="store_true",
                    help="compute reference outputs fresh and do not store them")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip exactness entirely (exact_fraction is null; no fallback reference)")
    ap.add_argument("--resume", action="store_true",
                    help="keep completed (workload, variant) entries from an existing --out file "
                         "with the same environment and trial count, and run only the rest")
    args = ap.parse_args(argv)

    from submission import make_engine
    from two_clocks.variants import validate_variants

    # ---- cheap validation before any model load or inference -------------
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    problems = []
    try:
        validate_variants(variants)
    except ValueError as e:
        problems.append(str(e))
    if not variants or len(set(variants)) != len(variants):
        problems.append(f"--variants must be non-empty and without duplicates: {variants}")
    bad_wl = [w for w in workloads if w not in ("burst", "pressure")]
    if not workloads or bad_wl or len(set(workloads)) != len(workloads):
        problems.append(f"--workloads must be burst and/or pressure without duplicates: {workloads}")
    if args.trials < 1:
        problems.append("--trials must be >= 1")
    if not args.inputs.is_file():
        problems.append(f"{args.inputs} not found. Run: python benchmark/prepare_inputs.py --out {args.inputs}")
    if problems:
        for msg in problems:
            print(f"error: {msg}", file=sys.stderr)
        return 2
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    missing = [w for w in workloads if w not in inputs]
    if missing:
        print(f"error: workloads {missing} not in {args.inputs}", file=sys.stderr)
        return 2

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available: refusing to produce GPU timings. "
              "Use --device cpu only for functional debugging.", file=sys.stderr)
        return 2

    context = load_context(args.device, args.dtype, args.model_path)
    env = environment(args.device, args.dtype, args.model_path)
    if not env["official_environment"]:
        print(f"WARNING: not the official T4/FP16/pinned environment: {env}", file=sys.stderr)

    out = {"environment": env,
           "config": {"trials": args.trials, "prefill_chunk": 128, "reference_chunk": 128,
                      "max_active": context.max_active, "device": args.device,
                      "inputs": args.inputs.name},
           "workloads": {}}
    from two_clocks.variants import VARIANTS, describe_variant

    # What a completed measurement depends on; --resume reuses an entry only if all match.
    ref_meta = None if args.no_reference else portable_reference_meta(env)
    known_wl = [w for w in ("burst", "pressure") if w in inputs]
    fingerprints = {
        "engine_impl": source_fingerprint([ROOT / "submission.py", *sorted((ROOT / "two_clocks").glob("*.py"))]),
        "driver_impl": source_fingerprint([ROOT / "practice" / "replay.py", ROOT / "practice" / "metrics.py",
                                           ROOT / "practice" / "run_practice.py"]),
        "warmup": json_fingerprint(WARMUP),
        "inputs": {w: json_fingerprint(inputs[w]) for w in known_wl},
    }
    config_fp_cache: dict[str, str] = {}

    def config_fp(name: str) -> str | None:
        """Fingerprint of a variant's configuration, built on a null CPU context
        (no model, no GPU) and only for variants that are requested or resumed."""
        if name not in VARIANTS:
            return None
        if name not in config_fp_cache:
            config_fp_cache[name] = json_fingerprint(describe_variant(name, context.max_active))
        return config_fp_cache[name]
    out["fingerprints"] = fingerprints
    previous = {}
    if args.resume:
        previous = load_previous(args.out, {"environment": env, "trials": args.trials,
                                            "fingerprints": fingerprints, "reference_meta": ref_meta,
                                            "config_fp": config_fp})
    # Compatible completed entries go into the output before the first save, so
    # an early failure in this run cannot drop them from disk.
    out["workloads"] = {wl: dict(entries) for wl, entries in previous.items()}

    def save() -> None:
        """Atomic write; called only between timed replays."""
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(args.out.name + ".tmp")
        tmp.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)

    store = None
    if not args.no_reference:
        store = ReferenceStore(None if args.no_reference_cache else args.reference_cache, ref_meta)
        if store.invalidated:
            print("reference cache metadata differs: recomputing reference outputs", file=sys.stderr)
        out["reference"] = {"meta": store.meta, "per_workload": {}}

    failures = []
    from two_clocks import draft as draft_models
    from two_clocks.variants import uses_draft
    run_order = [(wl, v) for wl in workloads for v in variants]
    for wl in workloads:
        fixture = inputs[wl]
        pressure = wl == "pressure"
        out["workloads"].setdefault(wl, {})
        reference, ref_kind = None, None
        if store is not None:
            hits, misses = store.hits, store.misses
            reference = store.outputs(context.target, args.device, fixture)
            store.save()
            ref_kind = store.meta["reference_impl"]
            out["reference"]["per_workload"][wl] = {
                "token_ids": reference, "cache_hits": store.hits - hits,
                "computed": store.misses - misses}
        save()
        for variant in variants:
            done = previous.get(wl, {}).get(variant)
            if done is not None:
                out["workloads"][wl][variant] = done
                print(f"[{wl}/{variant}] kept {len(done['trials'])} completed trial(s) from {args.out}")
                save()
                continue
            make = lambda v=variant: make_engine(context, v)  # noqa: E731
            entry = {"config": None, "config_fingerprint": config_fp(variant), "status": "running",
                     "trials": [], "trial_metrics": [], "trial_info": [], "summary_median": None,
                     "exactness_reference": ref_kind}
            out["workloads"][wl][variant] = entry
            try:
                warm = make()
                entry["config"] = warm.describe()
                replay(warm, WARMUP, pressure=False)          # warmup, untimed
                del warm
                for i in range(args.trials):
                    record, extra = timed_trial(make, fixture, pressure, args.device)
                    # Everything below runs after the replay's clock has stopped.
                    m = trial_metrics(record, extra["steady_ids"] if pressure else None)
                    m["exact_fraction"] = (exact_fraction(record["token_ids"], reference)
                                           if reference is not None else None)
                    m.update({f"engine_{k}": v for k, v in extra["engine_counters"].items()})
                    entry["trials"].append(record)
                    entry["trial_metrics"].append(m)
                    entry["trial_info"].append(extra)
                    entry["summary_median"] = median_summary(entry["trial_metrics"])
                    save()
                    print(f"[{wl}/{variant} trial {i + 1}/{args.trials}] "
                          + ("exact=n/a " if m["exact_fraction"] is None
                             else f"exact={m['exact_fraction']:.3f} ")
                          + f"ttft_p95={m['ttft_p95_ms']:.1f}ms "
                          + (f"worst_gap_p95={m['pressure_worst_gap_p95_ms']:.1f}ms " if pressure else "")
                          + f"makespan={m['makespan_ms']:.1f}ms tok/s={m['output_tokens_per_s']:.1f} "
                          + f"fwd={m['engine_target_forwards']} "
                          f"dec_batch_avg={m['engine_decode_batch_size_avg']:.2f} "
                          f"pre_batch_avg={m['engine_prefill_batch_size_avg']:.2f} "
                          + (f"peak={m['peak_allocated_mib']:.0f}MiB" if m["peak_allocated_mib"] else ""),
                          flush=True)
                entry["status"] = "complete"
            except Exception as e:  # keep completed trials; record the failure; go on
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {e}"
                failures.append(f"{wl}/{variant}: {entry['error']}")
                print(f"[{wl}/{variant}] FAILED after {len(entry['trials'])} trial(s): {entry['error']}",
                      file=sys.stderr, flush=True)
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
            save()
            # A cached draft model stays resident only while the next variant needs it, so a
            # variant without speculation never has the draft's weights in its peak memory.
            nxt = run_order.index((wl, variant)) + 1
            if nxt >= len(run_order) or not uses_draft(run_order[nxt][1]):
                draft_models.release_cached()
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    print(f"wrote {args.out}")
    if failures:
        print("failed experiments:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


def portable_reference_meta(env: dict) -> dict:
    """reference_meta(), with the reference source hashed with line endings normalised.

    reference.py hashes its own raw bytes, so a Windows checkout (CRLF) got a
    different hash from Colab/Linux and never reused a valid cache. The
    normalised hash equals the raw hash of the committed (LF) file, so caches
    made on Colab stay valid; any real content change still changes it.
    """
    meta = reference_meta(env)
    src = (ROOT / "practice" / "reference.py").read_bytes().replace(b"\r\n", b"\n")
    meta["reference_impl_sha256"] = hashlib.sha256(src).hexdigest()
    return meta


def json_fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_fingerprint(paths: list[Path]) -> str:
    """Hash of source files (path + content, CRLF normalised so checkouts agree)."""
    h = hashlib.sha256()
    for path in paths:
        h.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def load_previous(path: Path, expected: dict) -> dict:
    """Completed, compatible entries from an earlier run, as {workload: {variant: entry}}.

    Run-level checks: environment, trial count, engine and driver source
    fingerprints, warmup, and independent-reference metadata. Per workload:
    input-content fingerprint. Per entry: status complete, the full trial
    count, and the variant configuration fingerprint. Anything else is rerun.
    """
    def reject(why: str) -> dict:
        print(f"--resume: not reusing {path}: {why}; starting fresh", file=sys.stderr)
        return {}
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return reject("not valid JSON")
    fp_old, fp_new = data.get("fingerprints") or {}, expected["fingerprints"]
    checks = [
        ("environment", data.get("environment") == expected["environment"]),
        ("trial count", data.get("config", {}).get("trials") == expected["trials"]),
        ("engine implementation", fp_old.get("engine_impl") == fp_new["engine_impl"]),
        ("driver implementation", fp_old.get("driver_impl") == fp_new["driver_impl"]),
        ("warmup configuration", fp_old.get("warmup") == fp_new["warmup"]),
        ("reference metadata",
         (data.get("reference") or {}).get("meta") == expected["reference_meta"]),
    ]
    bad = [name for name, ok in checks if not ok]
    if bad:
        return reject("different " + ", ".join(bad))
    kept = {}
    for wl, variants in data.get("workloads", {}).items():
        if fp_old.get("inputs", {}).get(wl) != fp_new["inputs"].get(wl):
            print(f"--resume: {wl}: input content changed; rerunning its variants", file=sys.stderr)
            continue
        for name, entry in variants.items():
            why = None
            if entry.get("status") != "complete":
                why = f"status {entry.get('status')!r}"
            elif len(entry.get("trials", [])) != expected["trials"]:
                why = "incomplete trials"
            elif entry.get("config_fingerprint") != expected["config_fp"](name):
                why = "variant configuration changed or unknown"
            if why:
                print(f"--resume: {wl}/{name}: {why}; will rerun if requested", file=sys.stderr)
            else:
                kept.setdefault(wl, {})[name] = entry
    return kept


if __name__ == "__main__":
    sys.exit(main())
