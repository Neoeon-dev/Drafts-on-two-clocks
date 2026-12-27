"""Practice replay: warmup + N timed trials per (workload, variant), raw JSON out.

Development:  python -m practice.run_practice --trials 1 --variants baseline
M1 check:     python -m practice.run_practice --trials 1 --variants baseline,batched_decode
M2 check:     python -m practice.run_practice --trials 1 --variants baseline,batched_decode,batched_prefill
Final:        python -m practice.run_practice --trials 3

Exactness is always measured against practice/reference.py, an implementation
independent of the engine. It is never taken from a candidate variant's output.
"""
from __future__ import annotations

import argparse
import gc
import json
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
    args = ap.parse_args(argv)

    import torch
    from submission import make_engine

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available: refusing to produce GPU timings. "
              "Use --device cpu only for functional debugging.", file=sys.stderr)
        return 2
    if not args.inputs.is_file():
        print(f"{args.inputs} not found. Run: python benchmark/prepare_inputs.py --out {args.inputs}",
              file=sys.stderr)
        return 2

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    context = load_context(args.device, args.dtype, args.model_path)
    env = environment(args.device, args.dtype, args.model_path)
    if not env["official_environment"]:
        print(f"WARNING: not the official T4/FP16/pinned environment: {env}", file=sys.stderr)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    out = {"environment": env,
           "config": {"trials": args.trials, "prefill_chunk": 128, "max_active": context.max_active,
                      "device": args.device, "inputs": args.inputs.name},
           "workloads": {}}

    store = None
    if not args.no_reference:
        store = ReferenceStore(None if args.no_reference_cache else args.reference_cache,
                               reference_meta(env))
        if store.invalidated:
            print("reference cache metadata differs: recomputing reference outputs", file=sys.stderr)
        out["reference"] = {"meta": store.meta, "per_workload": {}}

    for wl in workloads:
        fixture = inputs[wl]
        pressure = wl == "pressure"
        out["workloads"][wl] = {}
        reference, ref_kind = None, None
        if store is not None:
            hits, misses = store.hits, store.misses
            reference = store.outputs(context.target, args.device, fixture)
            store.save()
            ref_kind = store.meta["reference_impl"]
            out["reference"]["per_workload"][wl] = {
                "token_ids": reference, "cache_hits": store.hits - hits,
                "computed": store.misses - misses}
        for variant in variants:
            make = lambda v=variant: make_engine(context, v)  # noqa: E731
            replay(make(), WARMUP, pressure=False)            # warmup, untimed
            trials, metrics, extras = [], [], []
            for i in range(args.trials):
                record, extra = timed_trial(make, fixture, pressure, args.device)
                m = trial_metrics(record, extra["steady_ids"] if pressure else None)
                m["exact_fraction"] = (exact_fraction(record["token_ids"], reference)
                                       if reference is not None else None)
                m.update({f"engine_{k}": v for k, v in extra["engine_counters"].items()})
                trials.append(record)
                metrics.append(m)
                extras.append(extra)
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
            out["workloads"][wl][variant] = {
                "trials": trials, "trial_metrics": metrics, "trial_info": extras,
                "summary_median": median_summary(metrics), "exactness_reference": ref_kind}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
