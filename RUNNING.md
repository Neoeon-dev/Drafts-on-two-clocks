# Running the baseline (phase 1)

## Layout

| Path | Role |
| --- | --- |
| `submission.py` | Judge adapter: `make_engine(context, variant)` (`optimized`, `ablation`, `baseline`). |
| `two_clocks/request.py` | Per-request state; each request owns its KV cache. |
| `two_clocks/runner.py` | One-request forward + exact greedy argmax (lowest ID wins ties). |
| `two_clocks/scheduler.py` | Policy: FIFO admission (≤ 8 active), step plan = decodes in admission order, then one 128-token prefill chunk. |
| `two_clocks/engine.py` | Executes plans, emits each token as soon as it is host-ready, budget-only termination. |
| `two_clocks/variants.py` | Variant registry. `optimized`/`ablation` currently alias the baseline. |
| `practice/replay.py` | Timed replay of one trace (arrival release, pressure trigger, callback checks, 90 s deadline). |
| `practice/metrics.py` | TTFT, inter-token latency, pressure worst gap, makespan, throughput, nearest-rank p95. |
| `practice/oracle.py` | Reference tokens: each request run alone with the same chunking. |
| `practice/run_practice.py` | CLI: warmup + N trials per workload/variant → `results/practice.json`. |
| `tests/` | CPU tests (`unittest`); `test_tiny_qwen.py` needs transformers. |

## Colab T4

Select **Runtime → Change runtime type → T4 GPU** first, put this folder at `/content/drafts-on-two-clocks`, then:

```bash
cd /content/drafts-on-two-clocks
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python -m unittest discover -s tests -t . -v
# development: one trial, baseline only
python -m practice.run_practice --trials 1 --variants baseline --out results/dev.json
# final: three trials, baseline/optimized/ablation, both workloads
python -m practice.run_practice --trials 3
```

In a notebook cell, prefix each line with `!` (and use `%cd` for the directory change).

The driver refuses `--device cuda` if CUDA is unavailable and prints a warning
(and sets `environment.official_environment=false`) when not on the pinned
T4/FP16/torch/transformers setup.

## Output JSON

`environment` has `gpu`, `torch`, `transformers` and `target_revision`.
`workloads.<burst|pressure>.<variant>.trials[i]` holds the four required fields:
`peak_allocated_mib`, `token_ids`, `scheduled_arrival_ms` and `commit_ms`, with times
in milliseconds from the start of the replay. Sibling keys `trial_metrics`, `trial_info`
and `summary_median` hold the derived metrics, engine counters and medians across trials.
