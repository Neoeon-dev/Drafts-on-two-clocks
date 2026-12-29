# Running the engine (M0 baseline, M1 batched decode, M2 batched prefill)

## Layout

| Path | Role |
| --- | --- |
| `submission.py` | Judge adapter: `make_engine(context, variant)` (`optimized`, `ablation`, `baseline`). |
| `two_clocks/request.py` | Per-request state; each request owns its KV cache. |
| `two_clocks/runner.py` | One-request forward (`forward`), batched decode (`decode_batch` + `scatter`), batched prefill (`prefill_batch` + `scatter_prefill`), exact greedy argmax. |
| `two_clocks/scheduler.py` | `FifoChunkedScheduler` (reference: one 128-token prefill chunk per step) and `FifoBatchedPrefillScheduler` (M2: up to two). |
| `two_clocks/engine.py` | `Engine` (baseline), `BatchedDecodeEngine` (M1: one decode forward per step), `BatchedPrefillEngine` (M2: plus batched prefill). |
| `two_clocks/adaptive.py` | M4: `ChunkPolicy`/`DecodeAwareChunkPolicy`, `AdaptiveChunkScheduler`, `AdaptiveChunkEngine` (counters only). |
| `two_clocks/cost_model.py` | M5: `CostConfig`, `CostEstimator` (cold-start priors + EMA of observed op times). |
| `two_clocks/dual_clock.py` | M5: `DualClockConfig`, `DualClockScheduler` (urgency + slack-aware prefill), `DualClockEngine` (clocks, counters). |
| `two_clocks/balanced.py` | M5.1: `BalancedDualClockConfig`, `BalancedDualClockScheduler` (soft ITL target, M2 fallback, no deferral), `BalancedDualClockEngine` (extra counters). |
| `two_clocks/draft.py` | M6: pinned draft identity, process-wide draft loading, target/draft tokenizer compatibility check. |
| `two_clocks/spec_runner.py` | M6: `SpecRunner` (TargetRunner + batched draft proposals, multi-position target verification, accepted-column scatter). |
| `two_clocks/speculative.py` | M6: `SpecConfig`, `RoundRobinAllocator`, `SpeculativeEngine` (M2 schedule + exact greedy speculation). |
| `two_clocks/variants.py` | Variant registry: `baseline`, `batched_decode`, `batched_prefill`, `chunk64`, `chunk256`, `adaptive_chunk`, `dual_clock`, `dual_clock_balanced`, `speculative_decode`; `optimized`/`ablation` still alias the baseline. `describe_variant()` gives a configuration without a model. |
| `practice/replay.py` | Timed replay of one trace (arrival release, pressure trigger, callback checks, 90 s deadline). |
| `practice/metrics.py` | TTFT, inter-token latency, pressure worst gap, makespan, throughput, nearest-rank p95. |
| `practice/reference.py` | Independent target-only reference (does not import the engine) + reusable on-disk store. |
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

## M1 · batched decode

One-trial comparison on the two participant-kit workloads (Colab T4, after setup and `prepare_inputs.py`):

```bash
python -m practice.run_practice --trials 1 --variants baseline,batched_decode --out results/m1-dev.json
```

Each step still decodes every decoding request and then runs one 128-token prefill chunk for
the oldest prefilling request. The decodes now share **one** target forward:

1. **Pack.** Each request's K/V (`[1, H, L_b, D]` per layer) is left-padded to `max L_b` into a
   temporary batch cache.
2. **Forward.** It runs with `input_ids [B,1]`, a 2-D `attention_mask` that is 0 on the padding,
   and `position_ids = L_b`, so RoPE sees each request's logical position. There is one argmax and
   one device sync for the whole batch.
3. **Commit.** Tokens are emitted in admission order right after that sync.
4. **Scatter.** Only the new last column is appended to each continuing request's own cache.
   Requests that finished skip it, and the padded batch cache is dropped.

A batch of one uses the single-request path, which is identical to the baseline.

Counters (in `trial_info[i].engine_counters` and as `engine_*` in `trial_metrics`):

| Counter | Meaning |
| --- | --- |
| `target_forwards` | All target forward passes, prefill and decode. |
| `decode_batches` | Decode forwards. |
| `decoded_tokens` | Tokens produced by decode forwards. |
| `decode_batch_size_avg`, `max_decode_batch` | Average and largest decode batch. |
| `pack_host_ms`, `unpack_host_ms` | Host (CPU launch) time spent packing and scattering. |
| `pack_gpu_ms`, `unpack_gpu_ms` | CUDA-event time, read after the replay's final sync, so no extra syncs. |

### Exactness reference

`practice/reference.py` reimplements the oracle rule on its own: each request runs alone in
128-token chunks, the first token is the argmax of the final chunk, ties go to the lowest ID,
and EOS counts as an ordinary token. Outputs are stored in `results/reference-cache.json` and
reused only when all of these match:

- target, revision and dtype
- the reference source hash
- the GPU, torch and transformers versions
- the request's prompt tokens and output budget (a SHA-256 key)

`--no-reference-cache` recomputes the outputs. `--no-reference` skips exactness and leaves
`exact_fraction` as `null`. The runner has no fallback that uses a candidate's own output as the
reference.

### Numerical notes and limits

- **Batched decode is not guaranteed bit-identical to single-request decode in FP16 on a GPU.**
  - The batched projections and the lm_head run as GEMMs with M=B rather than M=1, so cuBLAS may
    pick different kernels and accumulation orders.
  - SDPA gets an explicit padding mask and a longer key length, so it may choose a different
    backend or reduction order.
  - The difference is usually around 1e-3 in the logits. That only changes a token when two logits
    are nearly tied, but one flipped token changes the rest of that request.
  - The CPU tests show agreement to 1e-4 in FP32. **Only a T4 run against the reference measures the
    real FP16 exact fraction.** Treat `exact < 1.0` for `batched_decode` as this effect, and debug it
    from the first differing position.
- **Memory.** Packing copies every decoding request's cache once per step. The cost scales with
  the total context length of those requests, and peak memory briefly holds both copies. Scatter
  then does `B × layers × 2` small concatenations.
- **No new prefill strategy.** Prefill stays one request per forward. There is no batched prefill,
  speculation or adaptive scheduling yet.
- **The library API is evolving.** Transformers 5.27 warns that `past_key_values` is being renamed
  `cache`. The pinned 5.15.1 is expected to accept it, but this hasn't been run yet.

## M2 · batched prefill

One-trial comparison on both public workloads (Colab T4):

```bash
python -m practice.run_practice --trials 1 --variants baseline,batched_decode,batched_prefill --out results/m2-dev.json
```

Each step:

1. **Decode.** All decoding requests run in one M1 batched forward (unchanged). A batch of one
   uses the single-request path.
2. **Prefill.** The scheduler takes up to **two** prefilling requests in admission order, each
   with up to 128 prompt tokens, so at most 256 useful tokens. Chunk boundaries stay at multiples
   of 128 from the start of each prompt, exactly as in the reference. One selected chunk uses the
   reference single-request path. Two chunks share one forward:
   - `input_ids [B, Tmax]`: each chunk is **right**-padded with token 0.
   - Batch cache `[B, H, P, D]` per layer: each request's past is **left**-padded to
     `P = max kv_b`. If every request is fresh (`P = 0`), no cache is passed and the model creates one.
   - `attention_mask [B, P + Tmax]`, laid out as `[0]*(P-kv_b) + [1]*(kv_b+T_b) + [0]*(Tmax-T_b)`.
   - `position_ids [B, Tmax]`, set to `kv_b + i` (logical positions; the padded tail gets harmless values).
   - Logits `[B, Tmax, V]`. Row b's first-token logits are at `[b, T_b - 1]`, read with one gather,
     one argmax and one sync.
3. **Commit.** First tokens of prompts that completed are emitted immediately, in admission order.
4. **Scatter.** Each continuing row gets its real columns `[P, P+T_b)` appended to its own cache.
   A fresh request gets a new, compact cache, so nothing aliases the padded batch tensors.

Why this layout: padding inside the past is masked out. Padding inside the new tokens comes after
every real query, so the causal mask hides it. Every padded query still sees at least one real key
in its row, so no softmax row is entirely `-inf`. That avoids NaN rows, which would otherwise leak
into real rows through `0 × NaN` in `P @ V`.

New counters, which M0 and M1 also report (as batch size 1 with no padding):

| Counter | Meaning |
| --- | --- |
| `prefill_forwards` | Forwards that run any prefill. |
| `prefill_chunks` | Chunks processed. |
| `prefill_tokens` | Useful prompt tokens. |
| `prefill_batch_size_avg`, `max_prefill_batch` | Chunks per prefill forward, average and largest. |
| `prefill_pad_tokens` | Padded query slots. |
| `prefill_padding_overhead` | `prefill_pad_tokens / (prefill_tokens + prefill_pad_tokens)`. |
| `prefill_kv_pad_tokens` | Padded past-cache slots that attention reads. |
| `prefill_pack_host_ms`, `prefill_unpack_host_ms`, `prefill_pack_gpu_ms`, `prefill_unpack_gpu_ms` | Pack/scatter overhead. |

### M2 numerical risks

- **Different kernels from the reference.** A two-row prefill is a `[2·Tmax, hidden]` GEMM with a
  padded, masked attention. The reference runs a `[T, hidden]` GEMM with plain causal attention.
  cuBLAS tiling and the SDPA backend (math or memory-efficient with an explicit mask, versus the
  causal fast path) can differ, which changes FP16 rounding. This error lands in the KV cache, so
  it persists for every later token of that request; a decode-only difference affects one step.
  Watch `exact_fraction`, and debug from the first differing position.
- **Wider shape variety than M1.** M1 already passed exactness on the T4 with masked decode, but
  prefill adds ragged pasts next to fresh caches.
- **Padded queries and positions.** The extra padded queries add compute (`prefill_pad_tokens`)
  but no context. Their position IDs run past the request's real length. RoPE handles any position
  within `max_position_embeddings` (768 + 128 is far below the limit).
- **The token cap must stay at 256.** `max_prefill_tokens` below `2 × 128` would shrink chunks and
  move chunk boundaries away from the reference's 128-token grid. That changes numerics, so the
  variant keeps it at 256.
- **Windows line endings break reference-cache reuse.** The reference cache hashes the bytes of
  `practice/reference.py`. On Windows with `core.autocrlf=true`, the checked-out file has CRLF line
  endings and a different hash, so the cache recomputes. Colab and Linux checkouts match the
  committed file (`5073c123…`), so existing T4 `reference-cache.json` files are reused.

## M3 · fixed prefill chunk sizes

One-trial comparison on both public workloads (Colab T4):

```bash
python -m practice.run_practice --trials 1 --variants batched_prefill,chunk64,chunk256 --out results/m3-dev.json
```

| Variant | Prefill chunk | Max prefill requests | Useful prefill tokens per step |
| --- | ---: | ---: | ---: |
| `chunk64` | 64 | 2 | 128 |
| `batched_prefill` (M2) | 128 | 2 | 256 |
| `chunk256` | 256 | 2 | 512 |

All three use the same `BatchedPrefillEngine`, `FifoBatchedPrefillScheduler` and `TargetRunner`.
`variants.batched_prefill_builder(chunk, max_requests, max_tokens)` changes only the scheduler's
limits. FIFO admission, batched decode, decode-before-prefill, masks, position IDs and per-request
caches are unchanged.

Each variant's actual configuration is read from the live engine (`Engine.describe()`) and
recorded at `workloads.<wl>.<variant>.config`: engine, scheduler, decode and prefill mode,
`prefill_chunk`, `max_prefill_requests`, `max_prefill_tokens` and `max_active`.

**Exactness.** The oracle and `practice/reference.py` keep the 128-token chunk (`config.reference_chunk`).
`chunk64` and `chunk256` split prompts at different positions, so their FP16 rounding can differ
from the reference. Their `exact_fraction` measures that effect directly. The tiny-Qwen tests check
that they are exact against `reference_generate(..., chunk=64/256)`, so any T4 mismatch comes from
rounding differences caused by the chunk grid, not from an engine bug.

### Runner reliability

- **Upfront validation.** Variant names, duplicate entries, workload names, `--trials` and the
  inputs file are all checked before the model loads. Exit code 2 lists every problem.
- **Incremental saves.** `--out` is written atomically (a temporary file, then `os.replace`) after
  the reference step and after every trial, always after the replay clock has stopped.
- **Failure isolation.**
  - If a variant raises (for example OOM or a replay error), its completed trials stay in the file.
    Its entry gets `"status": "failed"` and an `"error"`, and the run continues with the remaining
    variants and workloads.
  - The exit code is 1 if anything failed.
  - Entries that finished get `"status": "complete"`.
- **`--resume`.** It keeps completed entries from an existing `--out` with the same environment and
  trial count, and runs only the missing or failed ones.

## M4 · adaptive chunked prefill

Variant `adaptive_chunk`. Each scheduling iteration, after admission,
`DecodeAwareChunkPolicy.select(active)` looks at the live request states:

| Active requests at scheduling time | Chunk | Max prefill requests | Useful-token budget |
| --- | ---: | ---: | ---: |
| no request decoding | 256 | 2 | 512 |
| at least one request decoding | 128 | 2 | 256 |

`AdaptiveChunkScheduler` subclasses the M2 `FifoBatchedPrefillScheduler`. It sets the selected
shape on itself and then runs the inherited planning unchanged: decodes in admission order, then up
to two prefilling requests in admission order, each starting at its own `prefill_pos`.

`AdaptiveChunkEngine` subclasses `BatchedPrefillEngine` and adds only host-side counters. Decode,
single and batched prefill, cache packing and scatter are the same methods, and
`TargetRunner` is unchanged.

To add a new policy, subclass `ChunkPolicy` (`select`, `initial_shape`, `describe`) and register
it with `variants.adaptive_chunk_builder(policy_factory)`. 64 is an allowed chunk size; the
default policy never selects it.

**Cache correctness across transitions.**
- Every chunk starts at `prefill_pos == kv_len` (the request's own cache length) and ends at
  `min(start + chunk, prompt_len, start + budget)`.
- `kv_len` and `prefill_pos` advance by exactly the tokens processed, so changing the chunk size
  between iterations never skips or repeats a token.
- Masks and position IDs come from `kv_len` in the shared M2 runner code.
- Because 256 and 128 are both multiples of 128 and the budget is twice the chunk, every chunk
  boundary except the prompt end falls on the reference's 128-token grid. A 256-token chunk covers
  exactly two reference chunks, like `chunk256`.

**Counters** (in `trial_info[i].engine_counters`; numeric ones also appear as `engine_*`):

| Counter | Meaning |
| --- | --- |
| `adaptive_prefill_iterations` | Steps that did prefill work. Decode-only steps are not counted. |
| `adaptive_prefill_iters_with_decode` / `_without_decode` | Split by whether any request was decoding at scheduling time. |
| `adaptive_selected_chunk_hist` | `{chunk: iterations}` for the chunk size the policy chose. |
| `adaptive_selected_chunk_avg` | Average chosen chunk size. |
| `adaptive_processed_chunk_hist` | `{tokens: chunks}` for each chunk actually processed (final chunks are shorter). |
| `adaptive_chunk_transitions` | Prefill iterations whose chosen chunk differs from the previous prefill iteration's. |

The policy configuration is recorded in `config.adaptive_policy` by `describe()`. For this variant,
`prefill_chunk` and `max_prefill_tokens` are `null`, because they change per step.

### Resume compatibility (all variants)

`--resume` reuses a stored entry only when all of these match:

- **Environment and trial count.**
- **`fingerprints.engine_impl`:** a hash of `submission.py` and `two_clocks/*.py` (CRLF-normalised).
- **`fingerprints.driver_impl`:** a hash of `practice/replay.py` and `practice/metrics.py`.
- **`fingerprints.warmup`:** the warmup requests.
- **`reference.meta`:** the independent-reference metadata.
- **`fingerprints.inputs.<workload>`:** the input content, checked per workload.
- **The entry itself:** `status == "complete"`, the full trial count, and an unchanged `config_fingerprint`.

Anything that doesn't match is rerun, and the reason is printed. Files from before M4 have no
fingerprints, so they are never reused. Compatible entries, including those for variants not
requested this time, are written to the output before any new work starts. The reference cache
(`--reference-cache`) stays separate and keeps its own metadata check.

### Colab commands (T4, after `python benchmark/setup_t4.py` and `python benchmark/prepare_inputs.py --out public-inputs.json`)

```bash
# M4 alone, one trial, both public workloads
python -m practice.run_practice --trials 1 --variants adaptive_chunk --out results/m4-adaptive.json
# comparison against M2 on a fresh runtime
python -m practice.run_practice --trials 1 --variants batched_prefill,adaptive_chunk --out results/m4-comparison.json
```

`results/reference-cache.json` is gitignored. To skip recomputing the reference on a fresh
runtime, copy in the file from an earlier T4 run first. It is reused because its metadata
(including the `reference.py` hash) is unchanged.

## M5 · dual-clock scheduling

Variant `dual_clock`. It reuses the M1/M2 execution paths (`_decode`, `_prefill_single`,
`_prefill_batched`, `TargetRunner`) unchanged.

### One step

1. **Admit** FIFO, at most 8 active requests.
2. **Decode** all decoding requests in one M1 batched forward. Each commit time is recorded right
   after `emit` returns, and the decode's wall time is fed to the estimator.
3. **Decide the prefill**, using the timestamps just refreshed:
   - **Slack.** `slack = min over decoding requests of (ITL target - (now - last commit))`. It is
     infinite when nothing is decoding, which includes the case where every stream finished in step 2.
   - **Order.** Prefilling requests are sorted by `urgency = (now - arrival) / TTFT target`, with ties
     broken by admission order. This is oldest first, so no request starves.
   - **Candidates.** Chunk sizes `{64, 128, 256}` × batch sizes `{1, 2}`, applied to the most urgent
     requests and using their real remaining prompt lengths.
   - **Fit test.** `est(prefill) + est(next decode) + safety margin <= slack`. The next decode counts
     the streams already decoding plus any request whose prompt this candidate completes.
   - **Choice.** The fitting candidate with the most useful prompt tokens; ties go to fewer padded
     tokens, then the smaller batch, then the smaller chunk. If several chunk caps give identical
     chunks, the decision is labelled with the smallest cap. With nothing decoding, every candidate
     fits, so the choice is work-conserving (256 × 2). A 256 chunk is also allowed while streams
     decode, when the estimates permit.
   - **Nothing fits.** Defer the prefill (a decode-only step) at most `max_consecutive_deferrals` (1)
     times in a row. After that, or as soon as the most urgent prefill has passed its TTFT target,
     force one 64-token chunk for that request. The forced step and its estimated ITL miss are counted.
4. **Prefill** the chosen chunks through the M2 single or batched path. Its wall time is fed to the
   estimator.

### Clocks

All times use an injectable monotonic millisecond clock (`time.perf_counter`).

- **Arrival.** Each request's `arrival_ms` (a contract field, in ms from replay start) is mapped onto
  the engine clock with `t0 = min over received requests of (receipt time - arrival_ms)`. A request is
  never received before its release, so every mapped arrival is at or before its receipt. Time spent
  waiting in the driver or in the admission queue therefore counts toward TTFT urgency; admission
  never resets it.
- **No extra information.** The engine uses no replay internals, request IDs, `steady` labels or
  future arrivals.

### Cost estimator (`cost_model.py`)

- **Cold-start priors.** These are heuristics, not measurements: decode 30 ms, +5% per extra
  request, +1 ms per 1k context tokens; prefill 30/50/85 ms at 64/128/256 padded tokens (piecewise
  linear and extended beyond), +5 ms for a second request, +2 ms per 1k context tokens.
- **Learning.** Each observed operation updates an EMA (α = 0.25) for its bucket and an EMA of
  observed/prior for its kind. Buckets are decode `(batch, context // 1024)` and prefill
  `(batch, ceil(padded / 64))`. An unseen bucket uses the prior scaled by that ratio.
- **What is timed.** Every operation already ends at a host sync (argmax `.item()`/`.tolist()`), and
  its span is measured with the monotonic clock. The span includes packing, the forward, the sync,
  the emit callbacks and launching the scatter. The scatter's GPU work runs asynchronously, so it is
  charged to the next operation; the EMA absorbs that consistently.
- **Overhead and reset.** There are no extra syncs, no calibration runs, and a few `perf_counter`
  calls per step. Each engine (each trial) builds a new scheduler and estimator, so nothing learned
  in one trial carries into the next.

### Configuration

`DualClockConfig`: `ttft_target_ms=2000`, `itl_target_ms=100`, `safety_margin_ms=10`,
`chunk_sizes=(64,128,256)`, `max_prefill_requests=2`, `max_consecutive_deferrals=1`,
`force_chunk=64`, `force_on_ttft_overdue=True`, `trace=False`. The targets are experimental scheduler
parameters, not scoring thresholds. Everything is recorded under `config.dual_clock` and
`config.cost_model`. Set `trace=True` (through `variants.dual_clock_builder`) only for debugging; it
stores one dict per step in `engine.trace`.

### Counters

Found in `trial_info[i].engine_counters`; the numeric ones also appear as `engine_*`.

| Counter | Meaning |
| --- | --- |
| `dual_selected_chunk_hist`, `dual_processed_chunk_hist`, `dual_selected_batch_hist` | Chunk cap and batch size chosen per prefill step, and the actual chunk lengths. |
| `dual_prefill_iterations`, `dual_prefill_iters_with_decode` | Prefill steps, and how many had streams decoding. |
| `dual_decode_only_iterations` | Decode steps with no prefill, whether deferred or with nothing to prefill. |
| `dual_prefill_deferrals`, `dual_forced_prefills`, `dual_forced_est_itl_violations` | Starvation control. |
| `dual_256_selected_while_decoding` | 256-token caps chosen while streams were decoding. |
| `dual_slack_mean_ms` | Mean decode slack at the prefill decisions made while streams were decoding. |
| `dual_cost_{decode,prefill}_{est,obs,abs_err}_ms_mean`, `dual_cost_*_ratio`, `dual_cost_*_ops_observed` | Estimated versus observed operation cost. |
| `dual_ttft_target_violations`, `dual_itl_target_violations` | Engine-clock misses of the internal targets. These are diagnostics; the official metrics still come from driver timestamps. |

### Runner changes in M5

- **Driver fingerprint.** `fingerprints.driver_impl` now also covers `practice/run_practice.py`.
- **No extra engines.** Variant configurations are described on a null CPU context
  (`describe_variant`), with no model and no GPU, and only for requested or resumed variants.
- **Reference hash.** The reference metadata now hashes `practice/reference.py` with line endings
  normalised. Windows (CRLF) checkouts previously got a different hash and never reused a valid cache.
  The normalised hash equals the committed file's hash (`5073c123…`), so existing Colab caches stay
  valid, and any real content change still invalidates them. `reference.py` itself is unchanged.

### Colab (T4)

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
# optional: upload an earlier T4 results/reference-cache.json to skip recomputing the reference
python -m practice.run_practice --trials 1 --variants batched_prefill,dual_clock --out results/m5-screen.json
```

This is a single-trial screening run on the two public workloads. Final comparisons need fresh
three-trial runs of every reported variant in the same GPU session (`--trials 3`, without `--resume`
across sessions).

## M5.1 · balanced dual-clock scheduling

Variant `dual_clock_balanced`. This is a scheduler-policy revision of M5 and nothing else: the
clocks, the cost estimator (priors, α = 0.25, buckets, timing boundaries, fresh per engine) and the
M1/M2 execution paths are reused unchanged. `dual_clock` is untouched: the only change to
`dual_clock.py` is a no-op `_record_decision` hook. Its decisions, counters and outputs on the fake
model were checked to be identical before and after the change.

**Why.** On the T4 Pressure workload, M5 chose 64 × 1 in 100 of 101 prefill steps, and target
forwards rose from 77 to 227. The estimator's errors were small (3.2 ms decode, 4.2 ms prefill), so
the policy was the bottleneck, not the estimator.

### What changes from M5

| | M5 `dual_clock` | M5.1 `dual_clock_balanced` |
| --- | --- | --- |
| ITL target | 100 ms | 140 ms (soft) |
| Candidates | {64, 128, 256} × {1, 2} | {128, 256} × {1, 2} |
| Tie order among fitting candidates | useful ↑, padded ↓, **smaller** batch, smaller chunk | useful ↑, padded ↓, **larger** batch, smaller chunk |
| Nothing fits | defer once, then force 1 × 64 | M2 shape at once: up to 2 most urgent requests × 128 tokens, ≤ 256 useful tokens |
| Deferral | ≤ 1 in a row | never |

Unchanged from M5:

- **Fit test:** est(prefill) + est(next decode, including requests whose prompt the candidate
  completes) + 10 ms ≤ slack.
- **Urgency order:** as in M5.
- **No padding up to the chunk size:** a request with fewer tokens left takes only what remains.
- **Idle steps:** with nothing decoding, every candidate fits, so the choice is work-conserving
  (256 × 2).

Every step with prefill work left makes prefill progress. A fallback runs through the same M2
single/batched prefill code and is counted as exceeding the estimated budget.

### Additional counters

Everything from M5 is kept. In M5.1, `dual_prefill_deferrals` and `dual_forced_*` are always 0.

| Counter | Meaning |
| --- | --- |
| `balanced_fit_decisions`, `balanced_idle_decisions` | A fitting candidate was chosen while streams decoded, or the engine was idle (nothing decoding). |
| `balanced_fallback_decisions` | M2 fallbacks. |
| `balanced_fallback_over_budget`, `balanced_overshoot_mean_ms` | Fallbacks whose predicted cost exceeded the slack, and the mean predicted overshoot. |
| `balanced_prefill_batch_mean`, `balanced_useful_tokens_per_prefill` | Per prefill step. |
| `balanced_single_prefills`, `balanced_batched_prefills` | Prefill steps with batch 1 versus batch 2. |
| `dual_256_selected_while_decoding` | As in M5. |

The trial JSON schema is unchanged. The new counters sit in `trial_info[i].engine_counters`, and
`config.dual_clock_policy = "balanced"`. The trace is off by default
(`BalancedDualClockConfig(trace=True)` turns it on).

### Colab (T4), screening only

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
# reuse the validated cache: upload the earlier T4 results/reference-cache.json first
python -m practice.run_practice --trials 1 --variants batched_prefill,dual_clock_balanced --workloads burst,pressure --out results/m51-screen.json
```

This is one trial and no parameter sweep. Final comparisons use fresh three-trial runs.

## M6 · exact greedy speculative decoding

Variant `speculative_decode`. It keeps the M2 schedule unchanged: FIFO admission up to 8, every
decoding request in one target forward, then up to two 128-token prefill chunks (≤ 256 tokens). Only
the decode phase speculates. It is not combined with M5/M5.1, and `optimized`/`ablation` are
untouched. Every earlier variant's configuration, model calls, counters and tokens on the fake model
were checked to be byte-identical before and after M6.

### Draft model

- **Identity.** `Qwen/Qwen2.5-0.5B` at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- **Who loads it.** The judge Context has no draft attribute, and the code never assumes one, so
  `two_clocks/draft.py` loads it the first time a speculative engine is built. The judge and the
  practice driver build that engine for warmup, before any timed replay.
- **How it is loaded.** The same `Qwen2ForCausalLM` class with `sdpa` attention, the target's dtype
  (FP16 on the T4) and the target's device; eval mode, no gradients.
- **Reuse.** It is cached for the life of the process, because the adapter contract allows
  immutable weights to persist. Every engine still starts with empty draft and target caches and
  zero counters. The practice runner drops the cached draft before running a variant without
  speculation, so the draft's weights never appear in that variant's peak memory.
- **Vocabulary check.** The target and draft tokenizers, each at its pinned revision, must map every
  token string to the same ID and agree on special IDs. Both embedding tables must cover every ID.
  Equal sizes alone are not accepted; a mismatch raises `VocabMismatch`. On the pinned checkpoints
  this check runs on Colab; it has not run locally.
- **Never loaded by** any other variant, or by `describe_variant` (resume fingerprints).
- **Metadata.** `config.draft` records the identity and revision, and the speculation config is
  recorded too, so both enter the resume fingerprint. `config.draft_loaded` records the actual
  dtype, device, parameter count and vocabulary-check summary.
- **Local checkpoint.** `TWO_CLOCKS_DRAFT_PATH=/dir` loads a local checkpoint (debugging only). It
  is recorded as `source`.
- **Timed replay.** All request-specific draft work (catch-up prefill, proposals) happens inside
  `step`, so it is inside the timed replay.

### Token and KV invariants

C is the committed context: prompt plus emitted tokens.

- **Target cache.** Holds `C[:-1]`. The last emitted token `x` is consumed by the next target
  forward at position `kv_len = len(C) - 1`. This is the same invariant as M0–M2.
- **Draft cache.** Holds `C[:d]`, with `d ≤ len(C) - 1` tracked per request. It only ever contains
  committed tokens.
- **Verification.** The input is `[x, y1 … yk]` at positions `kv_len … kv_len + k`. The target's
  argmax at `x` predicts `y1`, at `y_i` predicts `y_{i+1}`, and at `y_k` gives the bonus token. Let
  `a` be the longest accepted prefix. The step commits `y1 … ya` and then the target's own token at
  position `a`: the correction at the first mismatch, or the bonus when all `k` match. That is
  always `a + 1` tokens, and each one is a target argmax.
- **Target rollback.** Only the columns for `x, y1 … ya` are copied out of the temporary batch
  cache, so the target cache holds `C_new[:-1]`. Rejected columns are never copied; no cache is
  ever cropped.
- **Draft rollback.** The draft keeps its catch-up columns and `y1 … y_min(a, kmax−1)`. `y_k` is
  never fed to the draft. After full acceptance the draft therefore lags by 2: it lacks `y_k` and
  the bonus token, and the next proposal catches both up inline.
- **Catch-up.** A request whose draft lags by more than 4 tokens is first caught up to `C[:-1]`.
  This happens at first speculation, or after ordinary decodes while the request was not
  speculating. Catch-up uses draft prefill forwards of at most 256 tokens per row, batched across
  rows. The whole context is never recomputed per step.
- **Completion.** Both caches are released when a request finishes.

### Output budget: per request, not global

The adapter contract says: "Use at most eight commits per request per call to step."
`practice/replay.py` checks exactly that, separately for each request. There is no limit across
requests. M6's first version capped all requests together at 8; that cap is now off by default.

- **Default (`speculative_decode`).** Every eligible decoding request proposes
  `k = min(K, remaining − 1, 8 − 1)` draft tokens, so its correction or bonus token always fits in
  both its output budget and the per-request limit.
  - With K = 3, a request commits at most 4 tokens per step.
  - All 8 decoding requests can speculate in one batched verification forward, so a step can
    commit 32 tokens (8 × 4).
  - Final prefill chunks emit first tokens for *other* requests and take nothing from anyone's
    speculation.
  - `SpecConfig` rejects K > 7.
- **Fallback.** A request with one token left is an ordinary length-1 row in the same verification
  forward. If no request is eligible, or speculation is disabled, the step uses ordinary M1 batched
  decode (`spec_fallback_ineligible`).
- **Optional experimental global mode (off; no variant registered).** `SpecConfig(global_emit_budget=N)`
  restores the earlier behaviour:
  1. Reserve 1 token per decoding request and 1 per planned final prefill chunk.
  2. Hand out the remaining `N − reserved` one at a time, round robin from a rotating start
     (`k` = tokens received).
  3. With no extra capacity, run an ordinary decode step (`spec_fallback_budget`).

  `config.allocator` records which mode ran (`per_request` or `token_round_robin`).

### Device work and syncs per speculative step

- **Draft.** One forward over the catch-up tokens, then `kmax − 1` single-token forwards on one
  temporary batch cache. Greedy tokens stay on the device.
- **Target.** One verification forward. Argmax runs on the device at every position, and a single
  transfer brings back only token IDs (predictions and proposals). Full logits never reach the CPU.
- **Host tensors.** All host-built tensors are created before the step's first forward is launched.

### Counters

Found in `trial_info[i].engine_counters`. The trial JSON schema is unchanged.

| Counter | Meaning |
| --- | --- |
| `spec_proposed`, `spec_accepted`, `spec_rejected`, `spec_discarded_suffix` | Draft tokens proposed, accepted, not accepted (`proposed − accepted`), and proposals after the first mismatch (never usable). |
| `spec_acceptance_fraction` | `accepted / proposed`. |
| `spec_accepted_per_verify`, `spec_committed_per_verify` | Accepted draft tokens, and all committed tokens (including ordinary rows), per verification forward. **Not** the acceptance rate. |
| `spec_committed_per_spec_row` | Tokens committed per speculating request per step (`a + 1`). |
| `spec_verify_forwards`, `spec_ordinary_decode_forwards`, `spec_target_prefill_forwards`, `target_forwards` | Target forwards by kind, and in total. |
| `spec_draft_prefill_forwards`, `spec_draft_decode_forwards`, `spec_draft_forwards` | Draft catch-up forwards, proposal forwards, and the total. |
| `spec_proposal_len_hist`, `spec_accepted_len_hist`, `spec_batch_hist`, `spec_batch_mean` | Per speculating row (`k`, `a`) and per step (rows that speculated). |
| `spec_ordinary_decode_steps`, `spec_fallback_budget`, `spec_fallback_ineligible` | Ordinary decode steps, and their cause. |
| `spec_draft_prepare_*`, `spec_draft_generate_*`, `spec_verify_*`, `spec_rollback_*` (`_host_ms`; `_gpu_ms` on CUDA) | Phase times. GPU times use CUDA events, add no syncs, and are read after the replay. |

`peak_allocated_mib` follows the usual rule (reset after warmup, read after the replay). It covers
both models' weights, both caches and every temporary batch buffer.

### Colab (T4), screening only

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
# reuse the validated target-only reference: upload the earlier T4 results/reference-cache.json first
python -m practice.run_practice --trials 1 --variants batched_prefill,speculative_decode --workloads burst,pressure --out results/m6-screen.json
```

The first run downloads the draft checkpoint and both tokenizers during warmup, outside timing.
This is one trial and no draft-length sweep; final comparisons use fresh three-trial runs.
