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
| `two_clocks/variants.py` | Variant registry: `baseline`, `batched_decode`, `batched_prefill`, `chunk64`, `chunk256`, `adaptive_chunk`; `optimized`/`ablation` still alias the baseline. |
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
