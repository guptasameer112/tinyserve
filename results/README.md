# Recorded lesson results

These JSON files contain saved Colab observations, not fresh local runs.
Each result includes the original UTC timestamp, GPU/library environment,
git SHA and lesson data.

## G1 status

[G1_native_qwen2.json](G1_native_qwen2.json) preserves the Colab T4 run at
`2026-12-31T09:13:00Z`, source `c1f9d5e`, with Transformers 5.24.1 and Triton
3.8.0. All 177 tests passed in 25.71 seconds with no skips.

On `Qwen/Qwen2.5-0.5B-Instruct`, native FP32 logits matched Hugging Face eager
within tolerance on four prefixes of 36-39 tokens. The maximum absolute
logit difference was `9.72747802734375e-05`, and the top token matched at
every position. The checkpoint loader preserved both stop IDs (`151645`
and `151643`).

In FP16, paged gather and Triton each matched all 20 greedy tokens per
request from the separate contiguous-cache baseline. Both requests started
with 36-token prompts. Each paged run included one mixed prefill/decode
batch and 18 batches with two decode rows. At zero-based position 48,
request 0 moved from physical block 2 to block 6, and request 1 moved from
block 5 to block 7. Both writes went to slot 0 of their next block. This
validates Triton decode with seven query heads per KV head for this workload.

The FP16 runs disabled EOS to keep request lengths fixed. This is a
correctness check, not a throughput or latency benchmark. It did not
exercise the Qwen HTTP endpoint or CUDA graphs. TinyLlama remains the
default checkpoint.

## F3b status

[F3b_cuda_graph_streaming.json](F3b_cuda_graph_streaming.json) preserves the
Colab T4 run at `2026-12-31T08:40:47Z`, source `982ef3c`, with Triton 3.8.0
and Transformers 5.24.1. All 50 tests passed in 22.83 seconds with no skips.
The tests checked token and K/V parity across a block boundary, graph reuse,
eager fallback, and retry after a sampling error.

The client sent one loopback HTTP request at a time. Both modes used the
same 29-token prompt and produced the same 32 greedy token IDs and streamed
text in every run, with EOS stopping disabled. Every graph request replayed
31 times; the first output came from eager prefill.

| Client metric | Eager median (ms) | Graph median (ms) | Median paired reduction | Graph faster |
|---|---:|---:|---:|---:|
| Completion (`[DONE]`) | 1,198.25 | 553.44 | 53.87% | 8/8 |
| First nonempty text | 54.28 | 52.91 | 0.82% | 5/8 |
| Median gap between nonempty text chunks | 36.29 | 16.21 | 55.45% | 8/8 |

The completion and chunk-gap gains held across all eight warm pairs. The
run did not show a clear first-text improvement. The server buffers text,
so chunk gaps are not inter-token gaps.

First graph setup, including graph-specific warmup, took 131.13 ms and
increased PyTorch allocated memory by 8,647,680 bytes (8.25 MiB). This delta
excludes staging buffers allocated earlier and is not peak GPU memory. The
warm timings exclude setup but include scheduling, metadata copies,
sampling, and loopback HTTP. They do not measure concurrent throughput
or remote network latency. Graph decode remains opt-in.

## F3 status

[F3_cuda_graph_decode.json](F3_cuda_graph_decode.json) preserves the Colab
T4 run at `2026-12-31T06:08:20Z`, source `42267a4`, with Triton 3.8.0. All
53 tests passed in 21.16 seconds with no skips. On real FP16 TinyLlama, both
input token IDs matched the normal eager path exactly in logits and greedy
choices. Decode-slot K/V writes passed the per-layer tolerance checks.

| Prepared execution | Median (ms/decode) | Range (ms/decode) |
|---|---:|---:|
| Eager | 28.19 | 27.43-65.07 |
| CUDA graph replay | 12.55 | 12.04-13.45 |

Replay was faster in all 12 pairs. The median of the paired reductions was
**56.02%**. Capture took 51.64 ms after warmup. The first replay took
18.47 ms. Neither was included in the steady-state timing samples.

Both timed paths used the same model, Triton kernel, and prepared metadata
for one request with 129 visible tokens. They repeatedly wrote the same
cache slot. The comparison did not time prefill, input-buffer updates,
metadata preparation, or scheduling. It does not establish an end-to-end
generation or serving speedup. See [F3b](#f3b-status) for the later opt-in
serving experiment.

## G4d status

[G4d_int8_paged_decode.json](G4d_int8_paged_decode.json) preserves the Colab
T4 run at `2026-12-31T05:50:19Z`, source `db79edd`, with Triton 3.8.0. All
124 tests passed in 49.02 seconds with no skips. The INT8-V correctness tests
compared against a separate FP64 CPU reference using the same reconstructed
values. The maximum absolute output difference from the unquantized FP16
baseline across the nine timed cases was 0.00378418.

| Requests | Visible tokens per request | FP16 median (us) | INT8-V median (us) | Median paired latency increase |
|---:|---:|---:|---:|---:|
| 1 | 127 | 106.31 | 110.18 | 3.71% |
| 1 | 511 | 336.77 | 348.61 | 3.52% |
| 1 | 2,047 | 607.92 | 627.54 | 3.21% |
| 4 | 127 | 39.87 | 41.07 | 2.98% |
| 4 | 511 | 153.87 | 158.66 | 2.98% |
| 4 | 2,047 | 652.07 | 662.60 | 1.61% |
| 16 | 127 | 73.50 | 74.90 | 2.71% |
| 16 | 511 | 314.64 | 318.48 | 1.32% |
| 16 | 2,047 | 1,264.67 | 1,282.35 | 1.25% |

Allocated KV tensor storage fell **23.4375%** in every case, including the FP32
scales. INT8-V was faster in only 1 of 108 pairs. The paired increase is the
median of the 12 relative changes, not a ratio of medians. Absolute times
varied across workloads, and the single-request 511-token case also showed
variation within its pairs. Compare formats within each case.

This was a synthetic, one-layer benchmark with warmed CUDA graphs and
repeated access to the same buffers. It measured the net effect of smaller
storage plus reconstruction, not the cost of either separately. It did not
measure cache writes, peak memory, or end-to-end decode. The serving cache
is unchanged.

## G4c status

[G4c_int8_value_generation.json](G4c_int8_value_generation.json) preserves
the Colab T4 run at `2026-12-31T05:28:46Z`, source `95e0660`. All 57 tests
passed in 13.44 seconds with no skips. TinyLlama used its normal FP16 cache
or a contiguous cache with FP16 keys and INT8 historical values. Both runs
fed back their own greedy choices for 32 outputs with EOS stopping disabled.

| Prompt | Matching output IDs | FP16 cache bytes | INT8-V cache bytes | Peak absolute logit error |
|---|---:|---:|---:|---:|
| Ordinary question (19 prompt tokens) | 32/32 | 1,148,928 | 879,648 | 0.0625 |
| Repeated sentence (128 prompt tokens) | 32/32 | 3,604,480 | 2,759,680 | 0.0859375 |

Allocated KV tensor storage fell **23.4375%** at the same capacity for both
prompts, including the FP32 scales. First-output logits matched exactly;
every later row had some logit drift, but its highest-scoring token stayed
the same. These two continuations do not establish general generation quality
or token parity. The experiment did not measure peak memory or decode speed
and did not integrate with the paged cache.

## G4b status

[G4b_int8_kv_activations.json](G4b_int8_kv_activations.json) preserves the Colab
T4 run at `2026-12-31T05:07:37Z`, source `d41a6c2`. All 11 targeted tests
passed in 5.15 seconds with no skips. The notebook captured one normal FP16
TinyLlama decode step per prompt, then replayed attention at each of 22 layers
with FP32 math. It quantized only historical K, V, or both.

| Prompt | K-only relative RMSE | V-only relative RMSE | K+V relative RMSE | Layers with larger K-only RMSE |
|---|---:|---:|---:|---:|
| Ordinary question (19 history tokens) | 0.568%-3.245% | 0.431%-1.292% | 0.857%-3.301% | 20 of 22 |
| Repeated sentence (128 history tokens) | 0.295%-2.296% | 0.341%-0.863% | 0.868%-2.498% | 20 of 22 |

Ranges are across layers within each prompt. Relative RMSE divides output
error RMS by the original output RMS for that layer. V-only produced zero
change in attention weights in every replay. K-only and K+V had the same
maximum weight error in every replay, as expected when their keys match.
V-only had larger output RMSE in the other two layers per prompt, with no ties.

This makes V-only a candidate for the next end-to-end experiment, not a
general recommendation. Quantized outputs did not feed later layers. The run
did not measure token parity, quality, paged cache behavior, or decode speed.

## G4a status

[G4a_int8_kv_block.json](G4a_int8_kv_block.json) preserves the Colab run at
`2026-12-31T04:40:11Z`, source `ab29cb6`. All eight targeted tests passed in
1.78 seconds with no skips. Colab reported a T4, but the experiment used CPU
tensors. The 16-token block with four KV heads and head dimension 64 used
**16,384 bytes with FP16** or **8,704 bytes with INT8** (8,192 code bytes and
512 scale bytes), a **46.875% reduction** in stored tensor bytes in every trial.

Each of three seeds ran both with and without an injected value of `32` in
the same component of the first key and first value vector. Each INT8 output
was compared with the FP16 storage reference for that same input.

| Input | Attention max absolute error | Attention RMSE |
|---|---:|---:|
| Without injected outliers | 0.00969-0.01533 | 0.00275-0.00311 |
| With injected outliers | 0.55277-0.83989 | 0.01452-0.03440 |

Both errors increased in all three pairs. The experiment changed K and V
together, so it does not isolate their contributions to attention error.
It did not measure real-model quality, decode latency, or peak memory.

## G3 status

[G3_kv_visualizer.json](G3_kv_visualizer.json) preserves the Colab run at
`2026-12-31T04:08:15Z`, source `c3fac9b`. All five targeted tests passed in
2.57 seconds with no skips. Colab reported a Tesla T4, but the trace used
CPU tensors only. It simulated successful forwards by committing cache
lengths; it did not compute KV values or measure inference performance.

The ten snapshots show B reusing two committed positions from A's block `0`.
When B finishes, its private block becomes empty while block `0` stays live
for A. After A finishes, C takes the two empty blocks first and evicts the
two cached blocks, getting table `[2, 3, 1, 0]` with no prefix hit. The
[guide walkthrough](../docs/guide/27-kv-cache-timeline.md) shows the full timeline.

## G2 status

[G2_prompt_lookup.json](G2_prompt_lookup.json) preserves the Colab T4 run at
`2026-12-27T06:20:05Z`, source `f599c7e`. All 57 tests passed in 13.80 seconds
with no skips. Both modes matched TinyServe's existing cached greedy loop
for all 32 generated tokens in every measured run.

Both modes used the same FP16 TinyLlama model and contiguous KV cache. Each
prompt had six alternating trial pairs. Completion time includes prefill and
decode; the last column is the median of the percentage reductions within each pair.

| Prompt | Greedy median | Lookup median | Total forwards, greedy to lookup | Decode rows, greedy to lookup | Median paired reduction |
|---|---:|---:|---:|---:|---:|
| Repeated sentence (128 tokens) | 1,368.35 ms | 383.05 ms | 32 to 9 | 31 to 31 | 70.97% |
| Ordinary question (19 tokens) | 1,286.16 ms | 1,393.83 ms | 32 to 32 | 31 to 37 | -1.66% |

The predictions held on these two prompts. The repeated prompt accepted all 23
draft tokens and won all six pairs, with paired reductions of 69.30% to 77.98%.
It processed the same number of decode rows in fewer forwards. The ordinary
question accepted none of its six draft tokens and won only one pair. Its paired
reductions ranged from -21.15% to 6.95%, so this run shows no reliable speedup there.
It did more row work without saving a forward.

This is a single-request, greedy-only experiment, not a serving-engine benchmark.
It does not establish gains for general prompts, paged KV, Triton decode, or batching.

## E2f status

[E2f_prefill_backend.json](E2f_prefill_backend.json) preserves the Colab T4 run at
`2026-12-26T08:41:58Z`, source `6bd9c2a`. All 106 tests passed in 21.10 seconds
with no skips. The tests covered continued prefill and mixed prefill/decode routing,
with tolerance-based comparisons of logits and committed K/V.

The benchmark used one 512-token FP16 TinyLlama prompt and four greedy outputs.
Both configurations kept validation hoisting and Triton decode enabled. SDPA won all
12 alternating trial pairs, and every measured run produced `[975, 278, 17366, 11203]`.

| Row budget | Prompt forwards | Reference median TTFT | SDPA median TTFT | Median paired reduction |
|---:|---:|---:|---:|---:|
| 512 | 1 | 97.07 ms | 58.53 ms | 39.4% |
| 128 | 4 | 171.83 ms | 148.52 ms | 13.8% |

Both predictions held: the full-prefill reduction exceeded 25%, and the chunked
reduction was smaller. A separate trace confirmed that PyTorch selected efficient
CUDA SDPA without forcing it: 22 of 22 calls at budget 512 and 88 of 88 at budget 128.
The chunked run still needed four forwards; this benchmark did not time the overhead
of each forward separately. Mixed batches were tested, not timed. E2f did not rerun
Hugging Face or establish dispatch and speed for other shapes or GPUs. SDPA stays opt-in.

## E2e status

[E2e_prefill_sdpa.json](E2e_prefill_sdpa.json) preserves the Colab T4 run at
`2026-12-26T08:23:43Z`, source `83e3287`. Both variants ran the same FP16 TinyServe engine
on one 512-token prompt with one greedy output. The notebook kept the paged K/V gather,
head expansion, causal mask, scheduler, and vocabulary projection. It swapped only the
attention implementation for the multi-token call, with no permanent engine changes.

| Measurement | Reference median | Efficient SDPA median | Median paired saving |
|---|---:|---:|---:|
| Plain TTFT before the probe | 105.00 ms | 70.19 ms | 34.58 ms (33.0%) |
| Synchronized model forward | 103.61 ms | 68.78 ms | 35.46 ms |
| Plain TTFT after the probe | 105.31 ms | 71.09 ms | 34.68 ms (32.9%) |

Efficient SDPA won all 12 plain trial pairs. The forward timer shifted median TTFT by less
than 0.7% versus either neighboring plain pass. A separate trace confirmed 22 efficient
CUDA attention calls, one per layer. Both synthetic attention checks passed with maximum
absolute error below 0.001, including a chunk that attends to a cached prefix. The
single-query fallback and patch restoration checks passed, and all measured runs produced
the same greedy token ID (`975`).

The predicted speedup held: changing the attention implementation alone saved about 35 ms
on this workload. E2e did not rerun Hugging Face, so it cannot say how much of the earlier
E2d gap remains. It did not measure mixed batches, longer generation, or broader model
correctness.

## E2d status

[E2d_prefill_profile.json](E2d_prefill_profile.json) preserves the Colab T4 run at
`2026-12-26T06:52:39Z`, source `e2702a8`, with Triton 3.8.0. All 59 tests passed in
20.20 seconds with no skips. The FP32 first-token check passed, and generated token IDs
matched HF in all recorded FP16 trials. No engine behavior changed.

One 512-token prompt fit in one forward. Warmup was excluded and five FP16 trials used
alternating backend order. Times below are medians in ms.

| Measurement | TinyServe | HF Transformers |
|---|---:|---:|
| Plain TTFT, 16-token output budget | 98.24 | 49.19 |
| Plain TTFT before the probe, 1-token budget | 104.14 | 59.78 |
| TTFT with the forward timer, 1-token budget | 104.06 | 60.41 |
| Synchronized model forward | 102.84 | 58.16 |
| Time outside the forward, subtracted within each trial | 1.21 | 2.20 |
| Plain TTFT after the probe, 1-token budget | 103.20 | 60.30 |

Both predictions held: the original gap reproduced, and the one-token comparison located it
inside the model forward. The timer shifted median TTFT by at most 1.05% versus the surrounding
plain one-token runs. Across paired trials, the median TTFT gap was 43.70 ms and the median
forward gap was 44.57 ms. Time outside the forward was slightly lower for TinyServe, so request
work outside the forward does not explain its higher TTFT in this case.

TinyServe projected 512 rows into vocabulary scores; HF projected one. The median CUDA stream
spans around the projections were 2.07 and 0.53 ms. Those spans exclude TinyServe's subsequent
FP32 conversion. The projection is extra work, but its observed span alone cannot explain
the forward gap. A separate trace recorded 1,612 versus 971 `cudaLaunchKernel` calls and 26
versus 8 `cudaStreamSynchronize` calls. HF called scaled dot-product attention (SDPA) with its
efficient CUDA backend; TinyServe's multi-token prefill still used the paged gather path.
These are leads for a controlled comparison, not a timing breakdown or proof of the cause.

## F4 status

[F4_ablation.json](F4_ablation.json) preserves the user-supplied Colab CPU run on December 26,
2026 at `2026-12-26T06:21:26Z`, source `a08065f`: 10 tests passed in 0.09 seconds, with no
skips. F4 builds four tables from archived A3, F2d, E2b, E2c, and F1d results. It records the
timestamp and git SHA for each input. It does not run TinyLlama or take new GPU measurements.

- At 128 tokens of context, the Triton decode step reached 29%, 26%, and 23% weight-only MBU
  at one, four, and eight requests. At one request the step was 22.2 ms above the 9.13 ms
  weight-only reference, against 58.0 ms for the baseline. The gap is not a timing breakdown.
- The corresponding kernel steps were 1.02x, 1.10x, and 1.22x the HF A3 steps. A3 ran in a
  separate session; these ratios are not a controlled comparison.
- The notebook reproduced the expected numbers from the archives, including a rough prefill
  fit of 31.3 ms plus 0.123 ms per row. This fit uses TTFT from single-forward cases and is
  descriptive, not a cost model for other prompt shapes.

See [chapter 25](../docs/guide/25-ablation-mbu.md) for how to read the tables.

## E2c status

[E2c_prefill_budget.json](E2c_prefill_budget.json) was archived from the complete user-supplied
Colab output on December 26, 2026. Its original timestamp `2026-12-26T05:44:48Z`, source `f44597f`,
T4 environment, Triton 3.8.0 and test log are preserved: 186 tests passed in 19.99 seconds, with no
skips. No library code changed; the notebook calls E2's `run_case` with different
`max_batch_tokens` values. The file is stored compactly (about 400 KB) because it keeps every raw
trial of fifteen runs.

It tests whether the per-forward row budget explains the time-to-first-token gap left by E2b:
with a 128-row budget, eight 128-token prompts need eight sequential prefill steps. TinyServe ran
with hoisting plus the Triton kernel at budgets 128, 512 and 1024 against HF, with E2's boundaries,
simultaneous arrival, 16 fixed outputs and three trials. Exact FP32 greedy parity with HF held at
budgets 64 and 512 (four 64-token prompts), and FP16 tokens matched HF in every case (recorded, not
guaranteed).

Medians. TTFT is the median over requests and trials, with the worst request's TTFT in brackets.

| Requests | Prompt | Budget | TTFT ms (worst) | Tokens/s | HF tokens/s | Ratio | Max inter-token ms |
|---|---|---|---|---|---|---|---|
| 1 | 128 | 128 / 512 / 1024 | 54 / 45 / 43 | 25.9 / 30.4 / 31.5 | 32.1 / 39.4 / 38.4 | 0.76 / 0.77 / 0.80 | 51 / 44 / 49 |
| 4 | 128 | 128 / 512 / 1024 | 204 (345) / 85 (86) / 85 (89) | 65.2 / 106.1 / 107.6 | 117.6 / 141.1 / 144.3 | 0.56 / 0.75 / 0.75 | 91 / 50 / 45 |
| 8 | 128 | 128 / 512 / 1024 | 330 (727) / 133 (239) / 158 (178) | 119.8 / 159.3 / 173.2 | 256.0 / 251.2 / 247.9 | 0.47 / 0.63 / 0.70 | 106 / 95 / 63 |
| 1 | 512 | 128 / 512 / 1024 | 171 / 102 / 104 | 24.5 / 27.4 / 27.8 | 38.0 / 36.0 / 37.1 | 0.65 / 0.75 / 0.75 | 44 / 51 / 53 |
| 4 | 512 | 128 / 512 / 1024 | 529 (841) / 406 (517) / 331 (510) | 48.3 / 61.8 / 61.0 | 101.2 / 101.2 / 97.5 | 0.48 / 0.61 / 0.63 | 71 / 123 / 230 |

What this shows:

- Raising the budget so that the prompts fit in fewer prefill steps cut time to first token by up to
  2.4 times (204 to 85 ms at four requests, 171 to 102 ms for one 512-token prompt) and raised
  throughput by 1.1 to 1.8 times. The worst request's TTFT fell most (727 to 178 ms at eight requests).
- The step cost is not purely fixed. One 128-row step took about 44 ms, one 512-row step about 85 ms
  and one 1,024-row step about 158 ms, roughly 30 ms plus 0.1 ms per row, so returns diminish past
  about 512 rows. At four requests with 512-token prompts, going from 512 to 1024 left the worst TTFT
  unchanged (517 to 510 ms).
- The head-of-line trade-off is visible: at four requests with 512-token prompts the largest
  inter-token gap rose from 71 to 123 to 230 ms as the budget grew, because a decoding request waits
  behind a large prefill step. This workload (everything arrives at once) is the best case for large
  budgets; mixed arrivals were not tested.
- A single prompt of 512 tokens took 102 ms in one TinyServe step against about 51 ms for HF, so a
  gap in prefill step cost remains once the step count is fixed. Its cause was not tested.

Predictions written before the run: the guess of 130 to 170 ms for eight 128-token prompts at budget
1024 held (158 ms); TTFT falling, and falling more than throughput, held; the control not changing
held only roughly, since TTFT moved from 54 to 45 ms. Run-to-run noise is large: the control moved
about 15 to 20 percent, and the budget-128 rows here are slower than the same configuration in E2b
(for example 65 against 85 tokens per second at four requests), so differences below about 20
percent should not be trusted.

Limits: one T4 with slow stretches, three trials, simultaneous arrival, direct calls with no HTTP.

## E2b status

[E2b_engine_vs_hf_backends.json](E2b_engine_vs_hf_backends.json) was archived from the complete
user-supplied Colab output on December 26, 2026. Its original timestamp
`2026-12-26T05:02:48Z`, source `3133157`, T4 environment, Triton 3.8.0 and test log are preserved:
154 tests passed in 21.85 seconds, with no skips (E2 harness tests unchanged, 8 new option tests,
backend, hoisting and D5). The file is large (about 940 KB) because it keeps every raw trial of
fifteen runs.

It repeats E2's comparison, with E2's boundaries, 16 fixed outputs and three trials per run, for
three TinyServe configurations against Hugging Face cached greedy `generate()` with SDPA:
`default` (as E2 measured it), `hoisted` (`hoist_validation=True`) and `kernel`
(`hoist_validation=True` plus `attention_backend="triton"`). Prompts arrive together, so each run has
prefill steps then decode steps, and prefill chunks use the gather path in every configuration.
Exact FP32 greedy parity with HF held for all three configurations, and FP16 tokens matched HF in
every case and trial (recorded, not guaranteed). No request was preempted.

Output throughput medians in tokens per second. HF was re-measured in each run, so the HF column
shows its own spread. Ratio is HF total time over TinyServe total time; below 1 means TinyServe is
slower.

| Requests | Prompt | TinyServe default | hoisted | kernel | HF (three runs) | Ratio default | hoisted | kernel |
|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 14.9 | 24.2 | 32.0 | 31.3 / 40.4 / 39.9 | 0.49 | 0.61 | 0.80 |
| 4 | 32 | 25.5 | 44.6 | 111.2 | 157.0 / 119.8 / 151.7 | 0.16 | 0.34 | 0.73 |
| 1 | 128 | 13.2 | 24.4 | 30.4 | 39.3 / 40.0 / 38.0 | 0.38 | 0.61 | 0.85 |
| 4 | 128 | 23.3 | 43.6 | 85.0 | 137.0 / 147.2 / 144.9 | 0.16 | 0.30 | 0.58 |
| 8 | 128 | 24.5 | 53.7 | 90.8 | 238.9 / 248.2 / 254.4 | 0.11 | 0.21 | 0.38 |

Median time to first token in ms, TinyServe `default` / `kernel` against HF's median in the kernel
run: 67.2 / 41.5 vs 28.3 (1, 32); 168.1 / 77.9 vs 28.4 (4, 32); 68.7 / 43.8 vs 28.6 (1, 128);
433.5 / 170.6 vs 48.1 (4, 128); 772.9 / 354.4 vs 102.1 (8, 128).

What this shows: HF is still faster in every case, but the throughput gap narrowed from roughly
2 to 9 times to roughly 1.2 to 2.6 times. TinyServe's throughput rose 2.1 times to 4.4 times from
`default` to `kernel`, and its `default` numbers reproduce E2's recorded ones. The gap is smallest at
one request (HF about 1.2 to 1.3 times faster) and largest at eight (about 2.6 times faster), because
HF's throughput grows with batch size faster than TinyServe's. Time to first token improved less than
throughput and stays 1.5 times (one request) to 3.5 times (four to eight) slower than HF, which fits
the kernel not touching prefill.

Predictions written before the run: the narrowing to roughly 1.2 to 2 times held except at eight
requests, and TTFT improving less than throughput held. The prediction that the gap would be
smallest at four and eight requests was wrong; it is smallest at one.

Limits: one T4 with slow stretches (HF's own throughput varied by up to about 30 percent between its
three runs of the same workload, for example 119.8 to 157.0 tokens per second at four requests and 32
tokens, so single ratios carry that uncertainty), three trials per run, direct calls without HTTP.
The pool is allocated before TinyServe's timer and HF's cache inside its own, as in E2. A suggested
but untested explanation for the TTFT gap is that the 128-row forward budget makes eight prompts take
eight sequential prefill steps with a fixed cost each; the data are consistent with it and do not
test it.

## F2d status

[F2d_kernel_backend.json](F2d_kernel_backend.json) was archived from the complete
user-supplied Colab output on December 25, 2026. Its original timestamp
`2026-12-25T07:04:39Z`, source `528d9bf`, T4 environment, Triton 3.8.0 and test log are preserved:
all 455 tests passed in 62.44 seconds, with no skips (8 backend, 113 kernel, 19 hoisting and 17
profiling tests plus the F1 and D2-D5 suites). The default path is unaffected.

`attention_backend="triton"` (needs `hoist_validation=True`) sends requests with exactly one new
token to the F2a kernel, one launch per layer for all of them, and keeps the PyTorch gather path
for the rest. The kernel is close to, not bit-identical with, the gather path. The FP32 gate on
real TinyLlama (four requests, six steps) produced identical tokens for both the hoisted and
kernel variants. In the FP16 cases, tokens also matched the baseline in every trial; that is
recorded, not guaranteed.

TinyLlama FP16, pure decode steps, identical prompts, prefix caching off, plain wall time. Five
trials per case with rotating order after a discarded warmup trial; eight steps per trial.
Medians in ms per step; each ratio compares neighbouring variants.

| Requests | Context | Baseline | Hoisted | Kernel | Baseline/hoisted | Hoisted/kernel | Baseline/kernel |
|---|---|---|---|---|---|---|---|
| 1 | 128 | 67.1 | 41.3 | 31.4 | 1.63 | 1.32 | 2.14 |
| 4 | 128 | 155.4 | 79.1 | 35.7 | 1.97 | 2.21 | 4.35 |
| 8 | 128 | 302.2 | 129.7 | 39.1 | 2.33 | 3.32 | 7.73 |
| 1 | 512 | 65.4 | 39.2 | 31.2 | 1.67 | 1.25 | 2.09 |
| 4 | 512 | 153.8 | 79.2 | 33.5 | 1.94 | 2.36 | 4.59 |

Per-trial hoisted/kernel ratios ranged 1.17 to 1.38 (one request, 128), 2.12 to 2.37 (four,
128), 2.73 to 3.50 (eight, 128), 0.97 to 1.32 (one, 512) and 2.28 to 2.90 (four, 512). One of
the five trials at one request and 512 tokens showed the kernel marginally slower (0.97).

Profiled counts per decode step, four requests at context 128:

| Variant | Kernel launches | Stream syncs | `item` calls | Host copies |
|---|---|---|---|---|
| Baseline | 5,503 | 892 | 478 | 708 |
| Hoisted | 2,611 | 64 | 38 | 48 |
| Kernel | 1,175 | 64 | 38 | 49 |

What this shows: with the kernel, step time barely grows with the number of requests (31.4, 35.7
and 39.1 ms for one, four and eight requests at context 128), so the per-request Python loop and
its gather chain were most of the remaining cost. The written prediction was a further gain of
roughly 10 to 40 percent; that held for one request but was far too low for four and eight.

Limits: one model, one T4 with slow stretches, pure decode only, eight steps per trial. Prefill,
mixed steps with prefix caching at the real model, HTTP serving, outputs over long runs and a
long-context sweep were not measured. The kernel handles one-token requests only and does not use
tensor cores. These step times are not a controlled comparison with the Hugging Face numbers in
E2, which included prefill and a different output length.

## F2c status

[F2c_hoisted_validation.json](F2c_hoisted_validation.json) was archived from the complete
user-supplied Colab output on December 25, 2026. Its original timestamp
`2026-12-25T05:56:24Z`, source `225e950`, T4 environment and test log are preserved: all 334
tests passed in 22.84 seconds, with no skips (19 new hoisting tests plus the F2b, F1 and D2-D5
suites). The D2-D5 suites ran unchanged, so the default path (`hoist_validation=False`) is
unaffected.

`hoist_validation=True` validates once per forward in `prepare_forward` and builds each
request's slots, gather indices and visibility mask once, instead of on every layer. Outputs are
meant to be bit-identical to the default path; the tests check logits and cached K/V with exact
equality, and the real-model cases below produced identical tokens in every trial.

TinyLlama FP16, pure decode steps, identical prompts, prefix caching off, plain wall time with no
profiler. Five trials per case with alternating order after a discarded warmup trial; eight
steps per trial. Ratio is baseline over hoisted step time, so above 1 means hoisting is faster.

| Requests | Context | Baseline ms/step (median) | Hoisted ms/step (median) | Per-trial ratios |
|---|---|---|---|---|
| 1 | 128 | 68.8 | 41.4 | 1.74, 1.81, 1.74, 1.71, 1.59 |
| 4 | 128 | 170.0 | 76.9 | 1.76, 2.61, 2.02, 2.21, 2.55 |
| 1 | 512 | 64.5 | 40.1 | 1.78, 1.55, 1.59, 1.61, 1.63 |
| 4 | 512 | 156.7 | 78.8 | 2.09, 2.57, 2.07, 2.52, 1.93 |

Profiled counts per decode step, four requests at context 128:

| Variant | Stream syncs | Host copies | `item` calls | Kernel launches | `validate_request` calls |
|---|---|---|---|---|---|
| Baseline | 892 | 708 | 478 | 5,503 | 23 |
| Hoisted | 64 | 48 | 38 | 2,611 | 1 |

What this shows: the per-layer checks were a large share of the decode step. Removing them
alone made steps about 1.6 to 1.8 times faster for one request and about 1.9 to 2.6 times
faster for four. The change removed waits, repeated index-building kernels, small host-to-device
copies and the per-call mask check together, and kernel launches fell by more than half, so the
gain should not be credited to the waits alone. Step time after hoisting is about 40 ms for one
request and about 77 ms for four, with little difference between 128 and 512 tokens of context,
which points at per-request overhead and launch count rather than attention reads.

Limits: one model, one T4 with slow stretches (ratios ranged widely for four requests), pure
decode only, eight steps per trial. Prefill, prefix caching with hoisting at the real model,
HTTP serving and a long-context sweep were not timed. Hoisting remains opt-in.

## F2b status

[F2b_decode_step_profile.json](F2b_decode_step_profile.json) was archived from the complete
user-supplied Colab output on December 25, 2026. Its original timestamp
`2026-12-25T05:26:30Z`, source `224dbbb`, T4 environment and test log are preserved: 93 tests
passed in 19.04 seconds, with no skips (the profiling-helper tests plus D5).

TinyLlama FP16 decode steps, eight per case, identical prompts, prefix caching off. "Plain" is
the unprofiled wall time; "GPU busy" and the counts come from the profiler.

| Requests | Context | Plain ms/step | Kernel launches/step | Stream syncs/step | `item` calls/step |
|---|---|---|---|---|---|
| 1 | 128 | 67.4 | 2,424 | 328 | 190 |
| 4 | 128 | 194.8 | 5,503 | 892 | 478 |
| 1 | 512 | 109.1 | not recorded | 328 | 190 |
| 4 | 512 | 198.9 | not recorded | 892 | 478 |

The structure held: 22 `attend`, 22 `slot_mapping` and 23 `validate_request` calls per step.

**The result is inconclusive for its stated question, for two reasons found afterwards.**

1. **GPU busy time is inflated.** Profiled GPU-busy time (90, 301, 119 and 287 ms) exceeds the
   plain wall time in every case (67, 195, 109 and 199 ms), which is impossible if it were
   accurate. The 72 to 100 percent busy fractions are therefore not usable.
2. **Labeled CPU time includes waiting.** `validate_request` and `slot_mapping` are the first
   calls to sync, so their CPU time includes waiting for GPU work queued earlier. The
   roughly 40 ms of "bookkeeping" overstates the cost of validation itself.

What the data does support:

- A single-request step issues about 2,400 kernel launches, 330 stream syncs and 490 host
  copies. Only about 155 matrix multiplications are weight reads, so most launches are small
  operations around them.
- Step time scales with the number of requests (67 to 195 ms for one to four at context 128),
  as expected from a per-request Python loop. Context scaling is unclear: one request rose from
  67 to 109 ms at 512 tokens, but four requests did not rise (195 to 199 ms). Single runs of
  eight steps on a T4 with slow stretches cannot separate this from noise.

The data does not say how much of the time is validation, attention math or kernel launch
overhead. Resolving that needs a counterfactual: remove the syncs and time the step.

## F2a status

[F2a_paged_decode_kernel.json](F2a_paged_decode_kernel.json) was archived from the complete
user-supplied Colab output on December 24, 2026. Its original timestamp
`2026-12-24T13:29:31Z`, source `6d7ea80`, T4 environment and test log are preserved: all 113
kernel tests passed in 48.29 seconds, with no skips, on Triton 3.8.0 at compute capability 7.5.

The tests compare the Triton decode kernel with an independent float64 oracle on random paged
layouts: 40 FP32 and 40 FP16 fuzz cases with scrambled and shared block tables, block sizes 2
to 32, head dimensions 16 to 64 and group sizes 1 to 8. Unused blocks and unused tail slots are
poisoned with NaN. Further cases cover length 1, huge scores, identical keys, a strided query,
a match against the production gather path, and input validation. In the demo, the kernel
matched a naive gather within 2.4e-7 with finite output.

This validates the standalone kernel only. It does not read the engine's cache, has no
backend flag and makes no speed claim. The kernel does not use tensor cores. The memory-traffic
figures in the notebook (512 KiB read against 4,608 KiB of temporary writes for 512 positions)
are arithmetic, not measurements.

## F1d status

[F1d_prefix_cache_timing.json](F1d_prefix_cache_timing.json) was archived from the complete
user-supplied Colab output on December 24, 2026. Its original timestamp
`2026-12-24T12:09:06Z`, source `2a8689b`, T4 environment and test log are preserved:
all 319 tests passed in 22.45 seconds, with no skips (21 benchmark-harness tests plus the
298 earlier F1 and D2-D5 tests).

The FP32 gate (three requests, 32-token shared prefix, four outputs) produced identical tokens
with prefix caching off and on. Reused tokens were `[0, 32, 32]` and forward rows fell from
`51` to `[51, 19, 19]`.

Three FP16 cases ran six sequential requests each, with 16-token suffixes, eight outputs,
block size 16, a 128-row forward budget, one warmup per mode and three trials in alternating
order. FP16 tokens were equal in every trial, reused tokens matched the whole-block formula
and no request was preempted. Later requests (1 to 5) were measured; values are
min / median / max over 15 pooled requests.

| Shared prefix | Later-request rows off to on | Later TTFT ms, off | Later TTFT ms, on | Off/on later total-time ratio |
|---|---|---|---|---|
| 16 | 39 to 23 | 67.2 / 68.7 / 79.7 | 67.3 / 84.5 / 98.6 | 0.78, 0.93, 0.88 (per trial) |
| 128 | 151 to 23 | 133.8 / 146.4 / 190.7 | 67.8 / 69.3 / 82.1 | 1.38, 1.18, 1.23 |
| 512 | 535 to 23 | 326.7 / 340.8 / 429.7 | 65.6 / 69.0 / 98.9 | 1.51, 1.27, 1.53 |

The 16-token prefix saved forward rows but no time. Timings were noisy: several runs in both
modes show slow stretches of about 25 percent that end mid-run, so a three-trial median is not
a tail-latency or general speedup claim. The first request in "on" mode was slower than "off"
in all three trials at 16 tokens and in two of three at 512 tokens. That is unexplained; no
profiling was done. Per-step time looks nearly independent of row count at these sizes, and
later-request TTFT in "off" mode tracks the number of 128-row prefill chunks (cold-request medians of about 68 ms for one, 141 ms for two, 344 ms for five). That is consistent with, not proof of, step-count-limited
prefill. Decode, HTTP, tokenizer cost and eviction pressure were not measured.

## F1c status

[F1c_engine_integration.json](F1c_engine_integration.json) was archived from the complete
user-supplied Colab output on December 24, 2026. Its original timestamp
`2026-12-24T11:51:40Z`, source `ad9b90b`, T4 environment and test log are preserved:
all 298 tests passed in 13.58 seconds, with no skips (30 F1a, 23 F1b, 7 F1c engine,
2 F1c scheduler, 53 D2, 56 D3, 51 D4 and 76 D5). The D2-D5 suites ran unchanged, so the
default (prefix caching off) behavior is unaffected.

An earlier run at the same source passed 296 tests but did not include the scheduler tests,
because the Colab tab still held the old notebook. It is not archived. The randomized
real-model test (`test_shared_prefix_workloads_match_generate`) printed `preemptions: 0`, so
it never forced preemption. Preemption with cached and shared blocks is covered by the two
deterministic scheduler tests in `tests/test_f1_prefix_scheduler.py`. These are policy-only
simulations without a model.

The scripted-model demos recorded 21 forward rows with prefix caching off against 9 with
it on for three requests sharing a six-token prefix, with identical outputs and 12 tokens
reused. That counts rows, not time: it makes no speed claim. Retry after an injected
forward failure did not re-claim the prefix.

## F1b status

[F1b_cached_blocks.json](F1b_cached_blocks.json) was archived from the complete
user-supplied Colab output on December 21, 2026. Its original timestamp
`2026-12-21T13:43:20Z`, source `9a32e6e`, T4 environment and test log are preserved:
all 289 tests passed in 25.42 seconds, with no skips (30 F1a, 23 F1b, 53 D2, 56 D3,
51 D4 and 76 D5). The D2-D5 suites ran unchanged, so the default (prefix caching off)
behavior is unaffected. The demos recorded the live/cached/empty state trace, tail-first
eviction, an atomic refusal when only live blocks remained, and a shared-prefix lifecycle
through `ManagedPagedKVCache(prefix_caching=True)`. They use a stub model, so this makes
no engine integration or speed claim.

## F1a status

[F1a_prefix_index.json](F1a_prefix_index.json) was archived from the complete
user-supplied Colab output on December 21, 2026. Its original timestamp
`2026-12-21T13:20:43Z`, source `ddd26e9` and test log are preserved: all 30
`tests/test_f1_prefix_index.py` tests passed in 0.11 seconds. The runtime had a
T4 attached, but the lesson is pure Python (`gpu_used` is false). This validates
only the hash-chain lookup table; no engine integration or speed claim exists yet.

## E2 status

[E2_engine_vs_hf.json](E2_engine_vs_hf.json) was archived from the complete
user-supplied Colab output on November 11, 2026. Its original timestamp
`2026-11-11T09:09:06Z`, source `92de867`, T4 environment and test log are preserved:
all 119 D5/E2 tests passed in 24.16 seconds, with no skips.

The FP32 gate (two requests, 16 prompt tokens, four outputs) and all measured
FP16 continuations matched HF. Each FP16 case has three alternating paired
trials after one full warmup per mode. Every timed engine run recorded zero
preemptions and all blocks free. HF used SDPA and DynamicCache; TinyServe used
PyTorch paged gather. These direct token-ID timings include observation costs,
exclude TinyServe pool setup and include HF dynamic-cache setup.

Output tokens/s below are **min / median / max**, not confidence intervals:

| B | P | TinyServe output tokens/s | HF output tokens/s | Median TTFT ms, TinyServe / HF |
|---|---|---|---|---|
| 1 | 32 | 12.13 / 14.36 / 14.54 | 33.12 / 38.23 / 40.62 | 71.79 / 29.07 |
| 4 | 32 | 22.20 / 24.68 / 25.13 | 101.97 / 118.16 / 121.91 | 162.22 / 36.62 |
| 1 | 128 | 13.69 / 14.38 / 14.57 | 38.27 / 40.60 / 41.64 | 89.22 / 29.18 |
| 4 | 128 | 19.74 / 21.29 / 22.77 | 101.09 / 130.26 / 137.19 | 394.10 / 72.22 |

HF was faster in all four cases. Paired median HF speed factors were
2.73x, 4.70x, 2.82x and 5.72x respectively. No speedup threshold was required.
The largest FP16 pool held 12,976,128 bytes (36 blocks).

Every summary was recomputed from raw trials, including timing intervals,
throughput, paired ratios and allocator deltas. Counts, token equality,
pool arithmetic and release were checked without executing model code locally.
The archive matches the supplied JSON bytes after removing only Markdown fences.
Preserve the successful [E2 notebook](../notebooks/E2_engine_vs_hf.ipynb)
outputs separately. This does not establish HTTP latency, universal FP16
equivalence, production p99 or the cause of the performance gap.

## E1 status

[E1_streaming_server.json](E1_streaming_server.json) was archived from the
complete user-supplied Colab output on November 11, 2026. The original timestamp
`2026-11-11T08:31:24Z`, T4 environment, source `cee6f49` and test log are preserved:
all 114 D5/E1 tests passed in 22.90 seconds, with no skips.

The FP32 live-loopback demo records health/model discovery, JSON/SSE text
and token histories matching direct generation, and eight forwards shared
by the two concurrent clients. Completed requests each generated eight tokens;
the streamed text arrived in three content chunks of 2-11 characters.
The disconnected request was cancelled after three tokens. Unsupported
options returned HTTP 400. All 16 blocks were released, block tables were
empty, and shutdown closed the engine.

The fixed KV pool held 11,534,336 bytes (11 MiB). The archive was checked
for byte equality with the supplied JSON after removing only Markdown fences.
Counts, schemas, parity, ownership, memory arithmetic and release were checked
without executing model code locally. Preserve the successful
[E1 notebook](../notebooks/E1_streaming_server.ipynb) outputs separately.
This validates the documented loopback-only subset, not public deployment,
full OpenAI compatibility or performance. E2 owns timing measurements.

## D5 status

[D5_engine.json](D5_engine.json) was archived from the complete user-supplied
Colab output on November 10, 2026. The original timestamp
`2026-11-10T09:35:14Z`, T4 environment, source `d013743` and test log are preserved:
422 tests passed and one two-GPU test was skipped.

The three FP32 scenarios record 18, 12 and 13 successful scheduled rows.
The latter two include two and three recomputed rows respectively.
All 43 rows passed reference argmax checks; HF absolute differences ranged
from zero to 3.6239624e-5. The injected failure snapshot is unchanged before
retry. Seeded outputs/RNG states, EOS, zero budgets, invalid admission,
cancellation, block conservation and final release are recorded.

Five FP16 rows passed same-precision paging checks, with per-row maximum
absolute differences ranging from zero to 0.015625 under the relative/absolute
tolerance. All four sampled greedy choices matched rounded-weight FP32.
FP16/FP32 per-row maxima ranged from 0.00964546 to 0.12116957; this run does
not claim a universal cross-precision score bound or logit equivalence.

The archive was checked for equality with the supplied JSON after removing
only its Markdown fence. Timelines, counts, pool bytes and recorded summaries
were checked without executing model code locally. Preserve the successful
[D5 notebook](../notebooks/D5_engine.ipynb) outputs separately.
Memory planning is not an OOM guarantee. E1's separate run is archived above.

## D4 status

[D4_scheduler.json](D4_scheduler.json) was archived from the user's complete
Colab output on November 4, 2026. It preserves timestamp
`2026-11-04T12:54:48Z`, source commit `47ea839`, T4 environment and test output.
The run records 304 passed B8/C2/C3/D1/D2/D3/D4 tests and one skipped two-GPU test.

Both scenarios contain their complete timelines: three continuous-batching
steps and eight preemption/recomputation steps. The latter records request 1
being preempted at logical progress two, rebuilding its two-token prefix, and
resuming decode. Its ten logical token positions require twelve model rows,
including two replay rows. Both pools finish with every block free.

Seventeen request comparisons cover 22 new/replayed logits rows, all with
matching no-cache/HF argmax choices. Numerical ranges, token budgets, retained
token histories, slot mappings, ownership snapshots and pool bytes were checked
against recorded fields without local model execution. The archived payload
equals the supplied JSON, with no regenerated timestamps or environment data.
Retain the successful [D4 notebook](../notebooks/D4_scheduler.ipynb) with outputs
separately; no notebook outputs were fabricated.

## D3 status

[D3_block_manager.json](D3_block_manager.json) was archived from the user's
complete Colab output on November 4, 2026. It preserves timestamp
`2026-11-04T05:02:37Z`, source commit `e176350`, T4 environment and test output.
The run records 253 passed B8/C2/C3/D1/D2/D3 tests and one skipped two-GPU test.

All four demo stages are present, including the previously missing failure
snapshot and boundary-crossing retry. Request 0 stayed at committed length
three after the injected error, then reached five after retry. Reused blocks,
mixed work, reset and final release are recorded. Six request comparisons
cover fourteen logits rows, all with equal argmax choices.

The JSON payload was checked for equality with the supplied text. State
conservation, slot mappings, pool bytes and numerical ranges were checked
without running models or tests locally. No notebook outputs were fabricated;
retain the successful [D3 notebook](../notebooks/D3_block_manager.ipynb) with
outputs separately.

## Recovered archive

The following files were recovered from complete JSON text printed in the
saved notebook outputs. The archive preserves the original payloads and
metadata; it does not regenerate results with today's environment.

| JSON | Source notebook |
|---|---|
| [B3_rope.json](B3_rope.json) | [B3_rope.ipynb](../notebooks/B3_rope.ipynb) |
| [B4_attention.json](B4_attention.json) | [B4_attention.ipynb](../notebooks/B4_attention.ipynb) |
| [B5_gqa.json](B5_gqa.json) | [B5_gqa.ipynb](../notebooks/B5_gqa.ipynb) |
| [B6_mlp.json](B6_mlp.json) | [B6_mlp.ipynb](../notebooks/B6_mlp.ipynb) |
| [B7_decoder_layer.json](B7_decoder_layer.json) | [B7_decoder_layer.ipynb](../notebooks/B7_decoder_layer.ipynb) |
| [B8_full_model.json](B8_full_model.json) | [B8_full_model.ipynb](../notebooks/B8_full_model.ipynb) |
| [C1_sampling.json](C1_sampling.json) | [C1_sampling.ipynb](../notebooks/C1_sampling.ipynb) |
| [C2_generation.json](C2_generation.json) | [C2_generation.ipynb](../notebooks/C2_generation.ipynb) |

Each recovered JSON was parsed and checked for equality with the notebook's
printed payload. Existing notebook outputs were not modified. B3's JSON
does not contain pytest stdout; its 16-test result is in the notebook.
Test counts for B4-C2 describe each notebook's selected tests, not independent
counts that can be added together.

## C3 status

[C3_kv_cache.json](C3_kv_cache.json) was archived from the user's pasted
Colab output on November 1, 2026. It preserves the original timestamp,
T4 environment and source commit `7b3969f`.

The result records 139 passed B8/C1/C2/C3 tests, one two-GPU test skipped,
20 greedy parity steps and successful reset, replay and boundary checks.
This is runtime evidence supplied by the user, not a local test run.
It does not claim that the repository notebook contains the complete
successful run's outputs. Preserve the successful Colab notebook separately.

Save both the JSON and notebook with outputs before replacing a Colab runtime.

## C4 status

[C4_cache_curve.json](C4_cache_curve.json) was archived from the user's complete
Colab result on November 1, 2026, preserving timestamp, T4 environment and
source commit `e50ae86`. It records 101 passed tests and one skipped test,
eight unique measured cases, and three paired trials per case.

Trial ordering, token counts, tokens/s, speedup ratios, summary ranges,
theoretical KV bytes and the shared sweep point were checked against the
raw records without running the benchmark locally.

The JSON reports both plot paths. Their PNG contents were not supplied in
the pasted result and are not archived here. Retain the Colab PNGs and the
successful notebook with outputs separately.

## D2 status

[D2_paged_cache.json](D2_paged_cache.json) was archived from the user's Colab
output on November 3, 2026. It preserves the original timestamp, T4 environment,
Transformers `5.22.0` and source commit `5f14f9c`.

The record contains 197 passed tests and one skipped two-GPU test, with
ordered/scrambled parity, mixed cached batches, pause/resume and reset evidence.
Physical slot mappings, per-request stage lengths, numerical ranges and pool
bytes were checked against recorded fields without model execution locally.
Retain the successful notebook with outputs separately. This is correctness
evidence, not a paged-attention performance claim.

## D1 status

[D1_flattened_batching.json](D1_flattened_batching.json) was archived from the
user's Colab output on November 1, 2026. Original timestamp, T4 environment
and source commit `0044311` are preserved.

The record contains 140 passed tests with no skips, three-request packed
parity, last-row routing, zero cross-request isolation differences and zero
reordering differences. Layout, mask, numerical ranges and token routing
were checked against its recorded fields without executing models locally.
This is correctness evidence, not a batching performance claim. Retain the
successful notebook with outputs separately.
