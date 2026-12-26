# 25. Read the performance evidence (F4)

Notebook: [F4](../../notebooks/F4_ablation_mbu.ipynb).
Code: [ablation.py](../../bench/ablation.py).
Tests: [test_f4_ablation.py](../../tests/test_f4_ablation.py).
Result: [F4_ablation.json](../../results/F4_ablation.json).

## What F4 runs

F4 reads five saved experiments and builds four tables. It does not load the model, run
inference, or measure GPU time. The CPU Colab run passed all 10 tests with no skips. The tests
check the arithmetic on small examples, then check that the real archives build the expected
tables. The saved result preserves the timestamp and commit for each source experiment.

## 1. Decode: change one thing at a time

An **ablation** compares configurations that differ by a specific change. In
[F2d](../../results/F2d_kernel_backend.json), baseline to hoisted moves repeated checks and setup
out of each attention layer and into one preparation per forward. Hoisted to kernel adds the
Triton attention path on top. Neither change reduces the size of the model weights.

Start with the [A3](../../results/A3_hf_baseline.json) inputs: TinyLlama has about 2.2 GB of
FP16 weights, and the T4 memory bandwidth benchmark measured 241 GB/s. If a step streams one
model's worth of weights at that rate, it takes about **9.13 ms**. This is a weight-only reference
under those assumptions, not a hard hardware limit.

```text
weight-only floor = weight bytes / measured bandwidth
MBU = steps per second * weight bytes / measured bandwidth
    = weight-only floor / observed step time
```

MBU is *model bandwidth utilization*. It counts one model's worth of weights **per step**,
not per request. It does not measure actual memory traffic or how busy the GPU was.

| Requests | Starting context | Baseline ms | Hoisted ms | Kernel ms | Kernel MBU | HF A3 ms |
|---|---|---|---|---|---|---|
| 1 | 128 | 67.1 | 41.3 | 31.4 | 29% | 30.9 |
| 4 | 128 | 155.4 | 79.1 | 35.7 | 26% | 32.4 |
| 8 | 128 | 302.2 | 129.7 | 39.1 | 23% | 31.9 |
| 1 | 512 | 65.4 | 39.2 | 31.2 | 29% | |
| 4 | 512 | 153.8 | 79.2 | 33.5 | 27% | |

At one request and 128 tokens, the time above the 9.13 ms reference fell from 58.0 to 32.2 to
22.2 ms. This is a gap to the reference, not a timing breakdown. It does not tell us how much
time went to slower weight reads, KV-cache traffic, compute, Python, or synchronization.

At eight requests the kernel step takes a little longer, so MBU falls. But the batched forward
produces eight tokens instead of one, so decode throughput rises. Sharing the weight work is
a feature of batching; Triton makes the attention portion of that batched step cheaper.

The kernel steps were 1.02x, 1.10x, and 1.22x the A3 HF steps at 1, 4, and 8 requests. These
match the notebook's expected range, as do the MBU and time-gap estimates. The expectations
were based on existing measurements, so this confirms the calculations, not a new performance
prediction. HF in A3 is a separate-session reference, not a controlled head-to-head result.

## 2. End to end: faster decode is not the whole story

[E2b](../../results/E2b_engine_vs_hf_backends.json) includes prompt processing as well as
generation. At four 128-token prompts, throughput rose from 23.3 tokens/s by default to 43.6
with hoisting and 85.0 with Triton. HF was still faster in that comparison.

[E2c](../../results/E2c_prefill_budget.json) kept Triton and varied the row budget. In that
separate sweep, raising the budget from 128 to 512 let four 128-token prompts fit in one
forward. Median time to first token (TTFT) fell from 204.0 to 84.9 ms. Larger steps are not
always better: at four 512-token prompts, the maximum gap between generated tokens grew from
71 ms at budget 128 to 230 ms at budget 1024. A decoding request can wait behind a large
prefill step. Compare variants within each experiment, not E2b's numbers directly against E2c's.

## 3. Prefix cache: skip rows rather than making them cheaper

[F1d](../../results/F1d_prefix_cache_timing.json) reused cached prompt K/V. With a 128-token
shared prefix, the later request processed 23 rows instead of 151, and its median TTFT fell
from 146.4 to 69.3 ms. With a 16-token prefix, the later request also saved rows, but its TTFT
did not improve. Count saved work and measure latency separately.

## 4. Prefill: row count is useful but incomplete

F4 fits a line to the E2c cases in which all prompt rows fit in one forward. The rough fit is
**31.3 ms + 0.123 ms per row**. It uses TTFT as a proxy for step cost, so the intercept is
not a measured fixed cost. The fit also mixes prompt shapes: at budget 512, four 128-token
prompts had a median TTFT of about 85 ms, while one 512-token prompt took about 102 ms.
One row count is not enough to predict latency, and the fit does not identify the cause
of the remaining prefill gap to HF.

## Explain it back

1. Why can MBU fall while decode throughput rises?
2. Why can't you call 22.2 ms above the weight-only floor "time spent in Python"?
3. Which change makes a step cheaper, which packs more rows into a step, and which skips rows?
4. Why is the A3 HF number a reference rather than a controlled comparison?
