# 24. Make decode steps cheap (F2)

Code: [paged_decode.py](../../tinyserve/kernels/paged_decode.py),
[paged_cache.py](../../tinyserve/paged_cache.py),
[step_profile.py](../../bench/step_profile.py).
Tests: [kernel](../../tests/test_f2_paged_decode.py),
[profiling](../../tests/test_f2_profile.py),
[hoisting](../../tests/test_f2_hoist.py),
[backend](../../tests/test_f2_backend.py).
Notebooks: [F2a](../../notebooks/F2a_paged_decode_kernel.ipynb),
[F2b](../../notebooks/F2b_decode_step_profile.ipynb),
[F2c](../../notebooks/F2c_hoisted_validation.ipynb),
[F2d](../../notebooks/F2d_kernel_backend.ipynb).

## Status and scope

This is a **stretch** chapter. Each step has an archived Colab run:
[F2a](../../results/F2a_paged_decode_kernel.json) (113 kernel tests),
[F2b](../../results/F2b_decode_step_profile.json) (93 tests, inconclusive for its stated question),
[F2c](../../results/F2c_hoisted_validation.json) (334 tests) and
[F2d](../../results/F2d_kernel_backend.json) (455 tests). Everything is **opt-in**:
`hoist_validation=False` and `attention_backend="gather"` are the defaults, so the earlier chapters'
behavior and evidence are unchanged. Speed figures are for TinyLlama in FP16 on one T4, in pure
decode steps. Prefill, serving and long-run output quality were not measured.

## Start from a measurement

E2 and F1d showed that a TinyServe decode step cost about 67 ms for one request, however many rows
it processed, and that the step grew with the number of requests. The model's weights account for
only a few milliseconds of memory traffic per step. So the time was going somewhere else.

## Two kinds of work in a layer

Every one of the 22 layers does two different jobs.

- **The real computation** differs per layer: different weights, different Q/K/V, different values
  written to the cache.
- **The bookkeeping** answers questions about *where things are*: which rows belong to which
  request, which block and slot a position maps to, whether positions are consecutive.

Think of the cache as a 22-floor building with the same room numbers on every floor. The
contents differ per floor. The addresses do not. The cache really is shaped
`(layers, blocks, slots, heads, dim)`, so asking "is this address valid?" on every floor repeats
one answer 22 times.

Before F2c, each layer's `attend` ran `validate_request`, then `slot_mapping` (which validated the
layout again), then for each request rebuilt its block table as a tensor and built gather indices
and a mask, and finally `reference_attention` checked that every query sees a key. By my reading of
the code that is roughly 12 to 14 waits per layer for one request. F2b measured 328 stream syncs per
step, which matches that magnitude; the per-layer split itself was not measured.

## Why a wait costs more than the wait

The CPU normally runs ahead of the GPU: it queues work and moves on. Calls such as `.item()`,
`.tolist()`, `.nonzero()` and `bool(tensor.any())` need the answer in Python now, so the CPU stops
until the GPU has finished everything queued. That costs three things:

1. **The wait**, which includes earlier layers' real work, not only the check.
2. **GPU idle time**, because the queue is empty while Python decides what to do next.
3. **Lost overlap**: the CPU can no longer prepare the next layer while the GPU runs this one.

With waits, the CPU and GPU take turns and times add. Without them they overlap and time is closer
to the slower of the two. F2b's own demo showed it: 20 large matrix multiplications were queued in
0.9 ms and finished after 105 ms, and 200 tiny operations took 1.9 ms without syncs and 7.0 ms with
a sync after each.

## F2b: a measurement that did not answer its question

F2b tried to attribute step time with the PyTorch profiler and failed in two ways. Profiled
GPU-busy time exceeded the plain wall time, which cannot be true, and labeled CPU time for
validation included time spent waiting for earlier GPU work. Only the counts were dependable:
about 2,400 kernel launches, 330 stream syncs and 490 host copies per single-request step. The
lesson was to stop reading proportions from a distorting profiler and run a counterfactual instead.

## F2c: validate once per forward

Positions, block tables and committed lengths cannot change until the forward commits. So
`prepare_forward` validates once and builds a **plan**: append slots, each request's gather indices
and its visibility mask. Layers then append K/V, gather with ready-made indices and run attention.
The attention mask check is skipped because a token always sees itself.

The plan is used only if `attend` receives the same tensor objects it was built for. Committing,
reserving, releasing, resetting and admitting with a prefix all drop it, and a failed forward's stale
plan is replaced when the retry calls `prepare_forward`. The `reserve` rule is a safety net: in the
engine, tables only change between forwards. The arithmetic is unchanged, so outputs must be
bit-identical, and the tests check logits and cached K/V with exact equality.

One validation per forward, the commit, and sampling still wait for the GPU.

## F2d: a kernel that reads blocks in place

The gather path copied each request's K/V into a new tensor, copied each KV head eight times to
match the query heads, built a score matrix and a mask, then ran a softmax. The Triton kernel does
the lookup, scores, softmax and weighted sum in one pass.

In Triton you write one **program** that works on a **tile**. Our grid is
`(requests, KV heads)`. One program handles one request and one KV head, together with the eight
query heads that share that KV head. A **mask** hides slots past the request's length, so the kernel
never reads stale data. The address of a number is
`physical_block * stride_block + slot * stride_slot + kv_head * stride_head + dim`, and the block
table supplies `physical_block`. This is the D2 slot mapping, done in place.

Softmax needs the maximum score first, but the kernel sees one block at a time. **Online softmax**
keeps a running maximum `m`, a normalizer `l` and a weighted sum `acc`. When a block raises the
maximum, earlier values are multiplied by `exp(m_old - m_new)`, which re-measures them against the
new maximum. If the new block's maximum is lower, the factor is 1 and the new block simply adds in.
`output = acc / l`.

All eight query heads load each K tile once, which is the real GQA saving: no eight-fold copy.

**One-token requests only.** The kernel takes one query and one length per request. A decode token
sees its whole history, so that is correct. A prefill chunk has several new tokens whose causal
limits differ (token 0 sees one key, token 4 sees five), which one length cannot express. So
`prepare_forward` sends requests with exactly one new token to the kernel, in one launch per layer,
and keeps the gather path for the rest. The kernel does not use tensor cores.

Tests compare the kernel with a float64 oracle on random scrambled and shared block tables, and
poison every slot it must not read with NaN. A NaN cannot hide, where zeros could give a plausible
wrong answer. The kernel is close to the gather path, not bit-identical.

## Results

Medians in ms per decode step; each ratio compares neighbouring variants.

| Requests | Context | Baseline | Hoisted | Kernel | Hoisted/kernel | Baseline/kernel |
|---|---|---|---|---|---|---|
| 1 | 128 | 67.1 | 41.3 | 31.4 | 1.32 | 2.14 |
| 4 | 128 | 155.4 | 79.1 | 35.7 | 2.21 | 4.35 |
| 8 | 128 | 302.2 | 129.7 | 39.1 | 3.32 | 7.73 |
| 1 | 512 | 65.4 | 39.2 | 31.2 | 1.25 | 2.09 |
| 4 | 512 | 153.8 | 79.2 | 33.5 | 2.36 | 4.59 |

Kernel launches per step at four requests fell from 5,503 to 2,611 to 1,175, and stream syncs from
892 to 64. With the kernel, step time barely grows with request count (31.4, 35.7 and 39.1 ms for one,
four and eight requests), so the per-request Python loop and its gather chain were most of the
remaining cost. Tokens matched the baseline in every FP16 trial, recorded and not guaranteed, and
were exactly equal in FP32.

Predictions were written down before each measurement. The F2c suspicion held in direction and
was larger than expected. The F2d prediction of a 10 to 40 percent further gain held for one
request and was far too low for four and eight.

What these figures do not show: prefill, mixed steps with prefix caching at the real model, HTTP
serving, long outputs, and a controlled comparison with Hugging Face. One T4 has slow stretches, so
read ranges: one of five trials at one request and 512 tokens showed the kernel marginally slower.

## Four interview questions

1. Why can the same bookkeeping be done once per forward rather than once per layer?
   Positions, tables and lengths cannot change within a forward, and every layer uses the same
   addresses on its own layer's storage. Only the stored values differ.
2. Why does a GPU-to-CPU sync cost more than its own wait?
   The queue drains, the GPU idles while Python works, and the CPU can no longer prepare the next
   layer while the GPU runs this one.
3. Why does the kernel handle one-token requests only?
   It takes one query and one length per request, and a multi-token chunk needs a different causal
   limit for each token.
4. Why measure a counterfactual after the profiler failed?
   The profiler distorted its own numbers. Removing the suspected cost and timing the step answers
   the question directly.
