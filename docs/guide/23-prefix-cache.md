# 23. Reuse a shared prefix (F1)

Code: [prefix_index.py](../../tinyserve/engine/prefix_index.py),
[prefix_allocator.py](../../tinyserve/engine/prefix_allocator.py),
[paged_cache.py](../../tinyserve/paged_cache.py),
[scheduler.py](../../tinyserve/engine/scheduler.py),
[engine.py](../../tinyserve/engine/engine.py),
[prefix_cache.py](../../bench/prefix_cache.py).
Tests: [index](../../tests/test_f1_prefix_index.py),
[allocator and cache](../../tests/test_f1_prefix_allocator.py),
[scheduler](../../tests/test_f1_prefix_scheduler.py),
[engine](../../tests/test_f1_prefix_engine.py),
[benchmark harness](../../tests/test_f1_bench.py).
Notebooks: [F1a](../../notebooks/F1a_prefix_index.ipynb),
[F1b](../../notebooks/F1b_cached_blocks.ipynb),
[F1c](../../notebooks/F1c_engine_integration.ipynb),
[F1d](../../notebooks/F1d_prefix_cache_timing.ipynb).

## Status and scope

This is a **stretch** chapter, outside the 22-chapter core. F1a, F1b and F1c are
validated by archived Colab runs:
[F1a](../../results/F1a_prefix_index.json) (30 tests),
[F1b](../../results/F1b_cached_blocks.json) (289 tests with the D2-D5 regressions) and
[F1c](../../results/F1c_engine_integration.json) (298 tests). Those runs use a stub or
scripted model, so they prove accounting and row counts, not speed.
[F1d](../../results/F1d_prefix_cache_timing.json) (319 tests) measures real TinyLlama on a T4.

Everything is **opt-in**: `prefix_caching=False` is the default, so D3-E2 behavior and
evidence are unchanged. No copy-on-write, partial-block sharing, cross-model sharing,
HTTP exposure or CPU offloading exists.

## The problem

Many requests begin with the same tokens, such as a fixed system prompt. Without a prefix
cache, every request runs those tokens through the model again and stores identical K/V
again. Prefill work is repeated for no reason.

K/V at position `p` depends only on tokens `0..p`: attention is causal, and RoPE uses the
position. The same tokens in the same positions always produce the same K/V, so stored
blocks can be reused.

## Name a block by its whole prefix

A block's own tokens are not enough. Two prompts can contain the same four tokens in block 2
after different earlier tokens, and their K/V differs. So each block is named by a **chain
hash**:

```text
name0 = hash(root,  tokens of block 0)
name1 = hash(name0, tokens of block 1)
name2 = hash(name1, tokens of block 2)
```

Changing any early token changes every later name, so a hit on `name2` proves the whole
prefix matches. The root includes a salt for the model dtype, layer count, KV heads and head
dimension, so FP16 K/V is never served to an FP32 model.

Three safety rules:

1. **Never share the final prompt token.** Its logits choose the first output token, and a
   cache stores K/V, not logits. Sharing is capped at `(length - 1) // block_size` blocks.
   Shared blocks are therefore always full and never written, which is why no copy-on-write
   is needed. The cost is at most one block of recomputation.
2. **Share only full blocks.** A partly filled block is still being written.
3. **Verify tokens, not just the hash.** Each entry stores its block's tokens, and a hit
   compares them. A hash collision becomes a miss, not wrong K/V.

## Three block states

D3 had two states, live and free. A prefix cache needs a third:

| State | Reference count | Contents |
|---|---|---|
| live | above 0 | owned by a request |
| cached | 0, still indexed | valid K/V kept for reuse |
| empty | 0, not indexed | ready to allocate |

The pool rule becomes `empty + cached + live = pool`, and cached blocks count as obtainable
capacity. Three moves:

- **Finish:** a request's blocks are released **tail-first**. Indexed blocks become cached.
- **Hit:** a new request claims cached blocks with `retain`, with no recomputation.
- **Pressure:** allocation uses empty blocks first, then evicts the **oldest** cached block
  and tells the index to forget it. A live block is never reclaimed.

Forgetting a block makes later blocks of its chain unreachable, because matching walks from
the start and stops at the first miss. Tail-first release makes a chain's end the oldest,
so the head survives longest. If the index were not told about an eviction, a later request
could read storage that now holds different K/V without any error.

## Integration with the scheduler and engine

The scheduler knows only counts, so the engine gives it a function returning each request's
first tokens. Four details matter:

1. **Match when a request is first scheduled, not when it is added.** Cached blocks can be
   evicted while it waits.
2. **Claim before allocating.** `admit_with_prefix` retains the matched blocks first, so the
   same step's allocation cannot evict them. The scheduler also stops counting those cached
   blocks as spare capacity, since claiming makes them live.
3. **Raise `processed_tokens` to the reused length.** The scheduler asserts cached tokens never
   exceed it, and a hit puts tokens in the cache before any forward ran.
4. **Register after the commit, before the release.** Newly full blocks are indexed after a
   successful forward, and before `complete_step` can release a finished request.

Preemption accounting changed too. A victim's shared blocks free memory only after every
reference to them is released, so the scheduler tallies the references the chosen victims
would drop and credits a block once all of them are counted. A forward failure retries the
pending plan without claiming the prefix a second time.

## Evidence and what it does not show

The scripted-model demo ran three requests sharing a six-token prefix: 21 forward rows with
caching off, 9 with it on, identical outputs. That counts rows, not time.

The randomized real-model engine test matched plain `generate` but printed
`preemptions: 0`, so it never forced preemption. Two deterministic scheduler tests cover
that instead: claiming cached hit blocks is not counted as spare capacity, and preempting a
request with shared blocks frees only its unshared blocks. The first Colab run of F1c did
not include them, because the open notebook was stale. Only the complete second run is
archived.

## What the real model showed (F1d)

The FP32 gate gave identical tokens with caching off and on. In FP16, tokens were equal in all
trials, and reused tokens matched the whole-block formula exactly. Six sequential requests
shared a prefix; later requests (1 to 5) are compared, with medians over 15 requests:

| Shared prefix | Later-request rows, off to on | Later TTFT, off to on | Off/on total-time ratio per trial |
|---|---|---|---|
| 16 tokens | 39 to 23 | 68.7 to 84.5 ms | 0.78, 0.93, 0.88 |
| 128 tokens | 151 to 23 | 146.4 to 69.3 ms | 1.38, 1.18, 1.23 |
| 512 tokens | 535 to 23 | 340.8 to 69.0 ms | 1.51, 1.27, 1.53 |

Four lessons from this table:

- **Skipped rows are not skipped time.** The 16-token prefix skipped 41 percent of rows and
  saved no time. Time per engine step was nearly independent of row count at these sizes
  (about 67 ms whether a step ran 1 row or 32), and prefill runs in 128-row chunks. Off-mode
  TTFT of about 68, 141 and 344 ms matches one, two and five chunks. Caching helps when it
  removes whole prefill steps. This is consistent with the data but was not profiled.
- **Total time improves less than TTFT.** Decode is unchanged, so a 512-token prefix cut TTFT
  about fivefold but total time only about 1.5 times.
- **The timings are noisy.** Several runs in both modes show slow stretches of about 25
  percent that end mid-run, so a deterministic overhead is an unlikely cause. Three trials
  support a direction, not a tail-latency or general speedup claim.
- **One effect is unexplained.** The first request in "on" mode was slower than in "off" mode
  in all three trials at 16 tokens and in two of three at 512 tokens, although nothing is
  cached for it. No profiling was done.

Decode, HTTP, tokenizer cost and eviction pressure were not measured, and the suffix tokens
are arbitrary valid IDs.

What prefix caching can and cannot do:

- It removes **prefill rows only**. Decode still takes one step per output token.
- A prefix shorter than one block saves nothing, and a prefix that is not a multiple of the
  block size loses the partly shared block.
- It needs an exact token match. A different system prompt or one changed token near the
  start misses everything after it.
- Reused K/V was computed in a different batch shape, so FP16 outputs may differ slightly
  from a fresh run. FP32 token equality is the exact gate.

## Three interview questions

1. Why must a block's name depend on every earlier block?
   Its K/V depends on all earlier tokens through attention and position. Naming it by its own
   tokens could serve K/V computed after a different prefix.
2. Why is the final prompt token never shared, and what does that remove?
   Its logits are needed to pick the first output token. Because shared blocks are then always
   full and unwritten, copy-on-write is unnecessary.
3. What goes wrong if an evicted block stays in the index?
   A later request matches it and reads storage that now holds other K/V. The tokens compare
   equal, so no check catches it, and the model gives plausible but wrong output.
