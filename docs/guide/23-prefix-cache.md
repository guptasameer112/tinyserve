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
scripted model, so they prove accounting and row counts, not speed. F1d measures the real
model; its status is in the [results index](../../results/README.md).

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

F1d adds the real-model questions: whether FP32 tokens match exactly, how many rows a shared
prefix skips, and whether later requests get faster. It records ratios and asserts only the
deterministic row accounting.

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
