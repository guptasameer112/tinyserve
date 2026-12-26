# 26. Profile and speed up prefill (E2d-E2f)

[E2d: profiling notebook](../../notebooks/E2d_prefill_profile.ipynb).
[E2e: controlled attention swap](../../notebooks/E2e_prefill_sdpa.ipynb).
[E2f: integrated backend](../../notebooks/E2f_prefill_backend.ipynb).

Faster decode did not fix the delay before the first token. **Prefill** processes the
prompt and fills the key/value (K/V) cache. The final prompt row predicts the first
output token. We wanted to know why processing one 512-token prompt still took
longer in TinyServe than in Hugging Face Transformers (HF).

## E2d: Locate the gap before changing code

[E2d](../../results/E2d_prefill_profile.json) measured one FP16 TinyLlama prompt on
a Colab T4. With a 16-token output budget, plain time to first token (TTFT) was
**98.24 ms versus 49.19 ms** for HF. The wall clock stopped when the first token
ID was ready and the GPU had finished its work.

A separate one-output probe used a synchronized timer around the model forward.
Its median forward times were **102.84 ms versus 58.16 ms**. Across trial pairs,
the median gap was 44.57 ms inside the forward and 43.70 ms in TTFT. TinyServe
spent slightly less time outside the forward. This put the gap inside the model
for this workload, not in the scheduler or other work outside the forward.

The vocabulary head was a plausible suspect: TinyServe scored 512 rows and HF
scored one. But the median measured projection spans were only **2.07 ms versus
0.53 ms**. The TinyServe span excluded its later FP32 conversion, so this was not
a complete accounting of vocabulary-related work. The measured projection gap
alone was too small to explain most of the forward gap.

The [probe](../../bench/prefill_profile.py) also ran PyTorch Profiler separately.
A profiler records the operators and GPU work a program runs. The trace showed
that HF used efficient CUDA attention while TinyServe computed reference attention
after gathering K/V. That was a clue, not proof of cause. Tracing can change timing,
so we used unprofiled runs for the speed comparison.

## E2e: Change only the multi-token attention calculation

**Scaled dot-product attention (SDPA)** names the calculation: score each key
against a query, mask out disallowed keys, normalize the scores with softmax, then
use them to mix the values. TinyServe's reference path materializes the scores.
Efficient CUDA SDPA processes tiles and updates the softmax as it goes. It does
not have to write the full score and probability matrices to GPU memory.

[E2e](../../results/E2e_prefill_sdpa.json) forced efficient CUDA SDPA in a temporary
notebook patch. It kept the model, paged K/V gather, head expansion, mask,
scheduler, vocabulary projection and decode routing the same. Only the
multi-token attention calculation changed. On the same 512-token prompt,
the two plain passes each showed about **33% lower median paired TTFT**.
SDPA won all 12 plain pairs and produced the same greedy first token.
The separate forward probe measured a **35.46 ms** median paired saving.
This showed that the attention implementation mattered. It did not measure
how much of the earlier gap to HF remained.

## E2f: Integrate and check real routing

The default is still reference attention. Set `prefill_backend="sdpa"` with
`hoist_validation=True` on a CUDA FP16 model to opt in. The [paged cache](../../tinyserve/paged_cache.py)
still gathers each request's K/V in token order. In the hoisted path, the cache
sends requests with multiple new rows to [SDPA](../../tinyserve/models/gqa.py).
One-token requests still follow `attention_backend`. With Triton enabled,
the decode kernel reads K/V from the pages instead of gathering it first.
Unlike E2e, the integrated option lets PyTorch choose the SDPA kernel.

Why keep the explicit mask? A later chunk can have two query rows but six key
rows. If positions 0 through 3 are already cached, the query at position 4 can
see keys 0 through 4, and the query at position 5 can see all six. The mask
compares absolute positions, not row numbers within the new chunk.
The [tests](../../tests/test_e2f_prefill_backend.py) checked this case and mixed
prefill/decode routing. They compared logits and committed K/V within tolerance,
not bit for bit. The Colab suite passed all 106 tests with no skips.

[E2f](../../results/E2f_prefill_backend.json) timed one 512-token FP16 prompt with
four greedy outputs. Both modes kept validation hoisting and Triton decode enabled.
Each row budget had six alternating trial pairs.

| Row budget | Prompt forwards | Reference TTFT | SDPA TTFT | Median paired reduction |
|---:|---:|---:|---:|---:|
| 512 | 1 | 97.07 ms | 58.53 ms | 39.4% |
| 128 | 4 | 171.83 ms | 148.52 ms | 13.8% |

TTFT columns are medians. The last column is the median of the percentage
reductions within each pair. Both predictions held: the full-prefill gain exceeded
25%, and the chunked gain was smaller. SDPA won all 12 pairs and matched all four
greedy token IDs in every run. A separate trace recorded the efficient backend
for all 22 calls at budget 512 and all 88 at budget 128: one call per layer per chunk.

SDPA made the attention work cheaper, but it did not reduce the number of forwards.
The benchmark did not time the overhead of each forward separately. Mixed batches
were tested for correctness, not speed. E2f did not rerun HF, and the result does
not establish which kernel PyTorch selects on other shapes or GPUs.

## Explain it back

1. Why did we time the forward separately from tracing its operators?
2. What did E2e keep fixed, and why is that stronger evidence than the E2d trace?
3. Why does a later chunk need a mask based on absolute positions?
4. Why did we record the actual SDPA operator after enabling the integrated option?
