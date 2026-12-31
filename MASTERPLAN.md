# tinyserve masterplan (restart, from zero)

Goal: build a small vLLM-style inference engine from scratch, understand every line, and be able to defend it in an interview.
Model: TinyLlama-1.1B-Chat (22 layers, hidden 2048, 32 query heads, 4 KV heads, head_dim 64). Hardware: Colab T4 (FP16).

## Deliverables
1. **Repo** (GitHub): tested package `tinyserve/`, `tests/`, `notebooks/`, `results/`, README.
2. **Colab notebooks**: one per part, each runnable top to bottom, with markdown cells that explain the code.
3. **Study guide PDF**: one short chapter per lesson (`docs/guide/NN-name.md`), compiled to PDF at the end. Diagrams are code (matplotlib or Mermaid) and live in the repo.
4. **README and a short blog post.**

## How every lesson works
concept (real numbers and shapes) -> spec -> you write the code -> test against a reference -> 3 interview questions -> guide chapter -> git commit.

## Process rules (lessons learned from the first attempt)
### Execution environment: Colab only (all agents)
- Write package code, tests, lesson notebooks and guide chapters locally. **Do not set up a local testing environment.**
- **Do not install dependencies, create virtual environments, download model weights, run pytest, or execute notebook/model code locally.** Dependency installation belongs in the Colab setup cell.
- Local validation is limited to static analysis: Python syntax, notebook JSON/code-cell syntax and Git whitespace checks. Missing local PyTorch or CUDA is expected, not a problem to fix.
- H exception approved on 2026-11-11: documentation-only local PDF builds and inspection are allowed. CI and wheel/source-distribution builds are out of scope. This does not authorize local pytest, notebook/model execution or a local model environment.
- The user runs tests and demos on a **fresh Colab T4** and shares outputs. Report runtime validation as pending until those results are available; static checks do not count as passing runtime tests.
- Preserve saved notebook outputs and unrelated work. Commit and push completed lesson files so the user can open them in Colab; do not include unrelated changes without approval.

### Lesson implementation
- Code lives in repo files and is written **once**. Never a second `%%writefile` for the same file. Fix by editing that file.
- Every notebook starts with one setup cell: clone or pull the repo, `%cd`, `sys.path`, install pytest.
- Tests are files in `tests/`. Notebooks import and run them, then show a demo.
- No short global names (`h`, `k`, `v`) in notebook cells. Put logic in functions.
- Every tensor created inside a function takes its device and dtype from an input.
- Tolerances are justified: FP32 reference tests are tight (about 1e-5 or exact), FP16 is compared against FP32, not demanded bit-equal.
- Every result is saved as JSON with environment info (GPU, library versions, git SHA). Report ranges, not single numbers.
- Commit after every lesson. Push to GitHub.

## Hardware: only what matters
Three ideas, no deeper:
1. Decode is limited by memory bandwidth (every token reads all the weights). We measure bandwidth once.
2. Prefill is limited by compute. We measure matmul throughput once.
3. Roofline: memory-bound vs compute-bound, and why batching helps.
Clock, power and temperature details are a footnote ("the T4 varies run to run, so we report ranges").

## New design choices (vs. the first attempt)
- **Flattened-token model from day one.** The model takes `input_ids (N,)`, `positions (N,)` and an `AttentionMetadata` object. The same model code then serves no-cache, contiguous-cache and paged runs, with no rewrite in Part D.
- **Pluggable attention backend:** `reference` (PyTorch, slow, obviously correct), `paged` (PyTorch gather), `triton` (fast). Every fast backend is tested against `reference`.
- **Test-first:** each lesson starts with the test the code has to pass.
- **FP32 for parity, FP16 for speed.** One `dtype` switch.
- **Small readable modules**, no framework magic.

## Roadmap

| Part | Lessons | You build | Tier |
|---|---|---|---|
| **A. Foundations** | A1 Tokens, tensors, shapes, logits. A2 GPU basics: bandwidth and matmul measurement, roofline. A3 HF `generate` baseline | repo skeleton, `bench/`, baseline JSON | Core |
| **B. The model** | B1 Weight tour. B2 RMSNorm. B3 RoPE. B4 Attention scores, mask, softmax. B5 GQA. B6 MLP. B7 Decoder layer and residuals. B8 Full model, weight loading, logits and token-exact parity (FP32) | `tinyserve/models/llama.py` | Core |
| **C. Generation** | C1 Sampling (greedy, temperature, top-k, top-p). C2 Generate loop. C3 Contiguous KV cache. C4 No-cache vs cached speed curve | `generate()`, `KVCache` | Core |
| **D. Batching and paging** | D1 Flattened batching and attention metadata. D2 Block table and slot mapping, paged cache, scrambled-block test. D3 Block manager (free list, ref counts) with property tests. D4 Scheduler (continuous batching, preemption). D5 Engine loop and memory budgeting | `engine/` | Core |
| **E. Serving** | E1 Streaming OpenAI-compatible server (driven from the notebook). E2 Benchmark vs HF (throughput, TTFT, latency) | `server/`, `bench/` | Core |
| **F. Performance** | F1 Hash-chained prefix cache. F2 Triton paged-attention decode kernel plus fuzz tests. F3 CUDA graphs. F4 Ablation table and MBU analysis | `kernels/`, `engine/` | Stretch |
| **G. Extras** | G1 Qwen2.5-0.5B support. G2 Prompt-lookup speculative decoding. G3 KV visualizer. G4 INT8 KV cache | | Planned |
| **H. Packaging** | README, blog post, locally built and checked PDF (no CI or distribution builds) | | Core |

Parts A to E and H make a project that can be explained end to end. Part F is what makes it stand out for inference roles.

## Interview map (what each part lets you answer)
- A: why is decode memory-bound, what does batching change.
- B: how RoPE, GQA, RMSNorm and SwiGLU work, and how you verified them.
- C: what is a KV cache, why is it valid (causality), what does it cost per token (22 KiB for TinyLlama).
- D: what paged attention solves, what a block table is, how continuous batching differs from static batching, what happens on preemption.
- E: where TTFT and inter-token latency come from, how streaming works.
- F: how prefix caching hashes blocks, how a decode kernel is structured, what CUDA graphs remove.

## Progress tracker
- [x] Repo created on GitHub
- [x] A1 A2 A3
- [x] B1 B2 B3 B4 B5 B6 B7 B8 (B3: 16 tests and six exact HF RoPE comparisons; B8: 143 tests and 36 greedy parity steps passed in Colab)
- [x] C1 (42 tests passed in Colab)
- [x] C2 (96 tests passed, 1 two-GPU test skipped; greedy HF parity and seeded replay passed in Colab)
- [x] C3 (139 B8/C1/C2/C3 tests passed, 1 two-GPU test skipped; 20 greedy parity steps, reset, seeded replay and boundary checks passed in Colab on 2026-11-01)
- [x] C4 (101 C2/C3/C4 tests passed, 1 two-GPU test skipped; eight unique FP16 cases completed on 2026-11-01; median paired speedup 1.50x at P=256/N=32 and 2.95x at P=512/N=32)
- [x] D1 (140 B4/B8/C3/D1 tests passed, no skips; packed/HF argmax parity, routing, isolation and reordering checks passed in Colab on 2026-11-01)
- [x] D2 (197 B8/C2/C3/D1/D2 tests passed, 1 two-GPU test skipped; ordered/scrambled parity, mixed prefill/decode, pause/resume and reset passed in Colab on 2026-11-03)
- [x] D3 (253 B8/C2/C3/D1/D2/D3 tests passed, 1 two-GPU test skipped; atomic exhaustion, real-model failure/retry, growth, reuse and reset passed in Colab on 2026-11-04)
- [x] D4 (304 B8/C2/C3/D1/D2/D3/D4 tests passed, 1 two-GPU test skipped; continuous arrivals, chunked mixed batches, preemption/recomputation and final release passed in Colab on 2026-11-04)
- [x] D5 (422 B8/C1/C2/C3/D1/D2/D3/D4/D5 tests passed, 1 two-GPU test skipped; continuous generation, preemption/replay, failure/retry, seeded sampling, lifecycle and KV memory checks passed in Colab on 2026-11-10; FP16 paging and sampled FP32 greedy parity passed under the corrected precision contract)
- [x] E1 (114 D5/E1 tests passed in Colab on 2026-11-11 at source cee6f49; live FP32 JSON/SSE parity, shared forwards, disconnect cancellation, full block release and shutdown validated)
- [x] E2 (119 D5/E2 tests passed in Colab on 2026-11-11 at source 92de867; FP32 gate and all four FP16 workloads matched tokens, raw timing summaries verified, no preemption and full release; HF faster in all cases)
- [x] E2b (154 tests passed, no skips, in Colab on 2026-12-26 at source 3133157; E2's comparison rerun with TinyServe default, hoisted and Triton-kernel configurations; exact FP32 parity with HF for all three and FP16 tokens equal to HF in every case; TinyServe throughput rose 2.1 to 4.4 times and its gap to HF narrowed from roughly 2 to 9 times to roughly 1.2 to 2.6 times, HF still faster in every case and time to first token still 1.5 to 3.5 times slower)
- [x] E2c (186 tests passed, no skips, in Colab on 2026-12-26 at source f44597f; row-budget sweep 128/512/1024 with the kernel configuration against HF; exact FP32 parity at two budgets and FP16 tokens equal to HF; larger budgets cut time to first token by up to 2.4 times and raised throughput by 1.1 to 1.8 times, with step cost about 30 ms plus 0.1 ms per row and a head-of-line cost in inter-token gaps for long prompts; the remaining gap to HF is roughly 1.25 to 1.65 times in throughput at budgets 512 and above)
- [x] E2d (59 tests passed, no skips, on a Colab T4 on 2026-12-26 at source e2702a8; FP32 first-token parity and FP16 token agreement in all recorded trials; one 512-token prompt reproduced the unprofiled TTFT gap at 98.24 vs. 49.19 ms; the one-token probe located the gap inside the model forward at 102.84 vs. 58.16 ms, but did not identify its cause; no engine changes)
- [x] E2e (Colab T4 run on 2026-12-26 at source 83e3287; replacing only the multi-token attention implementation with efficient CUDA SDPA cut median paired TTFT by about 33% for one 512-token FP16 prompt; all 12 plain pairs improved, the first token matched, and all 22 efficient attention calls were confirmed; notebook-only experiment, no engine changes)
- [x] E2f (106 tests passed, no skips, on a Colab T4 on 2026-12-26 at source 6bd9c2a; opt-in `prefill_backend="sdpa"` passed chunked and mixed prefill/decode checks; for one 512-token FP16 prompt, all 12 paired trials improved and all four greedy token IDs matched. Median paired TTFT fell 39.4% at a 512-row budget and 13.8% at 128; PyTorch selected efficient CUDA SDPA for all 22 and 88 traced calls, respectively. No mixed-batch timing or new HF comparison. [Run details](results/README.md#e2f-status))
- [x] F1 (F1a done: 30 prefix-index tests passed in Colab on 2026-12-21 at source ddd26e9, pure Python; F1b done: 289 F1a/F1b/D2-D5 tests passed, no skips, in Colab on 2026-12-21 at source 9a32e6e, cached-block allocator and opt-in cache API with stub-model lifecycle; F1c done: 298 F1a/F1b/F1c/D2-D5 tests passed, no skips, in Colab on 2026-12-24 at source ad9b90b; prefix match at first scheduling, claim-aware capacity, shared-block preemption credit and post-commit registration, with scripted-model row counts (21 off vs 9 on) and no speed claim; F1d done: 319 tests passed, no skips, in Colab on 2026-12-24 at source 2a8689b; exact FP32 tokens, FP16 tokens equal in all trials, reused tokens match the whole-block formula; real-TinyLlama later-request forward rows fell 39 to 23, 151 to 23 and 535 to 23 for 16/128/512-token shared prefixes, with later-request TTFT medians 68.7 to 84.5 ms, 146.4 to 69.3 ms and 340.8 to 69.0 ms and no benefit at 16 tokens, on noisy T4 timings; no general speed claim)
- [x] F2 (F2a done: 113 kernel tests passed, no skips, in Colab on 2026-12-24 at source 6d7ea80 on Triton 3.8.0 and a T4; standalone decode kernel matches a float64 oracle on random scrambled paged layouts, FP32 and FP16, with NaN-poisoned unused slots; no engine integration or speed claim; F2b done as a diagnosis: 93 tests passed in Colab on 2026-12-25 at source 224dbbb; inconclusive on GPU busy time (profiler-inflated, above plain wall time) and validation cost (labeled CPU time includes GPU waiting), but a single-request step issues about 2,400 kernel launches, 330 syncs and 490 host copies, and step time scales with request count; F2c done: 334 tests passed in Colab on 2026-12-25 at source 225e950; opt-in hoist_validation gave identical tokens in every trial and 1.6 to 1.8 times faster decode steps for one request and 1.9 to 2.6 times for four on a T4, with stream syncs per step falling from 892 to 64 and kernel launches from 5,503 to 2,611 at four requests; F2d done: 455 tests passed, no skips, in Colab on 2026-12-25 at source 528d9bf; opt-in attention_backend="triton" sends one-token requests to the F2a kernel with exact FP32 tokens and FP16 tokens equal in every trial, giving a further 1.25 to 1.32 times for one request, 2.2 to 2.4 times for four and 3.3 times for eight on top of hoisting, and 4.4 to 4.6 times for four and 7.7 times for eight against the baseline, with kernel launches per step falling from 5,503 to 2,611 to 1,175 and step time nearly flat in request count; no prefill, serving or long-run claim; chapter 24 written)
- [x] F3 (53 tests passed without skips on a Colab T4 on 2026-12-31 at `42267a4`. For a fixed-slot FP16 TinyLlama decode, CUDA graph replay matched eager logits exactly for both input token IDs, passed per-layer K/V write checks, and was faster in all 12 pairs. Median paired latency fell 56.02%; capture took 51.64 ms after warmup. No scheduler integration or end-to-end timing. [Run details](results/README.md#f3-status))
- [x] F3b (50 tests passed without skips on a Colab T4 on 2026-12-31 at `982ef3c`. Opt-in single-row graph decode matched eager tokens and K/V across a block boundary. For one loopback streaming request at a time, median paired completion and text chunk gap fell 53.87% and 55.45%, respectively, with no clear first-text gain. No concurrent or remote serving benchmark. [Run details](results/README.md#f3b-status))
- [x] F4 (10 tests passed, no skips, on Colab CPU on 2026-12-26 at source a08065f; four ablation and cost tables built from A3, F2d, E2b, E2c and F1d archives, with no new GPU measurements; 9.13 ms weight-only reference and Triton decode MBU of 29%, 26% and 23% at one, four and eight requests with 128-token starting contexts; A3 HF comparison is cross-session; chapter 25 written)
- [x] G1 (177 tests passed without skips on a Colab T4 on 2026-12-31 at `c1f9d5e`. Native Qwen2.5-0.5B-Instruct matched Hugging Face FP32 top tokens at every tested position. FP16 paged gather and Triton matched all 20 contiguous-cache greedy tokens per request on two overlapping requests across a block boundary. TinyLlama stays the default. [Run details](results/README.md#g1-status))
- [x] G2 (57 tests passed, no skips, on a Colab T4 on 2026-12-27 at source f599c7e; standalone greedy prompt lookup with contiguous KV, no engine integration. All 32 generated tokens matched the cached greedy baseline on both prompts. The repeated prompt accepted 23 of 23 drafts, cut total forwards from 32 to 9 at the same 31 decode rows, and cut median paired completion time by 70.97%. The ordinary question accepted 0 of 6 drafts, saved no forwards, and showed no reliable speedup. [Run details](results/README.md#g2-status))
- [x] G3 (5 targeted Colab tests passed with no skips on 2026-12-31 at source c3fac9b; CPU metadata trace recorded 10 snapshots of growth, sharing, release and eviction without a model forward. [Run details](results/README.md#g3-status))
- [ ] G4 (G4a: 8 targeted Colab tests passed without skips on 2026-12-31 at `ab29cb6`. The CPU prototype cut stored tensor bytes by 46.875% for one synthetic block; injected outliers increased attention error in all three pairs. [G4a results](results/README.md#g4a-status). G4b: 11 targeted Colab T4 tests passed without skips on 2026-12-31 at `d41a6c2`. In isolated TinyLlama attention replays, K-only had higher output RMSE than V-only in 20 of 22 layers per prompt. [G4b results](results/README.md#g4b-status). G4c: 57 Colab T4 tests passed without skips on 2026-12-31 at `95e0660`. An experimental contiguous cache with FP16 keys and INT8 values matched all 32 greedy outputs on each of two TinyLlama prompts and cut allocated KV tensor storage by 23.4375%. [G4c results](results/README.md#g4c-status). G4d: 124 Colab T4 tests passed without skips on 2026-12-31 at `db79edd`. In standalone paged decode, INT8-V saved 23.4375% of allocated KV storage and raised median paired kernel latency by 1.25%-3.71% across nine workloads. [G4d results](results/README.md#g4d-status). Paged serving integration and end-to-end decode timing remain open.)
- [x] H (README, short blog and original 22-chapter/65-page PDF verified locally on 2026-11-11; refreshed through E2f on 2026-12-26 and with the G3 timeline on 2026-12-31 to 27 chapters/77 pages; bookmarks, links, hashes and new-page layout checked; CI and distribution builds excluded)

Recorded B3-C2 JSON results are archived in `results/` from the original
saved notebook outputs, with their original timestamps and environment metadata.
Guide chapters now cover every lesson A1-D4.
C3's user-provided Colab JSON is
archived in `results/C3_kv_cache.json` with its original timestamp and environment.
Local checks remain static only; they do not count as passing runtime tests.
C4 keeps equal fixed-length workloads by temporarily disabling EOS stopping
inside the benchmark and restoring it afterward. The user's complete measured
result is archived in `results/C4_cache_curve.json`; short prompts were near
break-even and longer prompts benefited in this run.
D1 establishes no-cache packed prefill ownership and output routing with
the existing model interface. Packed contiguous-cache generation remains
unsupported. D1's recorded result is archived in `results/D1_flattened_batching.json`.
D2's manual disjoint tables and PyTorch gather backend support independent
cached request lengths and mixed prefill/decode, without a model-interface
rewrite. The user's validated run is archived in `results/D2_paged_cache.json`.
D3 adds managed block allocation, and D4 adds continuous batching with
release-and-recompute preemption. D3's complete user-provided Colab run is
archived in `results/D3_block_manager.json`, including the failure snapshot and
successful boundary-crossing retry. D4's complete run is archived in
`results/D4_scheduler.json`: both worked timelines passed, including one
preemption and a two-token prefix replay. Next: E1, streaming chat serving.
D5's complete user-provided Colab run at source `d013743` is archived in
`results/D5_engine.json`, preserving its original timestamp and environment.
All 43 successful FP32 scheduled/replayed rows matched reference argmax.
Five FP16 rows passed paging checks and all four sampled choices matched FP32;
cross-precision score differences are recorded, not claimed numerically equivalent.
E1's complete user-provided Colab run at source `cee6f49` is archived in
`results/E1_streaming_server.json`: 114 tests passed, live JSON/SSE matched
direct generation, concurrent clients shared forwards, and disconnect cancelled
after three tokens. All 16 blocks were released and the server stopped.
E2's complete run at source `92de867` is archived in `results/E2_engine_vs_hf.json`.
All 119 tests passed. Four FP16 workloads retained all trials and matching
continuations; HF was faster under the documented direct timing boundaries.
H includes the blog, ordered guide and locally built PDF. Local PDF and static
checks passed on 2026-11-11; CI and distribution builds are excluded. Pause for the full
`docs/CORE_REVIEW.md` review before stretch work; the review itself is not complete.
Shared-prefix blocks and copy-on-write remain deferred.
