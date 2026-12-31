# tinyserve

A small vLLM-style inference engine built from scratch for TinyLlama-1.1B-Chat (FP16 on a Colab T4).
TinyLlama remains the default. Native Qwen2.5-0.5B-Instruct support is
[validated on a Colab T4](results/README.md#g1-status).

See [MASTERPLAN.md](MASTERPLAN.md) for the roadmap and process rules.

## Start here

The core A-E lessons are implemented and have recorded Colab evidence.
H adds documentation and the compiled study guide. CI and distribution builds
are out of scope.
This is a learning project: **HF was faster in every measured E2 workload**.
It is not a production server or a claim of vLLM feature/performance parity.

- [Read the short project story](docs/blog.md).
- [Read the 25-chapter guide in order](docs/guide/README.md).
- [Inspect complete runtime evidence](results/README.md), including exact source/environment.
- [Read the compiled 26-chapter PDF](docs/tinyserve-study-guide.pdf).
- [Inspect its build manifest](docs/tinyserve-study-guide.manifest.json).
- [Pause for the full core review](docs/CORE_REVIEW.md) before Parts F/G.

### Run a lesson

Open the relevant notebook in Colab, select a **fresh T4 runtime**, and run it
top to bottom. Start with [A1](https://colab.research.google.com/github/guptasameer112/tinyserve/blob/main/notebooks/A1_tokens_tensors_logits.ipynb)
or revisit [E2](https://colab.research.google.com/github/guptasameer112/tinyserve/blob/main/notebooks/E2_engine_vs_hf.ipynb).
Each notebook sets up the checkout and installs its required extras in Colab.
Save the complete JSON and notebook outputs. Pulling the repository does not
refresh already-open notebook cells.

Do not install model dependencies, download weights, run pytest or execute
notebooks/models locally. The approved H exception is documentation-only PDF
building and inspection. Local static checks cover syntax, notebook JSON,
local links and recorded result envelopes; they do not certify GPU behavior.

### Run from the repository

Use the Colab notebook setup cells to run `tinyserve` and the `bench` helpers
from the checkout. PyTorch and Transformers remain supplied by the Colab runtime;
this is not a self-contained inference environment. `dev` adds pytest, and
`server` adds FastAPI/Uvicorn/HTTPX. CI, wheel and source-distribution builds
are not Part H deliverables. There is no CLI, model weight bundle, PyPI
publication, public deployment or authentication/TLS setup.

The E1 app must stay on `127.0.0.1`. It implements a finite text-only Chat
Completions subset with a default 32-admission lifetime quota, not an unrestricted
OpenAI-compatible production API.

### Select a native checkpoint

In Colab, use the same generator or engine with either model:

```python
from tinyserve.models.loader import load_native_model

tokenizer, model = load_native_model()  # TinyLlama-1.1B-Chat
# To load Qwen instead:
# tokenizer, model = load_native_model("Qwen/Qwen2.5-0.5B-Instruct")
```

The loader selects a native decoder by `model_type` (`llama` or `qwen2`), not
by the checkpoint name. Transformers reads the weights and tokenizer; it does
not run inference. Unsupported architectures do not fall back to Hugging Face.
Qwen2 support is limited to full causal attention and default RoPE. The loader
uses the checkpoint stop IDs but keeps TinyServe's sampling defaults.
`tinyserve.basics.load_model` remains the Hugging Face reference loader.
See the [G1 notebook](notebooks/G1_native_qwen2.ipynb) to reproduce the
FP32 Hugging Face comparison and FP16 paged decode checks.

## Layout

- `tinyserve/`: the package (model, generation, engine, server, kernels)
- `tests/`: pytest tests; notebooks import and run them
- `notebooks/`: one Colab notebook per part
- `results/`: benchmark JSON with environment info
- `docs/guide/`: one short study-guide chapter per lesson

## Status

Foundations A1-A3 and model lessons B1-B8 are complete.
[B3: RoPE](notebooks/B3_rope.ipynb) records 16 passed tests and six exact
Hugging Face comparisons; its [guide chapter](docs/guide/06-rope.md) is included.
[B4: attention](notebooks/B4_attention.ipynb) passed all 30
tests in Colab and matched real HF attention (worst FP32 difference 4.47e-8).

The B4 notebook runs its tests, explains scores/masking/softmax with a hand
example, checks real TinyLlama attention in FP32, and saves
`results/B4_attention.json`.

[B5: GQA](notebooks/B5_gqa.ipynb) implements our own consecutive KV-head
expansion and uses it in the real-model probe. Its Colab run passed all 58
B4/B5 tests, with real HF differences at most 4.47e-8.

[B6: MLP / SwiGLU](notebooks/B6_mlp.ipynb) passed all 74 B4-B6 tests in Colab.
All 22 real TinyLlama MLPs matched HF exactly in FP32.

[B7: decoder layer and residuals](notebooks/B7_decoder_layer.ipynb) passed
all 94 B4-B7 tests in Colab. All 22 isolated layers matched HF within 9.54e-7.

[B8: full model](notebooks/B8_full_model.ipynb) passed 143 tests and all 36
greedy parity steps in Colab. Full-model logits differed from HF by at most
1.67e-5 across the tested prompts/steps.

[C1: sampling](notebooks/C1_sampling.ipynb) passed all 42 tests in Colab,
including HF probability-filter parity and seeded replay.

[C2: generation loop](notebooks/C2_generation.ipynb) passed 96 B8/C1/C2 tests
in Colab; one two-GPU test was skipped on the single T4. Raw and chat greedy
outputs matched HF token-for-token, seeded sampling replay matched, and
zero-budget and strict context checks passed. Results are saved in
`results/C2_generation.json`.
[C3: contiguous KV cache](notebooks/C3_kv_cache.ipynb) passed 139 B8/C1/C2/C3
tests in Colab on November 1, 2026; one two-GPU test was skipped.
All 20 demonstrated greedy steps matched HF. Cached/no-cache logits differed
by at most 2.10e-5; cached/HF logits differed by at most 3.80e-5.
Reset, seeded replay, zero budget and strict context checks passed.
`generate(..., use_cache=True)` enables it; the default remains no-cache.
The user-provided result is archived in [C3_kv_cache.json](results/C3_kv_cache.json).
Local checks are static only; tests and model demos run in Colab.
[C4: cache speed curve](notebooks/C4_cache_curve.ipynb) passed 101 C2/C3/C4
tests in Colab on November 1, 2026; one two-GPU test was skipped.
The eight unique FP16 cases completed, with three paired trials each.
For 32 new tokens, median paired cache speedup was near break-even for
16-128-token prompts, 1.50x at 256 tokens and 2.95x at 512 tokens.
All measured cached/no-cache token sequences matched in this run.
EOS stopping is disabled only inside the benchmark and restored afterward.
Results are archived in [C4_cache_curve.json](results/C4_cache_curve.json).
These are single-request reference-engine measurements, not serving throughput.
See the [C4 guide](docs/guide/15-cache-speed-curve.md) for timing boundaries
and why cache can lose for a single generated token.
[D1: flattened batching](notebooks/D1_flattened_batching.ipynb) passed all
140 B4/B8/C3/D1 tests in Colab on November 1, 2026, with no skips.
Three prompts of lengths 6, 6 and 9 packed into 21 real rows versus 27 padded
slots. Packed logits matched separate ours/HF within 2.70e-5, with equal
argmax choices on every row. Cross-request changes and request reordering
produced zero differences in the demonstrated isolation comparisons.
This is no-cache packed prefill, not cached batched generation or scheduling.
Results are archived in [D1_flattened_batching.json](results/D1_flattened_batching.json).
No batching speedup is claimed.
See the [D1 guide](docs/guide/16-flattened-batching.md).
[D2: paged KV cache](notebooks/D2_paged_cache.ipynb) passed 197 B8/C2/C3/D1/D2
tests in Colab on November 3, 2026; one two-GPU test was skipped.
Ordered and scrambled pools passed all-row FP32 argmax parity against
separate no-cache/HF references, with maximum logits difference 4.58e-5.
Mixed prefill/decode, pause/resume and reordered batches advanced independent
request lengths correctly. Reset reused storage with zero demonstrated difference.
Existing no-cache and contiguous-cache paths remain supported.
Results are archived in [D2_paged_cache.json](results/D2_paged_cache.json).
The D2 interface still uses manually assigned blocks. Sharing, scheduling and
performance kernels remain deferred.
See the [D2 guide](docs/guide/17-paged-kv-cache.md).

[D3: block manager](notebooks/D3_block_manager.ipynb) passed 253
B8/C2/C3/D1/D2/D3 tests in Colab on November 4, 2026; one two-GPU test
was skipped. The complete run includes atomic exhaustion, growth,
injected later-layer failure, successful retry, block reuse and reset.
The failed forward kept request 0 at length three; retry committed length five.
All fourteen tested logits rows matched no-cache/HF argmax choices, with
maximum HF difference 6.68e-6. All four blocks were free at the end.
Results are archived in [D3_block_manager.json](results/D3_block_manager.json).
See the [D3 guide](docs/guide/18-block-manager.md).

[D4: scheduler](notebooks/D4_scheduler.ipynb) passed 304
B8/C2/C3/D1/D2/D3/D4 tests in Colab on November 4, 2026; one two-GPU test
was skipped. The continuous-batching timeline admitted a new request before
an older one finished and completed in three steps. The small-pool timeline
completed in eight steps with one preemption and two replayed prefix tokens:
ten logical token positions required twelve model rows.
Across both scenarios, all 22 new/replayed logits rows matched no-cache/HF
argmax choices, with maximum difference 2.50e-5. All blocks were free at the end.
Results are archived in [D4_scheduler.json](results/D4_scheduler.json).
See the [D4 guide](docs/guide/19-continuous-batching.md).
These are correctness checks, not serving-throughput measurements.

[D5: engine loop and memory budgeting](notebooks/D5_engine.ipynb) passed
422 B8/C1/C2/C3/D1/D2/D3/D4/D5 tests in Colab on November 10, 2026;
one two-GPU test was skipped. Continuous arrivals, preemption/recomputation,
failure/retry, seeded replay, EOS/cancellation and KV memory checks passed.
All 43 successful FP32 scheduled/replayed rows matched no-cache/HF argmax,
with maximum HF logits difference 3.62e-5.
Five FP16 rows passed paged/no-cache FP16 checks; all four sampled greedy
choices matched the rounded-weight FP32 reference. Cross-precision score
differences reached 0.12117 and are recorded, not claimed numerically equivalent.
All demonstrated pools were fully released. Results are archived in
[D5_engine.json](results/D5_engine.json).
KV-only budgeting still requires separate workspace headroom and does not
guarantee OOM safety. The existing single-request `generate()` remains supported.
See the [D5 guide](docs/guide/20-engine-loop.md). E1 is validated below.

[E1: streaming server](notebooks/E1_streaming_server.ipynb) passed its separate
Colab T4 run on November 11, 2026 at source `cee6f49`: all 114 D5/E1 tests passed.
It serves a documented text-only Chat Completions subset over loopback HTTP,
with SSE, shared-engine scheduling, strict options, cancellation and explicit
failure handling. There is no public tunnel, authentication or deployment.
The finite lesson server accepts at most 32 requests per app lifetime by
default; it is not a production service or a full OpenAI API implementation.
The demo uses FP32 and a small explicit KV pool. D5's supplied run is
validated under its documented precision contract.
The [E1 result](results/E1_streaming_server.json) records JSON/SSE text and
token parity, shared concurrent forwards, cancellation after three tokens,
all 16 blocks released and server shutdown.
See the [E1 guide](docs/guide/21-streaming-server.md).
[E2: engine versus HF](notebooks/E2_engine_vs_hf.ipynb) passed its separate
Colab T4 run on November 11, 2026 at source `92de867`: all 119 D5/E2 tests passed.
It compares direct fixed-work
generation, with same-run token-ID TTFT, inter-token latency, request latency,
output throughput and repeated min/median/max ranges. A short FP32 parity gate
precedes FP16 timing. The comparison records backend/cache-lifecycle differences,
memory, exact token outputs and all trials; it does not claim HTTP latency or
require a speedup. The [complete result](results/E2_engine_vs_hf.json) records
matching FP32 and measured FP16 continuations, no preemption and full block release.
HF was faster in all four FP16 cases; TinyServe median output throughput was
14.36-24.68 tokens/s versus HF's 38.23-130.26 tokens/s across those cases.
See the [E2 guide](docs/guide/22-engine-vs-hf.md) for per-case ranges and limitations.

The experimental `prefill_backend="sdpa"` option on `InferenceEngine` uses PyTorch
scaled dot-product attention for gathered multi-token chunks. It requires
`hoist_validation=True` and a CUDA FP16 model. PyTorch selects the SDPA kernel;
this option does not force the efficient backend for every shape. Single-token
requests still follow `attention_backend`, and the default prefill path stays
unchanged. See the [E2e experiment](results/E2e_prefill_sdpa.json) for the
notebook-only ablation and [E2f](notebooks/E2f_prefill_backend.ipynb) for
the integration checks and benchmark.

[F3: CUDA graph decode](notebooks/F3_cuda_graph_decode.ipynb) compares
normal GPU launches with graph replay for one prepared FP16 TinyLlama decode
step. All 53 Colab T4 tests passed. Replay matched the eager logits exactly
for both tested input tokens and cut median paired latency by 56.02%.
See the [F3 results](results/README.md#f3-status). The benchmark does not
change the serving engine or advance the decode position.

[F3b: CUDA graph streaming](notebooks/F3b_cuda_graph_streaming.ipynb)
tests the opt-in `cuda_graph_decode=True` engine path through the streaming
HTTP API. It requires CUDA FP16 TinyServe Llama with
`hoist_validation=True` and `attention_backend="triton"`. Only
single-row decode steps use the graph; all other steps stay eager. All 50
Colab T4 tests passed. For one loopback streaming request at a time, the
median paired completion time fell 53.87% with identical greedy tokens and
streamed text. Time to first text showed no clear improvement. See the
[F3b results](results/README.md#f3b-status).

[G2: Prompt-lookup speculative decoding](notebooks/G2_prompt_lookup.ipynb)
is a standalone greedy experiment with the contiguous KV cache. It compares
one-token decode with prompt-sourced drafts on a repeated prompt and an
ordinary question. All 57 Colab T4 tests passed, and generated token IDs matched
the cached greedy baseline on both prompts. Lookup cut median paired completion
time by 70.97% on the repeated prompt but gave no reliable gain on the ordinary
question. It does not change the engine. See the [G2 results](results/README.md#g2-status).

[G3: KV cache visualizer](notebooks/G3_kv_visualizer.ipynb) shows request block
tables and physical block states over time. It uses the real scheduler and
allocator with scripted model work on CPU. All five targeted Colab tests passed.
See the [G3 results](results/README.md#g3-status) and the
[worked timeline](docs/guide/27-kv-cache-timeline.md).

[G4a: INT8 KV block prototype](notebooks/G4a_int8_kv_block.ipynb) compares
FP16 storage with INT8 codes and per-vector FP32 scales. All eight targeted
Colab tests passed. Stored tensor bytes fell 46.875%, but injected outliers
increased attention error in all three paired seeds. See the
[G4a results](results/README.md#g4a-status). The serving engine is unchanged.

[G4b: INT8 K versus V](notebooks/G4b_int8_kv_activations.ipynb) uses a real
TinyLlama decode step to compare quantizing K, V, or both in isolation.
All 11 targeted Colab tests passed. K-only caused more output error in 20 of
22 layers for each of two prompts; V-only left the attention weights unchanged.
See the [G4b results](results/README.md#g4b-status). The serving engine is unchanged.

[G4c: Greedy generation with INT8 values](notebooks/G4c_int8_value_generation.ipynb)
compares the normal FP16 cache with an experimental contiguous cache that
stores FP16 keys and INT8 values. All 57 Colab tests passed. Both prompts
matched all 32 greedy outputs with 23.4375% less allocated KV tensor storage.
See the [G4c results](results/README.md#g4c-status). The serving engine does
not enable this cache.

[G4d: INT8 values in paged decode](notebooks/G4d_int8_paged_decode.ipynb)
compares FP16 and INT8-V versions of the same Triton attention kernel on
synthetic TinyLlama-shaped inputs. All 124 Colab T4 tests passed. INT8-V
used 23.4375% less allocated KV storage, but median paired kernel latency
rose 1.25%-3.71% across nine workloads. See the
[G4d results](results/README.md#g4d-status). The serving cache is unchanged.

H includes the [blog](docs/blog.md), [compiled PDF](docs/tinyserve-study-guide.pdf)
and [local PDF build instructions](docs/guide/README.md). The December 26, 2026
refresh adds [prefill profiling and SDPA](docs/guide/26-prefill-sdpa.md) alongside
F1, F2 and F4. The PDF has 26 chapters and 76 pages. The build checks cover
document structure, source links, hashes and the layout of the new pages.
No runtime tests were run for the rebuild.
**Pause for the
[full core-project review](docs/CORE_REVIEW.md)** before stretch work.

Recorded B3-C2 JSON files are now in [results/](results/README.md), recovered
from the saved notebook outputs with their original environment metadata.
Existing notebook outputs are preserved.

Part G is included in the planned scope: Qwen2.5-0.5B, prompt-lookup
speculative decoding, a KV visualizer and INT8 KV cache.
