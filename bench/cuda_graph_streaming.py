"""Time sequential requests over the real loopback SSE endpoint."""
import json
import time
from statistics import median

import httpx

from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.server.app import create_app
from tinyserve.server.local import serve_local

PAIRS = 8
MAX_TOKENS = 32


async def _request(client, url, payload, engine, owner):
    graph = engine._graph_decode
    before = graph.replays if graph is not None else 0
    chunks, chunk_times_ms = [], []
    reason, done_ms = None, None
    begin = time.perf_counter()
    async with client.stream("POST", url + "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            raise RuntimeError("expected an SSE response")
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            now_ms = (time.perf_counter() - begin) * 1e3
            if line == "data: [DONE]":
                done_ms = now_ms
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            choice = event["choices"][0]
            text = choice["delta"].get("content")
            if text:
                chunks.append(text)
                chunk_times_ms.append(now_ms)
            reason = choice["finish_reason"] or reason

    output = engine.get_output(owner)
    replays = graph.replays - before if graph is not None else 0
    if (done_ms is None or reason != "length" or output.finish_reason != reason
            or len(chunks) < 2 or len(output.generated_tokens) != MAX_TOKENS
            or replays != (MAX_TOKENS - 1 if graph is not None else 0)
            or engine.cache.num_free_blocks != engine.cache.num_blocks):
        raise RuntimeError("stream did not complete the fixed workload with the expected decode path")
    return {
        "completion_ms": done_ms,
        "first_text_ms": chunk_times_ms[0],
        "median_text_gap_ms": median(b - a for a, b in zip(chunk_times_ms, chunk_times_ms[1:])),
        "chunk_times_ms": chunk_times_ms,
        "graph_replays": replays,
    }, (output.generated_tokens, "".join(chunks))


async def measure_streaming(model, tokenizer, model_id, messages):
    """One HTTP request at a time; one warmup per mode, then alternating pairs."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=False)[0]
    block_size = 16
    blocks = (prompt.numel() + MAX_TOKENS - 1 + block_size - 1) // block_size
    block_bytes = plan_kv_memory(model, 10**9, block_size).bytes_per_block
    engines = {
        mode: InferenceEngine(model, blocks * block_bytes, hoist_validation=True, attention_backend="triton",
                              cuda_graph_decode=(mode == "graph"))
        for mode in ("eager", "graph")
    }
    apps = {mode: create_app(engine, tokenizer, model_id) for mode, engine in engines.items()}
    payload = {"model": model_id, "messages": messages, "max_tokens": MAX_TOKENS,
               "temperature": 0.0, "stream": True}
    decode_graph = engines["graph"]._graph_decode
    runs, warmup = [], {}
    expected = None
    eos = model.config.eos_token_id
    model.config.eos_token_id = None  # Both modes do the same number of decode steps.
    try:
        async with serve_local(apps["eager"]) as eager_url, serve_local(apps["graph"]) as graph_url:
            urls = {"eager": eager_url, "graph": graph_url}
            async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
                for owner in range(PAIRS + 1):
                    order = ("eager", "graph") if owner % 2 == 0 else ("graph", "eager")
                    pair = {"first": order[0]}
                    for mode in order:
                        sample, result = await _request(client, urls[mode], payload, engines[mode], owner)
                        if expected is None:
                            expected = result
                        elif result != expected:
                            raise RuntimeError("greedy IDs or streamed text differed across runs")
                        pair[mode] = sample
                    if owner == 0:
                        warmup = pair
                    else:
                        runs.append(pair)
    finally:
        model.config.eos_token_id = eos

    metrics = ("completion_ms", "first_text_ms", "median_text_gap_ms")
    summary = {}
    for metric in metrics:
        summary[metric] = {}
        for mode in ("eager", "graph"):
            samples = [pair[mode][metric] for pair in runs]
            summary[metric][mode] = {"min": min(samples), "median": median(samples), "max": max(samples)}
        summary[metric]["median_paired_reduction_fraction"] = median(
            1 - pair["graph"][metric] / pair["eager"][metric] for pair in runs
        )
        summary[metric]["graph_faster_pairs"] = sum(pair["graph"][metric] < pair["eager"][metric] for pair in runs)
    return {
        "prompt_token_ids": prompt.tolist(), "max_tokens": MAX_TOKENS, "eos_stopping_enabled": False,
        "generated_token_ids": list(expected[0]), "streamed_text": expected[1],
        "setup_ms": decode_graph.setup_ms, "setup_allocated_delta_bytes": decode_graph.setup_allocated_delta_bytes,
        "warmup": warmup, "summary": summary, "pairs": runs,
    }
