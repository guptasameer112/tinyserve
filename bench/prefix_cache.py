"""F1d: fixed-work timing of sequential shared-prefix requests, prefix cache off versus on."""
import time

import torch

from bench.engine_vs_hf import _finish, _start, _sync
from tinyserve.engine.block_manager import _positive_integer
from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.generation import _validate_generation_request
from tinyserve.roofline import summarize


def common_prefix_length(prompts):
    """Length of the longest token prefix shared by every prompt."""
    first = prompts[0].tolist()
    length = len(first)
    for prompt in prompts[1:]:
        other = prompt.tolist()
        length = min(length, len(other))
        for index in range(length):
            if first[index] != other[index]:
                length = index
                break
    return length


def expected_reused_tokens(shared_tokens, prompt_tokens, block_size):
    """Tokens a warm request can reuse: whole shared blocks, never the final prompt token."""
    return min(shared_tokens, prompt_tokens - 1) // block_size * block_size


def _measure_sequence(model, prompts, new_tokens, block_size, max_batch_tokens, prefix_caching):
    device = prompts[0].device
    blocks = len(prompts) * max(
        -(-(prompt.numel() + new_tokens - 1) // block_size) for prompt in prompts
    )
    unit = plan_kv_memory(model, 10**9, block_size).bytes_per_block
    engine = InferenceEngine(model, blocks * unit, block_size, max_batch_tokens,
                             prefix_caching=prefix_caching)
    requests, reused_by_request, rows_by_request = [], [], []
    try:
        for owner, prompt in enumerate(prompts):
            reused_before = engine.prefix_reused_tokens
            start, baseline = _start(device)
            engine.add_request(owner, prompt, max_new_tokens=new_tokens)
            times, tokens = [], []
            while engine.has_pending_requests:
                updates = engine.step()
                _sync(device)
                ready = time.perf_counter() - start
                for output in updates:
                    if output.request_id != owner or len(output.generated_tokens) != len(tokens) + 1:
                        raise RuntimeError("engine must publish exactly one new token for the active request")
                    times.append(ready)
                    tokens = list(output.generated_tokens)
            record = _finish(device, start, baseline, [times], [tokens])
            if len(tokens) != new_tokens:
                raise RuntimeError("engine did not produce the fixed output budget")
            request = record["requests"][0]
            requests.append({"ttft_ms": request["ttft_ms"], "latency_ms": request["latency_ms"],
                             "total_ms": record["total_ms"], "generated_token_ids": tokens})
            reused = engine.prefix_reused_tokens - reused_before
            reused_by_request.append(reused)
            rows_by_request.append(prompt.numel() + new_tokens - 1 - reused)
        if (engine.cache.num_free_blocks != blocks or engine.cache.block_tables
                or engine.cache.lengths):
            raise RuntimeError("prefix benchmark leaked KV blocks")
        if sum(state.preemptions for state in engine.scheduler.requests.values()):
            raise RuntimeError("no-pressure benchmark unexpectedly preempted a request")
        return {"requests": requests, "reused_tokens_by_request": reused_by_request,
                "forward_rows_by_request": rows_by_request, "num_blocks": blocks,
                "kv_pool_bytes": engine.cache.allocated_bytes}
    finally:
        engine.close()


def _summaries(records):
    result = {}
    for mode in ("off", "on"):
        rows = [pair[mode] for pair in records]
        first = [row["requests"][0] for row in rows]
        later = [request for row in rows for request in row["requests"][1:]]
        result[mode] = {
            "first_request_ttft_ms": summarize([request["ttft_ms"] for request in first]),
            "first_request_total_ms": summarize([request["total_ms"] for request in first]),
            "later_request_ttft_ms": summarize([request["ttft_ms"] for request in later]),
            "later_request_total_ms": summarize([request["total_ms"] for request in later]),
            "sequence_total_ms": summarize([
                sum(request["total_ms"] for request in row["requests"]) for row in rows
            ]),
        }
    return result


@torch.no_grad()
def run_case(model, prompts, new_tokens, trials=3, block_size=16, max_batch_tokens=128):
    """Sequential requests through one engine per mode: the first fills the cache, later ones may hit.

    The pool is sized so every request fits at once: no pressure, no preemption, no eviction.
    Engine and pool setup are outside the timers; no HTTP, text decoding or EOS stopping.
    """
    new_tokens = _positive_integer("new_tokens", new_tokens)
    trials = _positive_integer("trials", trials)
    block_size = _positive_integer("block_size", block_size)
    max_batch_tokens = _positive_integer("max_batch_tokens", max_batch_tokens)
    if (not isinstance(prompts, (list, tuple)) or len(prompts) < 2
            or any(not isinstance(p, torch.Tensor) or p.ndim != 1 or p.numel() == 0
                   or p.dtype != torch.int64 or p.device != prompts[0].device for p in prompts)):
        raise ValueError("prompts must be at least two nonempty int64 (tokens,) tensors on one device")
    for prompt in prompts:
        _validate_generation_request(model, prompt, new_tokens, 0.0, 0, 1.0, None)
    shared = common_prefix_length(prompts)
    eos = model.config.eos_token_id
    records = []
    try:
        model.config.eos_token_id = None
        for trial in range(-1, trials):
            order = ("off", "on") if trial % 2 == 0 or trial == -1 else ("on", "off")
            pair = {"trial": trial, "order": list(order)}
            for mode in order:
                pair[mode] = _measure_sequence(model, prompts, new_tokens, block_size,
                                               max_batch_tokens, mode == "on")
            if trial >= 0:
                pair["token_ids_equal_by_request"] = [
                    off["generated_token_ids"] == on["generated_token_ids"]
                    for off, on in zip(pair["off"]["requests"], pair["on"]["requests"])
                ]
                off_later = sum(r["total_ms"] for r in pair["off"]["requests"][1:])
                on_later = sum(r["total_ms"] for r in pair["on"]["requests"][1:])
                pair["off_over_on_later_total_time"] = off_later / on_later
                records.append(pair)
    finally:
        model.config.eos_token_id = eos
    weight = model.get_input_embeddings().weight
    return {
        "num_requests": len(prompts), "prompt_tokens": [p.numel() for p in prompts],
        "common_prefix_tokens": shared, "new_tokens": new_tokens, "trials": trials,
        "dtype": str(weight.dtype), "device": str(weight.device),
        "block_size": block_size, "max_batch_tokens": max_batch_tokens,
        "eos_disabled_for_benchmark": True, "original_eos_token_id": eos,
        "warmup_runs_per_mode": 1, "pool_setup_excluded": True,
        "timing": "synchronized perf_counter per request, from admission until its last token ID is ready; no HTTP or text decoding",
        "expected_reused_tokens_by_request": [0] + [
            expected_reused_tokens(shared, p.numel(), block_size) for p in prompts[1:]
        ],
        "reused_tokens_by_request": records[0]["on"]["reused_tokens_by_request"],
        "forward_rows_by_request_off": records[0]["off"]["forward_rows_by_request"],
        "forward_rows_by_request_on": records[0]["on"]["forward_rows_by_request"],
        "summaries": _summaries(records),
        "off_over_on_later_total_time": summarize([p["off_over_on_later_total_time"] for p in records]),
        "token_ids_equal_in_all_trials": all(all(p["token_ids_equal_by_request"]) for p in records),
        "trial_records": records,
    }
