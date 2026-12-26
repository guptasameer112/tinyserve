"""E2d: separate first-token wall time from the synchronized model forward."""
import time
from contextlib import ExitStack, contextmanager

import torch

from bench.engine_vs_hf import _measure_hf, _measure_tinyserve, _sync, run_case
from bench.step_profile import events_from_profiler
from tinyserve.roofline import summarize


@contextmanager
def observe_forward(model, device):
    """Record completed forwards and the vocabulary projection inside each one."""
    samples = []
    start = head_rows = head_start = head_end = None

    def before_forward(module, args):
        nonlocal start, head_rows, head_start, head_end
        head_rows = None
        if device.type == "cuda":
            head_start = torch.cuda.Event(enable_timing=True)
            head_end = torch.cuda.Event(enable_timing=True)
        _sync(device)
        start = time.perf_counter()

    def before_head(module, args):
        nonlocal head_rows
        if head_rows is not None:
            raise RuntimeError("expected one vocabulary projection per forward")
        hidden = args[0]
        head_rows = hidden.numel() // hidden.shape[-1]
        if head_start is not None:
            head_start.record(torch.cuda.current_stream(device))

    def after_head(module, args, output):
        if head_end is not None:
            head_end.record(torch.cuda.current_stream(device))

    def after_forward(module, args, output):
        _sync(device)
        wall_ms = (time.perf_counter() - start) * 1e3
        if head_rows is None:
            raise RuntimeError("forward did not call the vocabulary projection")
        samples.append({
            "forward_wall_ms": wall_ms,
            "lm_head_rows": head_rows,
            "lm_head_stream_ms": head_start.elapsed_time(head_end) if head_start is not None else None,
        })

    head = model.get_output_embeddings()
    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(before_forward).remove)
        stack.callback(model.register_forward_hook(after_forward).remove)
        stack.callback(head.register_forward_pre_hook(before_head).remove)
        stack.callback(head.register_forward_hook(after_head).remove)
        yield samples


def _pair_observations(trials, samples):
    if len(samples) != len(trials) + 1:
        raise RuntimeError("expected one forward per trial and one warmup")
    paired = []
    for trial, sample in zip(trials, samples[1:]):
        ttft = trial["requests"][0]["ttft_ms"]
        forward_ms = sample["forward_wall_ms"]
        if not 0 <= forward_ms <= ttft:
            raise RuntimeError("the synchronized forward must fit inside the instrumented TTFT")
        paired.append(dict(sample, ttft_ms=ttft, outside_forward_ms=ttft - forward_ms))
    return paired


def _prompt_rows(input_ids):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 2:
        raise ValueError("expected one prompt with at least two tokens")
    return input_ids.shape[1]


def run_first_token_probe(model, reference, input_ids, trials=5, block_size=16, engine_options=None):
    """Reuse E2's boundaries. Exactly one request, one prompt forward, one output token."""
    prompt_rows = _prompt_rows(input_ids)
    with observe_forward(model, input_ids.device) as ours, observe_forward(reference, input_ids.device) as theirs:
        result = run_case(model, reference, input_ids, new_tokens=1, trials=trials, block_size=block_size,
                          max_batch_tokens=prompt_rows, engine_options=engine_options)
    result["forward_probe"] = {}
    for mode, samples in (("tinyserve", ours), ("hf", theirs)):
        rows = _pair_observations([pair[mode] for pair in result["trial_records"]], samples)
        result["forward_probe"][mode] = {
            "trials": rows,
            "summaries": {key: summarize([row[key] for row in rows])
                          for key in ("forward_wall_ms", "outside_forward_ms")},
        }
    return result


@torch.no_grad()
def profile_first_token_ops(model, reference, input_ids, block_size=16, engine_options=None):
    """One separate trace per backend; inventory and ranking, never time attribution."""
    prompt_rows = _prompt_rows(input_ids)
    if input_ids.device.type != "cuda":
        raise ValueError("first-token GPU profiling requires CUDA input")
    runs = {
        "tinyserve": lambda: _measure_tinyserve(model, input_ids, 1, block_size, prompt_rows, engine_options),
        "hf": lambda: _measure_hf(reference, input_ids, 1),
    }
    result = {}
    for mode, run in runs.items():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            row = run()
        events = events_from_profiler(prof)
        result[mode] = {
            "first_token_id": row["generated_token_ids"][0][0],
            "calls": {event["name"]: event["count"] for event in events if not event["device"]},
            "aten_ops_ranked_by_profiled_self_device_time": [
                event["name"] for event in sorted(events, key=lambda e: e["self_device_us"], reverse=True)
                if not event["device"] and event["name"].startswith("aten::") and event["self_device_us"] > 0
            ][:10],
        }
    return result
