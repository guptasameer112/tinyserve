"""F2b: where does one decode step spend its time? GPU busy time against CPU and synchronizing calls."""
import contextlib
import functools
import time

import torch

from tinyserve.engine.block_manager import _positive_integer
from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.paged_cache import PagedKVCache
from tinyserve.roofline import summarize

LABELED_METHODS = ("validate_request", "slot_mapping", "attend")
# Calls that wait for the GPU, or copy a result back to the CPU, and so stall the Python thread.
SYNC_NAMES = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync", "cudaMemcpy",
              "aten::item", "aten::_local_scalar_dense", "aten::nonzero", "aten::unique",
              "aten::_unique2", "aten::equal")


def summarize_events(events, steps, top=12):
    """Reduce profiler rows to per-step numbers.

    events: dicts with name, count, device (True for rows that are GPU activity), cpu_total_us,
    self_cpu_us and self_device_us. Only GPU-activity rows count toward GPU busy time, because
    a CPU row's device time repeats the kernels it launched.
    """
    steps = _positive_integer("steps", steps)
    labels = {"tinyserve::" + name: name for name in LABELED_METHODS}
    gpu_us = sum(row["self_device_us"] for row in events if row["device"])
    result = {
        "gpu_busy_ms_per_step": gpu_us / 1e3 / steps if any(row["device"] for row in events) else None,
        "label_cpu_ms_per_step": {}, "label_calls_per_step": {},
        "sync_calls_per_step": {}, "device_to_host_copies_per_step": 0.0,
    }
    for key, name in labels.items():
        rows = [row for row in events if row["name"] == key and not row["device"]]
        result["label_cpu_ms_per_step"][name] = sum(r["cpu_total_us"] for r in rows) / 1e3 / steps
        result["label_calls_per_step"][name] = sum(r["count"] for r in rows) / steps
    for name in SYNC_NAMES:
        result["sync_calls_per_step"][name] = sum(r["count"] for r in events if r["name"] == name) / steps
    result["device_to_host_copies_per_step"] = sum(
        r["count"] for r in events if r["device"] and r["name"].startswith("Memcpy DtoH")) / steps
    result["kernel_launches_per_step"] = sum(
        r["count"] for r in events if r["name"] == "cudaLaunchKernel") / steps
    cpu_rows = [row for row in events if not row["device"] and row["name"] not in labels]
    cpu_rows.sort(key=lambda row: row["self_cpu_us"], reverse=True)
    result["top_cpu_ops"] = [
        {"name": row["name"], "calls_per_step": row["count"] / steps,
         "self_cpu_ms_per_step": row["self_cpu_us"] / 1e3 / steps} for row in cpu_rows[:top]
    ]
    return result


def events_from_profiler(prof):
    rows = []
    for event in prof.key_averages():
        device_us = 0.0
        for attribute in ("self_device_time_total", "self_cuda_time_total"):  # newer, then older spelling
            if hasattr(event, attribute):
                device_us = getattr(event, attribute)
                break
        # GPU rows carry a CUDA device type; if a torch version hides it, a row with device time but no CPU time is GPU work.
        is_gpu = "CUDA" in str(getattr(event, "device_type", "")) or (
            event.cpu_time_total == 0 and device_us > 0)
        rows.append({
            "name": event.key, "count": event.count, "device": is_gpu,
            "cpu_total_us": event.cpu_time_total, "self_cpu_us": event.self_cpu_time_total,
            "self_device_us": device_us,
        })
    return rows


@contextlib.contextmanager
def labeled_cache_methods():
    """Wrap three PagedKVCache methods in profiler ranges, then always restore them."""
    originals = {name: getattr(PagedKVCache, name) for name in LABELED_METHODS}

    def wrap(name, method):
        @functools.wraps(method)
        def inner(self, *args, **kwargs):
            with torch.profiler.record_function("tinyserve::" + name):
                return method(self, *args, **kwargs)
        return inner

    try:
        for name, method in originals.items():
            setattr(PagedKVCache, name, wrap(name, method))
        yield
    finally:
        for name, method in originals.items():
            setattr(PagedKVCache, name, method)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_run_settings(prompts, steps, warmup_steps, block_size, max_batch_tokens):
    steps = _positive_integer("steps", steps)
    warmup_steps = _positive_integer("warmup_steps", warmup_steps)
    block_size = _positive_integer("block_size", block_size)
    max_batch_tokens = _positive_integer("max_batch_tokens", max_batch_tokens)
    if (not isinstance(prompts, (list, tuple)) or not prompts
            or any(not isinstance(p, torch.Tensor) or p.ndim != 1 or p.numel() == 0
                   or p.dtype != torch.int64 or p.device != prompts[0].device for p in prompts)):
        raise ValueError("prompts must be nonempty int64 (tokens,) tensors on one device")
    if max_batch_tokens < len(prompts):
        raise ValueError("max_batch_tokens must allow one decode row per request")
    return steps, warmup_steps, block_size, max_batch_tokens


def _decode_ready_engine(model, prompts, measured_steps, warmup_steps, block_size, max_batch_tokens, options):
    """Engine whose requests have all finished prefill and warmup and are in pure decode.

    The caller disables EOS first and closes the engine. Budgets enough output tokens that no
    request can finish during the measured steps.
    """
    # Requests that start early keep decoding while later ones prefill, so budget for those steps too.
    prefill_steps = -(-sum(p.numel() for p in prompts) // max_batch_tokens) + len(prompts)
    new_tokens = prefill_steps + warmup_steps + measured_steps + 4
    blocks = sum(-(-(p.numel() + new_tokens - 1) // block_size) for p in prompts)
    unit = plan_kv_memory(model, 10**9, block_size).bytes_per_block
    engine = InferenceEngine(model, blocks * unit, block_size, max_batch_tokens, **options)
    try:
        for owner, prompt in enumerate(prompts):
            engine.add_request(owner, prompt, max_new_tokens=new_tokens)
        started = set()
        while len(started) < len(prompts):
            started.update(output.request_id for output in engine.step())
        for _ in range(warmup_steps):
            engine.step()
    except BaseException:
        engine.close()
        raise
    return engine


@torch.no_grad()
def profile_decode_steps(model, prompts, steps=8, warmup_steps=3, block_size=16, max_batch_tokens=128,
                         **engine_options):
    """Run every request into pure decode, then time `steps` steps twice: plain, then profiled.

    The profiler slows execution, so use its numbers as proportions. The plain run gives
    the real wall time. All requests stay active, so each step is one decode row per request.
    """
    steps, warmup_steps, block_size, max_batch_tokens = _check_run_settings(
        prompts, steps, warmup_steps, block_size, max_batch_tokens)
    device = prompts[0].device
    eos = model.config.eos_token_id
    engine = None
    try:
        model.config.eos_token_id = None
        engine = _decode_ready_engine(model, prompts, 2 * steps, warmup_steps, block_size,
                                      max_batch_tokens, engine_options)

        _sync(device)
        begin = time.perf_counter()
        for _ in range(steps):
            if len(engine.step()) != len(prompts):
                raise RuntimeError("every step must decode exactly one token per request")
        _sync(device)
        wall_ms = (time.perf_counter() - begin) * 1e3 / steps

        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with labeled_cache_methods(), torch.profiler.profile(activities=activities) as prof:
            begin = time.perf_counter()
            for _ in range(steps):
                if len(engine.step()) != len(prompts):
                    raise RuntimeError("every step must decode exactly one token per request")
            _sync(device)
            profiled_ms = (time.perf_counter() - begin) * 1e3 / steps
        if not engine.has_pending_requests:
            raise RuntimeError("requests finished before profiling ended; decode was not pure")
        summary = summarize_events(events_from_profiler(prof), steps)
        if summary["gpu_busy_ms_per_step"] is not None:
            summary["gpu_busy_fraction_of_profiled_step"] = summary["gpu_busy_ms_per_step"] / profiled_ms
        else:
            summary["gpu_busy_fraction_of_profiled_step"] = None
        return {
            "requests": len(prompts), "prompt_tokens": [p.numel() for p in prompts], "steps": steps,
            "warmup_steps": warmup_steps, "block_size": block_size, "max_batch_tokens": max_batch_tokens,
            "dtype": str(model.get_input_embeddings().weight.dtype), "device": str(device),
            "wall_ms_per_step_unprofiled": wall_ms, "wall_ms_per_step_profiled": profiled_ms,
            "engine_options": dict(engine_options), "profile": summary,
        }
    finally:
        model.config.eos_token_id = eos
        if engine is not None:
            engine.close()


@torch.no_grad()
def time_variants(model, prompts, variants, trials=3, steps=8, warmup_steps=3, block_size=16,
                  max_batch_tokens=128):
    """Plain wall time per decode step for engine variants, with rotating order and token checks.

    variants maps a name to InferenceEngine keyword options, e.g. {"baseline": {}, "hoisted":
    {"hoist_validation": True}}. Every step is timed on its own with the GPU synchronized before
    and after. One warmup trial per variant is discarded. Generated tokens must match the
    first variant's; a mismatch is recorded, never hidden.
    """
    trials = _positive_integer("trials", trials)
    steps, warmup_steps, block_size, max_batch_tokens = _check_run_settings(
        prompts, steps, warmup_steps, block_size, max_batch_tokens)
    if (not isinstance(variants, dict) or len(variants) < 2
            or any(not isinstance(name, str) or not isinstance(options, dict)
                   for name, options in variants.items())):
        raise ValueError("variants must map at least two names to option dictionaries")
    device = prompts[0].device
    names = list(variants)
    eos = model.config.eos_token_id
    records = []
    try:
        model.config.eos_token_id = None
        for trial in range(-1, trials):
            shift = (trial + 1) % len(names)
            order = names[shift:] + names[:shift]
            pair = {"trial": trial, "order": order}
            for name in order:
                engine = _decode_ready_engine(model, prompts, steps, warmup_steps, block_size,
                                              max_batch_tokens, variants[name])
                try:
                    step_ms = []
                    for _ in range(steps):
                        _sync(device)
                        begin = time.perf_counter()
                        updates = engine.step()
                        _sync(device)
                        step_ms.append((time.perf_counter() - begin) * 1e3)
                        if len(updates) != len(prompts):
                            raise RuntimeError("every step must decode exactly one token per request")
                    pair[name] = {
                        "step_ms": step_ms, "mean_step_ms": sum(step_ms) / steps,
                        "generated_token_ids": [list(engine.get_output(i).generated_tokens)
                                                for i in range(len(prompts))],
                    }
                finally:
                    engine.close()
            if trial >= 0:
                records.append(pair)
    finally:
        model.config.eos_token_id = eos
    base = names[0]
    return {
        "requests": len(prompts), "prompt_tokens": [p.numel() for p in prompts], "steps": steps,
        "trials": trials, "warmup_steps": warmup_steps, "block_size": block_size,
        "max_batch_tokens": max_batch_tokens, "dtype": str(model.get_input_embeddings().weight.dtype),
        "device": str(device), "variants": {name: dict(variants[name]) for name in names},
        "baseline": base, "warmup_trials_discarded": 1,
        "mean_step_ms": {name: summarize([pair[name]["mean_step_ms"] for pair in records]) for name in names},
        "pooled_step_ms": {name: summarize([ms for pair in records for ms in pair[name]["step_ms"]])
                           for name in names},
        "baseline_over_variant_step_time": {
            name: summarize([pair[base]["mean_step_ms"] / pair[name]["mean_step_ms"] for pair in records])
            for name in names[1:]},
        "tokens_equal_to_baseline": {
            name: all(pair[name]["generated_token_ids"] == pair[base]["generated_token_ids"]
                      for pair in records) for name in names[1:]},
        "trial_records": records,
    }
