"""G4d: paired timing of FP16 and INT8-V specializations of one paged decode kernel."""
import math
from functools import partial
from statistics import median

import torch

from bench.int8_kv import _bytes, quantize_vectors
from tinyserve.kernels.paged_decode import _launch_paged_decode

PAIRS = 12
LAUNCHES_PER_REPLAY = 32


def pack_values(value_pool):
    """Pack an entire synthetic pool; kept outside the timed region."""
    codes, scales = quantize_vectors(value_pool.flatten(0, 1))
    return codes.reshape_as(value_pool), scales.reshape(*value_pool.shape[:-1], 1)


def _capture(launch):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(LAUNCHES_PER_REPLAY):
            launch()
    return graph


def _event_us(graph, start, end):
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / LAUNCHES_PER_REPLAY


def measure_case(requests, context, seed=42):
    """Time one layer with TinyLlama head shapes and fixed, disjoint scrambled blocks."""
    if requests < 1 or context < 1:
        raise ValueError("requests and context must be positive")
    block_size, kv_heads, head_dim = 16, 4, 64
    blocks_per_request = (context + block_size - 1) // block_size
    blocks = requests * blocks_per_request
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (blocks, block_size, kv_heads, head_dim)
    options = {"device": generator.device, "dtype": torch.float16, "generator": generator}
    keys, values = torch.randn(shape, **options), torch.randn(shape, **options)
    query = torch.randn((requests, 32, head_dim), **options)
    tables = torch.randperm(blocks, device=query.device, dtype=torch.int32, generator=generator)
    tables = tables.reshape(requests, blocks_per_request)
    lengths = torch.full((requests,), context, device=query.device, dtype=torch.int32)
    codes, scales = pack_values(values)
    fp16_out, int8_out, reconstructed_out = (torch.empty_like(query) for _ in range(3))
    fp16_launch = partial(_launch_paged_decode, fp16_out, query, keys, values, tables, lengths)
    int8_launch = partial(_launch_paged_decode, int8_out, query, keys, codes, tables, lengths, scales)

    # Verify this workload outside timing; pytest also checks against an independent oracle.
    fp16_launch()
    int8_launch()
    reconstructed = (codes.float() * scales).half()
    _launch_paged_decode(reconstructed_out, query, keys, reconstructed, tables, lengths)
    torch.testing.assert_close(int8_out, reconstructed_out, atol=2e-3, rtol=2e-3)
    errors = int8_out.float() - fp16_out.float()
    max_abs_error = errors.abs().max().item()
    if not math.isfinite(max_abs_error):
        raise RuntimeError("nonfinite attention output in timing case")
    del reconstructed, reconstructed_out, errors

    torch.cuda.synchronize()
    graphs = [_capture(launch) for launch in (fp16_launch, int8_launch)]
    for graph in graphs:
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    pairs = []
    for pair in range(PAIRS):
        order = (0, 1) if pair % 2 == 0 else (1, 0)
        samples = [0.0, 0.0]
        for mode in order:
            samples[mode] = _event_us(graphs[mode], start, end)
        if not all(math.isfinite(sample) and sample > 0 for sample in samples):
            raise RuntimeError("invalid CUDA event timing sample")
        fp16_us, int8_v_us = samples
        pairs.append({"first": ("fp16", "int8_v")[order[0]], "fp16_us": fp16_us, "int8_v_us": int8_v_us})

    summary = {}
    for mode in ("fp16", "int8_v"):
        times = [pair[mode + "_us"] for pair in pairs]
        summary[mode] = {"min_us": min(times), "median_us": median(times), "max_us": max(times)}
    fp16_bytes = _bytes(keys, values)
    int8_v_bytes = _bytes(keys, codes, scales)
    return {
        "requests": requests, "context_tokens_including_query": context, "seed": seed,
        "block_size": block_size, "allocated_blocks": blocks,
        "storage": {
            "fp16_bytes": fp16_bytes, "int8_v_bytes": int8_v_bytes, "scale_bytes": _bytes(scales),
            "reduction_fraction": 1 - int8_v_bytes / fp16_bytes,
        },
        "max_abs_error_vs_fp16": max_abs_error,
        "timing_us_per_launch": summary,
        "paired_latency_reduction_fraction": median(1 - pair["int8_v_us"] / pair["fp16_us"] for pair in pairs),
        "int8_v_faster_pairs": sum(pair["int8_v_us"] < pair["fp16_us"] for pair in pairs),
        "pairs": pairs,
    }
