"""F3: compare eager and graph execution of one prepared paged TinyLlama decode step."""
import math
import time
from statistics import median

import torch

from tinyserve.models.attention import AttentionMetadata

BLOCK_SIZE = 16
WARMUP_STEPS = 3
PAIRS = 12
STEPS_PER_SAMPLE = 8


def _prefill(model, prompt_ids):
    positions = torch.arange(prompt_ids.numel(), device=prompt_ids.device)
    owners = torch.zeros_like(positions)
    blocks = prompt_ids.numel() // BLOCK_SIZE + 1
    cache = model.new_managed_paged_cache(blocks, BLOCK_SIZE, hoist_validation=True, attention_backend="triton")
    cache.reserve(0, prompt_ids.numel() + 1)
    logits = model(prompt_ids, positions, AttentionMetadata(positions, owners, paged_cache=cache))
    decode_position = positions[-1:] + 1
    return logits[-1:].argmax(dim=-1), AttentionMetadata(decode_position, owners[:1], paged_cache=cache)


def _capture(launch, device):
    # Warm libraries and JIT kernels on a side stream before capturing.
    current = torch.cuda.current_stream(device)
    warmup = torch.cuda.Stream(device=device)
    warmup.wait_stream(current)
    with torch.cuda.stream(warmup):
        for _ in range(WARMUP_STEPS):
            launch()
    current.wait_stream(warmup)
    torch.cuda.synchronize(device)

    begin = time.perf_counter()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warmup):
        outputs = launch()
    torch.cuda.synchronize(device)
    capture_ms = (time.perf_counter() - begin) * 1e3
    return graph, outputs, capture_ms


def _kv_at(cache, slot):
    return tuple(pool.flatten(1, 2)[:, slot] for pool in (cache.key, cache.value))


def _assert_match(actual, expected):
    torch.testing.assert_close(actual[0], expected[0], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)


def _check_replay(model, prompt_ids, input_ids, metadata, eager, replay, graph_outputs):
    original = input_ids.clone()
    other = (original + 1) % model.config.vocab_size
    cache = metadata.paged_cache
    slot = cache.slot_mapping(metadata.positions, metadata.sequence_ids).long()
    first_logits = None
    checks = []
    for token in (original, other):
        _, reference_metadata = _prefill(model, prompt_ids)
        reference_cache = reference_metadata.paged_cache
        reference_slot = reference_cache.slot_mapping(
            reference_metadata.positions, reference_metadata.sequence_ids).long()
        expected_logits = model(token, reference_metadata.positions, reference_metadata)
        expected = expected_logits, expected_logits.argmax(dim=-1)
        assert dict(reference_cache.lengths) == {0: prompt_ids.numel() + 1}

        input_ids.copy_(token)
        _assert_match(eager(), expected)
        eager_kv = _kv_at(cache, slot)
        # Force replay, not eager, to populate the decode slot before reading it back.
        for pool in (cache.key, cache.value):
            pool.flatten(1, 2).index_fill_(1, slot, float("nan"))
        replay()
        _assert_match(graph_outputs, expected)
        for actual, eager_row, reference in zip(_kv_at(cache, slot), eager_kv, _kv_at(reference_cache, reference_slot)):
            torch.testing.assert_close(actual, eager_row, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
        if first_logits is None:
            first_logits = graph_outputs[0].clone()
        elif torch.equal(first_logits, graph_outputs[0]):
            raise RuntimeError("changing the token did not change the captured logits")
        checks.append({
            "input_token_id": token.item(),
            "greedy_token_id": graph_outputs[1].item(),
            "max_abs_logit_error_vs_public_eager": (graph_outputs[0] - expected_logits).abs().max().item(),
        })

    input_ids.copy_(original)
    assert dict(cache.lengths) == {0: prompt_ids.numel()}
    return checks


def _wall_ms(launch, device):
    torch.cuda.synchronize(device)
    begin = time.perf_counter()
    for _ in range(STEPS_PER_SAMPLE):
        launch()
    torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - begin) * 1e3 / STEPS_PER_SAMPLE
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("invalid wall time in decode benchmark")
    return elapsed


@torch.no_grad()
def measure_decode(model, prompt_ids):
    """Replay one slot with a static cache plan. Never commit the replayed decode row."""
    weight = model.get_input_embeddings().weight
    if model.training or not weight.is_cuda or weight.dtype != torch.float16 or weight.device != prompt_ids.device:
        raise ValueError("expected an eval FP16 CUDA model and prompt IDs on the same device")
    if prompt_ids.ndim != 1 or not 2 <= prompt_ids.numel() < model.config.max_position_embeddings:
        raise ValueError("expected a one-dimensional prompt with room for one decode token")
    device = weight.device
    input_ids, metadata = _prefill(model, prompt_ids)
    metadata.paged_cache.prepare_forward(model, metadata.positions, metadata.sequence_ids)

    def eager():
        logits = model.lm_head(model.model._forward_prevalidated(input_ids, metadata)).float()
        return logits, logits.argmax(dim=-1)

    graph, outputs, capture_ms = _capture(eager, device)
    begin = time.perf_counter()
    graph.replay()
    torch.cuda.synchronize(device)
    first_replay_ms = (time.perf_counter() - begin) * 1e3
    checks = _check_replay(model, prompt_ids, input_ids, metadata, eager, graph.replay, outputs)
    pairs = []
    for pair in range(PAIRS):
        modes = (("eager", eager), ("graph", graph.replay))
        if pair % 2:
            modes = modes[::-1]
        pairs.append({"first": modes[0][0], **{mode + "_ms": _wall_ms(run, device) for mode, run in modes}})
    latency = {}
    for mode in ("eager", "graph"):
        values = [pair[mode + "_ms"] for pair in pairs]
        latency[mode] = {"min_ms": min(values), "median_ms": median(values), "max_ms": max(values)}
    return {
        "prompt_tokens": prompt_ids.numel(),
        "visible_tokens": prompt_ids.numel() + 1,
        "block_size": BLOCK_SIZE,
        "capture_ms": capture_ms,
        "first_replay_ms": first_replay_ms,
        "parity": checks,
        "latency_ms_per_decode": latency,
        "paired_latency_reduction_fraction": median(1 - pair["graph_ms"] / pair["eager_ms"] for pair in pairs),
        "graph_faster_pairs": sum(pair["graph_ms"] < pair["eager_ms"] for pair in pairs),
        "pairs": pairs,
    }
