"""F2d Triton backend: matches the gather path closely, routes only one-token requests to the kernel; Colab only."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

import tinyserve.paged_cache as paged_cache_module
from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.generation import generate
from tinyserve.models.attention import AttentionMetadata

DEVICE = "cuda"
BLOCK = 2


def tiny_model(device=DEVICE, dtype=torch.float32):
    transformers = pytest.importorskip("transformers")
    from tinyserve.models.llama import LlamaForCausalLM

    torch.manual_seed(29)
    config = transformers.LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=32, eos_token_id=None, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    reference = transformers.LlamaForCausalLM(config).to(device=device, dtype=dtype).eval()
    return LlamaForCausalLM.from_huggingface(reference)


def make_cache(model, backend, hoist, blocks=16):
    return model.new_managed_paged_cache(blocks, BLOCK, hoist_validation=hoist, attention_backend=backend)


@torch.no_grad()
def forward(model, cache, rows):
    for request_id, start, tokens in rows:
        cache.reserve(request_id, start + len(tokens))
    ids = torch.tensor([t for _, _, tokens in rows for t in tokens], device=DEVICE)
    positions = torch.tensor([start + i for _, start, tokens in rows for i in range(len(tokens))], device=DEVICE)
    owners = torch.tensor([rid for rid, _, tokens in rows for _ in tokens], device=DEVICE)
    return model(ids, positions, AttentionMetadata(positions, owners, paged_cache=cache))


def committed_kv(cache):
    layer_key = cache.key.reshape(cache.key.shape[0], -1, *cache.key.shape[-2:])
    layer_value = cache.value.reshape_as(layer_key)
    result = {}
    for request_id, length in cache.lengths.items():
        slots = cache._request_slots(request_id, torch.arange(length, device=DEVICE)).long()
        result[request_id] = (layer_key[:, slots].clone(), layer_value[:, slots].clone())
    return result


TRACE = [
    [(0, 0, [3, 5, 7, 9, 11]), (1, 0, [2, 4, 6])],                    # two prefills: no kernel rows
    [(0, 5, [13]), (1, 3, [8]), (2, 0, [1, 3, 5, 7])],                # two decode rows and a prefill
    [(0, 6, [15]), (1, 4, [9, 10]), (2, 4, [12])],                    # decode rows around a two-token chunk
    [(0, 7, [1]), (1, 6, [2]), (2, 5, [3])],                          # pure decode: every row is a kernel row
]


def spy_kernel(monkeypatch):
    calls = []
    original = paged_cache_module.paged_decode_attention

    def spy(query, *args, **kwargs):
        calls.append(query.shape[0])
        return original(query, *args, **kwargs)
    monkeypatch.setattr(paged_cache_module, "paged_decode_attention", spy)
    return calls


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.float16, 2e-2)])
def test_kernel_backend_matches_the_gather_path_on_a_mixed_trace(monkeypatch, dtype, tolerance):
    model = tiny_model(dtype=dtype)
    calls = spy_kernel(monkeypatch)
    gather, kernel = make_cache(model, "gather", False), make_cache(model, "triton", True)
    launches = []
    for rows in TRACE:
        before = len(calls)
        expected = forward(model, gather, rows)
        actual = forward(model, kernel, rows)
        launches.append(calls[before:])
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        assert dict(gather.lengths) == dict(kernel.lengths)
    # One kernel launch per layer (two layers), covering only the one-token requests.
    assert launches == [[], [2, 2], [2, 2], [3, 3]]
    for request_id, (keys, values) in committed_kv(gather).items():
        torch.testing.assert_close(committed_kv(kernel)[request_id][0], keys, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(committed_kv(kernel)[request_id][1], values, atol=tolerance, rtol=tolerance)


def test_default_cache_never_reaches_the_kernel(monkeypatch):
    model = tiny_model()
    calls = spy_kernel(monkeypatch)
    for hoist in (False, True):
        cache = make_cache(model, "gather", hoist)
        for rows in TRACE:
            forward(model, cache, rows)
    assert calls == []


def test_backend_options_are_validated():
    model = tiny_model()
    assert make_cache(model, "gather", False).attention_backend == "gather"
    assert make_cache(model, "triton", True).attention_backend == "triton"
    with pytest.raises(ValueError, match="hoist_validation"):
        model.new_managed_paged_cache(8, BLOCK, attention_backend="triton")
    with pytest.raises(ValueError, match="attention_backend"):
        model.new_managed_paged_cache(8, BLOCK, hoist_validation=True, attention_backend="cuda_graphs")
    with pytest.raises(ValueError, match="CUDA"):
        tiny_model("cpu").new_managed_paged_cache(8, BLOCK, hoist_validation=True, attention_backend="triton")
    for block_size in (3, 64):
        with pytest.raises(ValueError, match="block_size"):
            model.new_managed_paged_cache(8, block_size, hoist_validation=True, attention_backend="triton")


def engine_for(model, blocks, block_size=2, batch_tokens=3, **options):
    one_block = plan_kv_memory(model, 10**6, block_size).bytes_per_block
    return InferenceEngine(model, blocks * one_block, block_size, batch_tokens, **options)


KERNEL = {"hoist_validation": True, "attention_backend": "triton"}


def test_engine_flag_reaches_the_cache():
    model = tiny_model()
    assert engine_for(model, 4).cache.attention_backend == "gather"
    assert engine_for(model, 4, **KERNEL).cache.attention_backend == "triton"


def test_preemption_and_replay_match_generate_with_the_kernel():
    model = tiny_model()
    engine = engine_for(model, blocks=3, **KERNEL)
    prompts = [torch.tensor([1, 7], device=DEVICE), torch.tensor([1, 12], device=DEVICE)]
    expected = [tuple(generate(model, prompt, 4).tolist()) for prompt in prompts]
    for owner, prompt in enumerate(prompts):
        engine.add_request(owner, prompt, 4)
    for _ in range(40):
        if not engine.has_pending_requests:
            break
        engine.step()
    else:
        pytest.fail("engine did not terminate")
    assert engine.scheduler.requests[1].preemptions == 1
    assert [engine.get_output(owner).token_ids for owner in range(2)] == expected
    assert engine.cache.ref_counts == (0,) * engine.cache.num_blocks


def test_shared_prefix_workloads_with_the_kernel_match_generate():
    model = tiny_model()
    shared = [5, 9, 3, 7, 11, 2]
    total_reused = 0
    for seed in range(4):
        rng = random.Random(seed)
        jobs = [(owner, torch.tensor(shared + [rng.randrange(1, 64) for _ in range(rng.randrange(1, 4))],
                                     device=DEVICE), rng.randrange(1, 5)) for owner in range(6)]
        expected = {owner: tuple(generate(model, prompt, new).tolist()) for owner, prompt, new in jobs}
        engine = engine_for(model, blocks=9, batch_tokens=5, prefix_caching=True, **KERNEL)
        pending, steps = list(jobs), 0
        while pending or engine.has_pending_requests:
            if pending and rng.random() < 0.5:
                owner, prompt, new = pending.pop(0)
                engine.add_request(owner, prompt, new)
            if engine.has_pending_requests:
                engine.step()
            steps += 1
            assert steps < 400
        assert {owner: engine.get_output(owner).token_ids for owner, _, _ in jobs} == expected
        total_reused += engine.prefix_reused_tokens
        assert engine.cache.ref_counts == (0,) * engine.cache.num_blocks
    assert total_reused > 0


def test_failure_in_a_later_layer_retries_with_the_kernel():
    model = tiny_model()
    engine = engine_for(model, blocks=4, **KERNEL)
    prompt = torch.tensor([1, 7], device=DEVICE)
    expected = tuple(generate(model, prompt, 3).tolist())
    engine.add_request(0, prompt, 3)
    engine.step()
    lengths_before = dict(engine.cache.lengths)

    def fail(module, args):
        raise RuntimeError("injected later-layer failure")

    hook = model.model.layers[1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="later-layer"):
            engine.step()
    finally:
        hook.remove()
    assert dict(engine.cache.lengths) == lengths_before
    engine.run()
    assert engine.get_output(0).token_ids == expected
    assert engine.cache.ref_counts == (0,) * engine.cache.num_blocks
