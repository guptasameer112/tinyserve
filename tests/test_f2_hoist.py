"""F2c hoisted validation: same outputs as the default path, far fewer checks; run only in Colab."""
import random

import pytest

torch = pytest.importorskip("torch")

import tinyserve.paged_cache as paged_cache_module
from bench.step_profile import time_variants
from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.generation import generate
from tinyserve.models.attention import AttentionMetadata, reference_attention
from tinyserve.paged_cache import PagedKVCache

BLOCK = 2


def tiny_model():
    transformers = pytest.importorskip("transformers")
    from tinyserve.models.llama import LlamaForCausalLM

    torch.manual_seed(29)
    config = transformers.LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=32, eos_token_id=None, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    return LlamaForCausalLM.from_huggingface(transformers.LlamaForCausalLM(config).eval())


def make_cache(model, hoist, blocks=16):
    return model.new_managed_paged_cache(blocks, BLOCK, hoist_validation=hoist)


@torch.no_grad()
def forward(model, cache, rows):
    """rows: (request_id, start_position, tokens). Reserves capacity, runs one packed forward."""
    for request_id, start, tokens in rows:
        cache.reserve(request_id, start + len(tokens))
    ids = torch.tensor([t for _, _, tokens in rows for t in tokens])
    positions = torch.tensor([start + i for _, start, tokens in rows for i in range(len(tokens))])
    owners = torch.tensor([rid for rid, _, tokens in rows for _ in tokens])
    return model(ids, positions, AttentionMetadata(positions, owners, paged_cache=cache))


def committed_kv(cache):
    layer_key = cache.key.reshape(cache.key.shape[0], -1, *cache.key.shape[-2:])
    layer_value = cache.value.reshape_as(layer_key)
    result = {}
    for request_id, length in cache.lengths.items():
        slots = cache._request_slots(request_id, torch.arange(length)).long()
        result[request_id] = (layer_key[:, slots].clone(), layer_value[:, slots].clone())
    return result


TRACE = [
    [(0, 0, [3, 5, 7, 9, 11]), (1, 0, [2, 4, 6])],                       # two prefills
    [(0, 5, [13]), (1, 3, [8]), (2, 0, [1, 3, 5, 7])],                   # decode plus a new prefill
    [(0, 6, [15]), (1, 4, [9, 10]), (2, 4, [12])],                       # decode and a two-token chunk
]


def test_hoisted_forward_matches_the_default_path_exactly():
    model = tiny_model()
    default, hoisted = make_cache(model, False), make_cache(model, True)
    for rows in TRACE:
        assert torch.equal(forward(model, default, rows), forward(model, hoisted, rows))
        assert dict(default.lengths) == dict(hoisted.lengths)
    for request_id, (keys, values) in committed_kv(default).items():
        assert torch.equal(keys, committed_kv(hoisted)[request_id][0])
        assert torch.equal(values, committed_kv(hoisted)[request_id][1])


def count_calls(monkeypatch):
    counts = {"validate_request": 0, "slot_mapping": 0, "visibility_checks": 0, "attention_calls": 0}
    for name in ("validate_request", "slot_mapping"):
        original = getattr(PagedKVCache, name)

        def wrapper(self, *args, _original=original, _name=name, **kwargs):
            counts[_name] += 1
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(PagedKVCache, name, wrapper)
    original_attention = paged_cache_module.grouped_query_attention

    def spy(*args, **kwargs):
        counts["attention_calls"] += 1
        counts["visibility_checks"] += bool(kwargs.get("check_visible", True))
        return original_attention(*args, **kwargs)
    monkeypatch.setattr(paged_cache_module, "grouped_query_attention", spy)
    return counts


def test_default_validates_every_layer_and_hoisting_validates_once_per_forward(monkeypatch):
    model = tiny_model()
    layers = model.config.num_hidden_layers
    counts = count_calls(monkeypatch)
    forward(model, make_cache(model, False), TRACE[0])
    assert counts == {"validate_request": layers + 1, "slot_mapping": layers,
                      "visibility_checks": 2 * layers, "attention_calls": 2 * layers}
    for name in counts:
        counts[name] = 0
    forward(model, make_cache(model, True), TRACE[0])
    assert counts == {"validate_request": 1, "slot_mapping": 0,
                      "visibility_checks": 0, "attention_calls": 2 * layers}


def test_plan_lifecycle_and_stale_plans_are_never_used(monkeypatch):
    model = tiny_model()
    cache = make_cache(model, True)
    cache.reserve(0, 4)
    positions, owners = torch.tensor([0, 1, 2]), torch.zeros(3, dtype=torch.int64)
    query, key, value = torch.randn(3, 4, 16), torch.randn(3, 2, 16), torch.randn(3, 2, 16)
    with torch.no_grad():
        assert cache._plan is None
        cache.prepare_forward(model, positions, owners)
        assert cache._plan is not None
        cache.reserve(0, 5)
        assert cache._plan is None, "reserving capacity must drop the plan"

        cache.prepare_forward(model, positions, owners)
        counts = count_calls(monkeypatch)
        cache.attend(0, query, key, value, positions, owners)
        assert counts["validate_request"] == 0 and counts["slot_mapping"] == 0   # the plan was used
        cache.attend(0, query, key, value, positions.clone(), owners.clone())
        assert counts["validate_request"] == 1 and counts["slot_mapping"] == 1   # different tensors: no plan

        cache.prepare_forward(model, positions, owners)
        cache.commit(owners)
        assert cache._plan is None and cache.lengths[0] == 3
        cache.reserve(0, 6)
        cache.prepare_forward(model, torch.tensor([3]), torch.zeros(1, dtype=torch.int64))
        cache.release_request(0)
        assert cache._plan is None
        cache.reserve(1, 2)
        cache.prepare_forward(model, torch.tensor([0]), torch.ones(1, dtype=torch.int64))
        cache.reset(1)
        assert cache._plan is None


def test_validation_errors_are_still_raised_and_leave_no_plan():
    model = tiny_model()
    cache = make_cache(model, True)
    cache.reserve(0, 4)
    positions, owners = torch.tensor([1, 2]), torch.zeros(2, dtype=torch.int64)  # must start at 0
    with pytest.raises(ValueError, match="consecutively"):
        with torch.no_grad():
            cache.prepare_forward(model, positions, owners)
    assert cache._plan is None and dict(cache.lengths) == {0: 0}
    with pytest.raises(ValueError, match="gradients"):
        cache.prepare_forward(model, torch.tensor([0]), torch.zeros(1, dtype=torch.int64))


@pytest.mark.parametrize("flag", ["yes", 1, None])
def test_flag_must_be_a_bool(flag):
    with pytest.raises(ValueError):
        tiny_model().new_managed_paged_cache(4, BLOCK, hoist_validation=flag)


def test_reference_attention_visibility_check_can_be_skipped_only_on_request():
    query, key = torch.randn(2, 1, 4), torch.randn(3, 1, 4)
    blind = torch.tensor([[True, False, False], [False, False, False]])
    with pytest.raises(ValueError, match="visible key"):
        reference_attention(query, key, key, blind)
    output, _ = reference_attention(query, key, key, blind, check_visible=False)
    assert output.shape == query.shape and torch.isfinite(output[0]).all()


def engine_for(model, blocks, block_size=2, batch_tokens=3, **options):
    one_block = plan_kv_memory(model, 10**6, block_size).bytes_per_block
    return InferenceEngine(model, blocks * one_block, block_size, batch_tokens, **options)


def test_engine_flag_reaches_the_cache():
    model = tiny_model()
    assert engine_for(model, 4).cache.hoist_validation is False
    assert engine_for(model, 4, hoist_validation=True).cache.hoist_validation is True


@pytest.mark.parametrize("hoist", [False, True])
def test_preemption_and_replay_match_generate(hoist):
    model = tiny_model()
    engine = engine_for(model, blocks=3, hoist_validation=hoist)
    prompts = [torch.tensor([1, 7]), torch.tensor([1, 12])]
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


def test_shared_prefix_workloads_with_hoisting_and_prefix_caching_match_generate():
    model = tiny_model()
    shared = [5, 9, 3, 7, 11, 2]
    total_reused = 0
    for seed in range(4):
        rng = random.Random(seed)
        jobs = [(owner, torch.tensor(shared + [rng.randrange(1, 64) for _ in range(rng.randrange(1, 4))]),
                 rng.randrange(1, 5)) for owner in range(6)]
        expected = {owner: tuple(generate(model, prompt, new).tolist()) for owner, prompt, new in jobs}
        engine = engine_for(model, blocks=9, batch_tokens=5, prefix_caching=True, hoist_validation=True)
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


def test_failure_in_a_later_layer_retries_without_stale_plan_effects():
    model = tiny_model()
    engine = engine_for(model, blocks=4, hoist_validation=True)
    prompt = torch.tensor([1, 7])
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


def test_time_variants_reports_matching_tokens_alternating_order_and_restores_eos():
    model = tiny_model()
    model.config.eos_token_id = 5
    prompts = [torch.tensor([7, 9, 3, 7, 11, 2, 4, 6]), torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])]
    record = time_variants(model, prompts, {"baseline": {}, "hoisted": {"hoist_validation": True}},
                           trials=2, steps=3, warmup_steps=1, block_size=2, max_batch_tokens=8)
    assert model.config.eos_token_id == 5
    assert [pair["order"] for pair in record["trial_records"]] == [
        ["hoisted", "baseline"], ["baseline", "hoisted"]]
    assert record["tokens_equal_to_baseline"] == {"hoisted": True}
    assert record["mean_step_ms"]["baseline"]["n"] == 2
    assert record["pooled_step_ms"]["hoisted"]["n"] == 6
    assert record["baseline_over_variant_step_time"]["hoisted"]["n"] == 2
    assert all(len(pair["baseline"]["step_ms"]) == 3 for pair in record["trial_records"])


@pytest.mark.parametrize("variants", [{}, {"only": {}}, {"a": {}, "b": "x"}, {1: {}, "b": {}}, [("a", {})]])
def test_time_variants_rejects_bad_variants(variants):
    with pytest.raises(ValueError):
        time_variants(tiny_model(), [torch.tensor([1, 2, 3, 4])], variants, trials=1, steps=1,
                      warmup_steps=1, block_size=2, max_batch_tokens=4)
