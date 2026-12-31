"""G4c: check real INT8 storage, old versus new rows, and aligned comparisons."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bench.int8_value_generation import Int8ValueCache, _compare_logits, compare_generation
from tinyserve.generation import generate
from tinyserve.models.attention import AttentionMetadata
from tinyserve.models.llama import LlamaForCausalLM


def _model():
    config = transformers.LlamaConfig(hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, vocab_size=32,
                                      max_position_embeddings=16, eos_token_id=None)
    torch.manual_seed(7)
    return LlamaForCausalLM(config, device="cpu", dtype=torch.float16).eval()


@torch.no_grad()
def test_values_are_stored_as_codes_but_new_rows_are_used_at_fp16_precision():
    model = _model()
    cache = Int8ValueCache(model, 3)
    assert cache.key.dtype == torch.float16 and cache.value_codes.dtype == torch.int8
    assert cache.value_scales.dtype == torch.float32 and cache.value_scales.shape == (2, 3, 2, 1)
    assert not hasattr(cache, "value")
    assert cache.allocated_bytes == 2 * 3 * 2 * (8 * 2 + 8 + 4)
    assert cache.bytes_per_token * cache.capacity == cache.allocated_bytes
    key = cache.key.new_ones((1, 2, 8))
    value = key.clone()
    value[..., 1] = 0.5

    visible_key, visible_value = cache.write(0, key, value)
    assert torch.equal(visible_key, key) and torch.equal(visible_value, value)
    assert cache.length == 0
    assert cache.value_codes[0, 0, :, 1].tolist() == [64, 64]
    cache.length = 1  # A successful model forward normally commits this.
    retry_key, retry_value = cache.write(0, key * 2, value)
    assert retry_key[:, 0, 0].tolist() == [1.0, 2.0]
    assert torch.equal(retry_value[0, :, 1], value.new_full((2,), 64 / 127))
    assert torch.equal(retry_value[1:], value) and cache.length == 1
    cache.reset()
    _, after_reset = cache.write(0, key, -value)
    assert torch.equal(after_reset, -value)


def test_cached_baseline_matches_standard_generation_and_prefill_is_unchanged():
    model = _model()
    ids = torch.tensor([1, 4, 7, 9], dtype=torch.long)
    result = compare_generation(model, ids, 4)
    assert result["fp16_token_ids"] == generate(model, ids, 4, use_cache=True)[4:].tolist()
    assert len(result["int8_v_token_ids"]) == 4
    assert result["aligned_logit_max_abs_errors"][0] == 0
    assert result["int8_v_token_ids"][0] == result["fp16_token_ids"][0]
    assert result["capacity"] == 8 and result["committed_positions"] == 7
    assert result["fp16_cache_bytes"] == 1024 and result["int8_v_cache_bytes"] == 896


@torch.no_grad()
def test_failed_layer_does_not_commit_int8_history():
    model = _model()
    cache = Int8ValueCache(model, 3)
    positions = torch.arange(3)
    ids = torch.tensor([1, 4, 7])
    model(ids[:2], positions[:2], AttentionMetadata(positions[:2], cache=cache))
    committed = cache.value_codes[:, :2].clone(), cache.value_scales[:, :2].clone()

    def fail(_module, _inputs):
        raise RuntimeError("injected layer failure")

    hook = model.model.layers[1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="injected"):
            model(ids[2:], positions[2:], AttentionMetadata(positions[2:], cache=cache))
    finally:
        hook.remove()
    assert cache.length == 2
    assert torch.equal(cache.value_codes[:, :2], committed[0])
    assert torch.equal(cache.value_scales[:, :2], committed[1])
    scores = model(ids[2:], positions[2:], AttentionMetadata(positions[2:], cache=cache))
    assert cache.length == 3 and torch.isfinite(scores).all()


@pytest.mark.parametrize("mismatch", [None, 1])
def test_logit_errors_stop_at_first_different_choice(mismatch):
    reference = torch.tensor([[2., 0.], [3., 1.], [4., 2.]])
    candidate = reference.clone()
    if mismatch is not None:
        candidate[mismatch:] = torch.tensor([[1., 2.], [-100., 200.]])
    result = _compare_logits(reference, candidate)
    assert result["first_mismatch_index"] == mismatch
    assert result["aligned_rows"] == (3 if mismatch is None else 2)
    assert result["aligned_logit_max_abs_errors"] == ([0, 0, 0] if mismatch is None else [0, 2])


def test_int8_cache_rejects_non_fp16_models():
    with pytest.raises(ValueError, match="FP16"):
        Int8ValueCache(_model().float(), 3)
