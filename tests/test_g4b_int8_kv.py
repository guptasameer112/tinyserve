"""G4b: check the isolated modes and capture a real one-token model step."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bench.int8_kv_activations import compare_decode_attention, probe_decode
from tinyserve.models.attention import AttentionMetadata
from tinyserve.models.llama import LlamaForCausalLM


def test_k_only_changes_weights_but_v_only_does_not():
    query = torch.tensor([[[0, 1]]], dtype=torch.float16)
    key = torch.tensor([[[1, 0.5]], [[0, 0]], [[1, 0.5]]], dtype=torch.float16)
    value = key.clone()
    modes = compare_decode_attention(query, key, value)
    assert set(modes) == {"k_only", "v_only", "k_and_v"}
    assert modes["k_only"]["weights_max_abs_error"] > 0
    assert modes["k_only"]["output_rmse"] > 0
    assert modes["v_only"]["weights_max_abs_error"] == 0
    assert modes["v_only"]["output_rmse"] > 0
    assert modes["k_and_v"]["weights_max_abs_error"] == modes["k_only"]["weights_max_abs_error"]


def test_current_token_is_not_quantized():
    query = torch.ones(1, 1, 2, dtype=torch.float16)
    key = torch.tensor([[[0, 0]], [[1, 0.5]]], dtype=torch.float16)
    value = key.clone()
    modes = compare_decode_attention(query, key, value)
    for metrics in modes.values():
        assert metrics == {"output_max_abs_error": 0, "output_rmse": 0,
                           "output_relative_rmse": 0, "weights_max_abs_error": 0}


def test_probe_captures_every_layer_without_changing_baseline():
    config = transformers.LlamaConfig(hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, vocab_size=32,
                                      max_position_embeddings=16)
    torch.manual_seed(7)
    model = LlamaForCausalLM(config, device="cpu", dtype=torch.float16).eval()
    ids = torch.tensor([1, 4, 7, 9], dtype=torch.long)
    positions = torch.arange(ids.numel(), device=ids.device)
    with torch.no_grad():
        baseline = model(ids, positions, AttentionMetadata(positions))[-1].clone()
    projections = [layer.self_attn.q_proj for layer in model.model.layers]
    hook_counts = [len(projection._forward_hooks) for projection in projections]
    result = probe_decode(model, ids)
    assert result["history_tokens"] == 4
    assert result["decode_input_id"] == baseline.argmax().item()
    assert result["query_shape"] == [1, 4, 8]
    assert result["visible_kv_shape"] == [5, 2, 8]
    assert [row["layer"] for row in result["layers"]] == [0, 1]
    assert all(row["modes"]["v_only"]["weights_max_abs_error"] == 0 for row in result["layers"])
    assert [len(projection._forward_hooks) for projection in projections] == hook_counts
    with torch.no_grad():
        assert torch.equal(model(ids, positions, AttentionMetadata(positions))[-1], baseline)
