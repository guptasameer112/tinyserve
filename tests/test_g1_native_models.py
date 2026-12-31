"""G1: native dispatch, Qwen2 weight layout, parity and serving stop IDs."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import tinyserve.engine.engine as engine_module
import tinyserve.generation as generation_module
from tinyserve.engine.engine import InferenceEngine
from tinyserve.models.llama import LlamaForCausalLM
from tinyserve.models.loader import from_huggingface, load_native_model
from tinyserve.models.qwen2 import Qwen2ForCausalLM
from tinyserve.probe import compare_full_model
from tinyserve.weights import expected_param_count


@pytest.fixture
def qwen_reference():
    torch.manual_seed(7)
    config = transformers.Qwen2Config(
        hidden_size=112, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=14, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=32, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    reference = transformers.Qwen2ForCausalLM(config).eval()
    reference.generation_config.eos_token_id = [2, 3]
    with torch.no_grad():
        for layer in reference.model.layers:
            for name in ("q_proj", "k_proj", "v_proj"):
                getattr(layer.self_attn, name).bias.normal_(std=0.1)
    return reference


def test_native_qwen_weights_and_fp32_logits(qwen_reference):
    model = from_huggingface(qwen_reference)
    assert type(model) is Qwen2ForCausalLM and not model.training
    expected = qwen_reference.state_dict()
    actual = model.state_dict()
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    attn = model.model.layers[0].self_attn
    assert (attn.q_proj.bias.numel(), attn.k_proj.bias.numel(), attn.v_proj.bias.numel()) == (112, 16, 16)
    assert attn.o_proj.bias is None
    assert sum(parameter.numel() for parameter in model.parameters()) == expected_param_count(model.config)
    result = compare_full_model(model, qwen_reference, torch.tensor([1, 7, 9, 12]))
    assert result["argmax_equal"] and result["max_abs_diff"] < 1e-5


def test_native_loader_keeps_llama_dispatch():
    config = transformers.LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
    )
    reference = transformers.LlamaForCausalLM(config).eval()
    assert type(from_huggingface(reference)) is LlamaForCausalLM
    assert LlamaForCausalLM.from_huggingface(reference).config is reference.config


def test_native_loader_reads_local_checkpoint(tmp_path, monkeypatch, qwen_reference):
    qwen_reference.save_pretrained(tmp_path)
    tokenizer = object()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    loaded_tokenizer, model = load_native_model(tmp_path, device="cpu", dtype=torch.float32)
    assert loaded_tokenizer is tokenizer
    assert type(model) is Qwen2ForCausalLM and model.config.eos_token_id == [2, 3]
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.bias,
                               qwen_reference.model.layers[0].self_attn.q_proj.bias, rtol=0, atol=0)


def test_native_loader_rejects_missing_checkpoint_weights(tmp_path, qwen_reference):
    state = qwen_reference.state_dict()
    del state["model.layers.0.self_attn.q_proj.bias"]
    qwen_reference.save_pretrained(tmp_path, state_dict=state)
    with pytest.raises(ValueError, match="checkpoint weights did not load cleanly"):
        load_native_model(tmp_path, device="cpu", dtype=torch.float32)


def test_unsupported_family_rejected_before_weights(tmp_path, monkeypatch):
    transformers.GPT2Config().save_pretrained(tmp_path)

    def unexpected_load(*args, **kwargs):
        pytest.fail("unregistered architecture should not load weights")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", unexpected_load)
    with pytest.raises(ValueError, match="unsupported native model_type 'gpt2'"):
        load_native_model(tmp_path, device="cpu")


@pytest.mark.parametrize("changes,match", [
    ({"use_sliding_window": True}, "full_attention"),
    ({"layer_types": ["full_attention", "sliding_attention"]}, "full_attention"),
    ({"layer_types": ["full_attention", "linear_attention"]}, "full_attention"),
    ({"rope_parameters": {"rope_type": "linear", "factor": 2.0}}, "unscaled"),
])
def test_qwen_unsupported_variants_raise(qwen_reference, changes, match):
    config = SimpleNamespace(**{**vars(qwen_reference.config), "model_type": "qwen2", **changes})
    with pytest.raises(ValueError, match=match):
        Qwen2ForCausalLM(config)


@pytest.mark.parametrize("stop_id", [2, 3])
def test_checkpoint_stop_ids_reach_generation_and_engine(qwen_reference, monkeypatch, stop_id):
    model = from_huggingface(qwen_reference)
    assert model.config.eos_token_id == [2, 3]
    assert qwen_reference.config.eos_token_id == 2
    assert model.config.eos_token_id is not qwen_reference.generation_config.eos_token_id
    assert not hasattr(model, "generation_config")

    def sample(scores, temperature, top_k, top_p, generator):
        assert (temperature, top_k, top_p) == (0.0, 0, 1.0)
        return stop_id

    monkeypatch.setattr(generation_module, "sample_token", sample)
    monkeypatch.setattr(engine_module, "sample_token", sample)
    prompt = torch.tensor([1, 7])
    assert generation_module.generate(model, prompt, 3, use_cache=True).tolist() == [1, 7, stop_id]
    engine = InferenceEngine(model, kv_budget_bytes=4096, block_size=2)
    engine.add_request(0, prompt, 3)
    finished, = engine.step()
    assert finished.generated_tokens == (stop_id,) and finished.finish_reason == "eos"
    assert not engine.has_pending_requests and not any(engine.cache.ref_counts)
