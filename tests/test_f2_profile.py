"""F2b profiling helpers: exact summary maths and the call structure of a decode step; run only in Colab."""
import pytest

torch = pytest.importorskip("torch")

from bench.step_profile import LABELED_METHODS, profile_decode_steps, summarize_events
from tinyserve.paged_cache import PagedKVCache


def row(name, count, cpu_total=0.0, self_cpu=0.0, device=False, self_device=0.0):
    return {"name": name, "count": count, "device": device, "cpu_total_us": cpu_total,
            "self_cpu_us": self_cpu, "self_device_us": self_device}


def fake_events():
    return [
        row("tinyserve::attend", 44, cpu_total=44000.0),
        row("tinyserve::validate_request", 66, cpu_total=10000.0),
        row("tinyserve::slot_mapping", 44, cpu_total=6000.0),
        row("aten::item", 100, self_cpu=500.0),
        row("cudaStreamSynchronize", 80),
        row("cudaLaunchKernel", 600),
        row("aten::add", 10, self_cpu=2000.0),
        row("void kernel_a", 10, device=True, self_device=3000.0),
        row("void kernel_b", 10, device=True, self_device=1000.0),
        row("Memcpy DtoH (Device -> Pageable)", 40, device=True, self_device=200.0),
        row("aten::mm", 10, self_cpu=100.0, self_device=4000.0),  # repeats kernel time already counted
    ]


def test_summary_counts_gpu_rows_once_and_divides_by_steps():
    summary = summarize_events(fake_events(), steps=2)
    assert summary["gpu_busy_ms_per_step"] == pytest.approx((3000 + 1000 + 200) / 1e3 / 2)
    assert summary["label_calls_per_step"] == {"validate_request": 33, "slot_mapping": 22, "attend": 22}
    assert summary["label_cpu_ms_per_step"] == pytest.approx(
        {"validate_request": 5.0, "slot_mapping": 3.0, "attend": 22.0})
    assert summary["sync_calls_per_step"]["aten::item"] == 50
    assert summary["sync_calls_per_step"]["cudaStreamSynchronize"] == 40
    assert summary["sync_calls_per_step"]["cudaMemcpyAsync"] == 0
    assert summary["device_to_host_copies_per_step"] == 20
    assert summary["kernel_launches_per_step"] == 300


def test_top_cpu_ops_skip_labels_and_gpu_rows_and_sort_by_self_time():
    top = summarize_events(fake_events(), steps=2)["top_cpu_ops"]
    assert [entry["name"] for entry in top] == ["aten::add", "aten::item", "aten::mm"] + [
        entry["name"] for entry in top[3:]]
    assert top[0]["self_cpu_ms_per_step"] == pytest.approx(1.0)
    assert not any(entry["name"].startswith(("tinyserve::", "void ", "Memcpy")) for entry in top)
    assert len(summarize_events(fake_events(), steps=2, top=2)["top_cpu_ops"]) == 2


def test_no_gpu_rows_means_unknown_gpu_time_not_zero():
    events = [event for event in fake_events() if not event["device"]]
    assert summarize_events(events, steps=1)["gpu_busy_ms_per_step"] is None


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_step_counts(steps):
    with pytest.raises(ValueError):
        summarize_events(fake_events(), steps)


def tiny_model():
    transformers = pytest.importorskip("transformers")
    from tinyserve.models.llama import LlamaForCausalLM

    torch.manual_seed(29)
    config = transformers.LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=64, eos_token_id=5, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    return LlamaForCausalLM.from_huggingface(transformers.LlamaForCausalLM(config).eval())


def test_decode_step_calls_cache_methods_once_per_layer_and_restores_everything():
    model = tiny_model()
    originals = {name: getattr(PagedKVCache, name) for name in LABELED_METHODS}
    prompts = [torch.tensor([7, 9, 3, 7, 11, 2, 4, 6]), torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])]
    record = profile_decode_steps(model, prompts, steps=3, warmup_steps=1, block_size=2, max_batch_tokens=8)
    profile = record["profile"]
    layers = model.config.num_hidden_layers
    assert profile["label_calls_per_step"]["attend"] == layers
    assert profile["label_calls_per_step"]["slot_mapping"] == layers
    assert profile["label_calls_per_step"]["validate_request"] == layers + 1  # one per layer, one per forward
    assert profile["label_cpu_ms_per_step"]["attend"] > 0
    assert profile["gpu_busy_ms_per_step"] is None and profile["gpu_busy_fraction_of_profiled_step"] is None
    assert 0 < len(profile["top_cpu_ops"]) <= 12
    assert record["wall_ms_per_step_unprofiled"] > 0 and record["wall_ms_per_step_profiled"] > 0
    assert record["requests"] == 2 and record["steps"] == 3
    assert model.config.eos_token_id == 5  # EOS stopping is disabled only inside the run
    assert all(getattr(PagedKVCache, name) is originals[name] for name in LABELED_METHODS)


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"warmup_steps": 0}, {"block_size": 0},
                                    {"max_batch_tokens": True}, {"max_batch_tokens": 1}])
def test_invalid_settings_are_rejected(kwargs):
    settings = {"steps": 2, "warmup_steps": 1, "block_size": 2, "max_batch_tokens": 8}
    settings.update(kwargs)
    prompts = [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 5])]
    with pytest.raises(ValueError):
        profile_decode_steps(tiny_model(), prompts, **settings)


@pytest.mark.parametrize("prompts", [
    [], [torch.tensor([[1, 2]])], [torch.tensor([], dtype=torch.int64)], [torch.tensor([1.0, 2.0])],
])
def test_invalid_prompts_are_rejected(prompts):
    with pytest.raises(ValueError):
        profile_decode_steps(tiny_model(), prompts, steps=2, warmup_steps=1, block_size=2, max_batch_tokens=8)
