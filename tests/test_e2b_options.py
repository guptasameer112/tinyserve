"""E2b: engine options reach only TinyServe's side of the E2 comparison; run only in Colab."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import bench.engine_vs_hf as benchmark
from test_d5_engine import ScriptedModel

IDS = torch.tensor([[1, 7], [1, 9]])


def record(ids, new_tokens, total):
    times = [[(i + 1) * total / (new_tokens + 1) for i in range(new_tokens)] for _ in ids]
    row = benchmark.metrics_from_trace(times, total)
    row.update({"generated_token_ids": [[3] * new_tokens for _ in ids], "baseline_allocated_bytes": None,
                "peak_allocated_bytes": None, "incremental_peak_allocated_bytes": None})
    return row


def fake_measurements(monkeypatch):
    seen = []

    def tinyserve(model, ids, new_tokens, block_size, max_batch_tokens, **kwargs):
        seen.append(kwargs)
        return record(ids, new_tokens, 2)

    def hf(model, ids, new_tokens):  # takes no options: passing any would raise TypeError
        return record(ids, new_tokens, 1)

    monkeypatch.setattr(benchmark, "_measure_tinyserve", tinyserve)
    monkeypatch.setattr(benchmark, "_measure_hf", hf)
    return seen


@pytest.mark.parametrize("options", [None, {}])
def test_default_engine_gets_no_extra_keyword(monkeypatch, options):
    seen = fake_measurements(monkeypatch)
    result = benchmark.run_case(ScriptedModel(), ScriptedModel(), IDS, 3, trials=1, engine_options=options)
    assert seen == [{}, {}]  # one warmup and one measured trial
    assert result["tinyserve_engine_options"] == {}


def test_options_reach_every_tinyserve_run_and_are_recorded(monkeypatch):
    seen = fake_measurements(monkeypatch)
    options = {"hoist_validation": True, "attention_backend": "triton"}
    result = benchmark.run_case(ScriptedModel(), ScriptedModel(), IDS, 3, trials=2, engine_options=options)
    assert seen == [{"engine_options": options}] * 3  # one warmup and two measured trials
    assert result["tinyserve_engine_options"] == options
    assert result["tinyserve_engine_options"] is not options


@pytest.mark.parametrize("options", [["hoist_validation"], "hoist_validation", 1, (("a", 1),)])
def test_options_must_be_a_dict_and_fail_before_any_run(monkeypatch, options):
    seen = fake_measurements(monkeypatch)
    with pytest.raises(ValueError, match="engine_options"):
        benchmark.run_case(ScriptedModel(), ScriptedModel(), IDS, 3, trials=1, engine_options=options)
    assert seen == []


def test_engine_receives_the_options(monkeypatch):
    created = []
    engine_class = benchmark.InferenceEngine

    def capture(*args, **kwargs):
        created.append(kwargs)
        return engine_class(*args)  # the scripted model predates the options, so only record them

    monkeypatch.setattr(benchmark, "InferenceEngine", capture)
    model = ScriptedModel()
    benchmark._measure_tinyserve(model, torch.tensor([[1, 7]]), 2, 2, 8)
    benchmark._measure_tinyserve(model, torch.tensor([[1, 7]]), 2, 2, 8, engine_options={"prefix_caching": True})
    assert created == [{}, {"prefix_caching": True}]
