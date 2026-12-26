"""Test the prefill instrumentation with a tiny CPU module in Colab."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from bench.prefill_profile import _pair_observations, observe_forward, run_first_token_probe


class ToyModel(torch.nn.Module):
    def __init__(self, last_row_only):
        super().__init__()
        self.head = torch.nn.Linear(4, 7)
        self.last_row_only = last_row_only

    def get_output_embeddings(self):
        return self.head

    def forward(self, hidden):
        return self.head(hidden[:, -1:, :] if self.last_row_only else hidden)


@pytest.mark.parametrize("last_row_only, rows", [(False, 8), (True, 2)])
def test_probe_observes_head_input_rows_without_changing_output(last_row_only, rows):
    model = ToyModel(last_row_only)
    hidden = torch.ones(2, 4, 4)
    want = model(hidden)
    with observe_forward(model, hidden.device) as seen:
        assert torch.equal(model(hidden), want)
        assert torch.equal(model(hidden), want)
    assert [sample["lm_head_rows"] for sample in seen] == [rows, rows]
    assert all(sample["forward_wall_ms"] >= 0 and sample["lm_head_stream_ms"] is None for sample in seen)
    model(hidden)
    assert len(seen) == 2


def test_probe_restores_hooks_when_observed_forward_raises():
    model = ToyModel(False)
    device = torch.device("cpu")
    with pytest.raises(RuntimeError):
        with observe_forward(model, device) as seen:
            model(torch.ones(1, 2, 3))  # The projection requires four input features.
    assert model(torch.ones(1, 2, 4)).shape == (1, 2, 7)
    assert not seen


def test_paired_times_discard_warmup_and_use_each_trials_ttft():
    trials = [{"requests": [{"ttft_ms": 12.0}]}, {"requests": [{"ttft_ms": 15.0}]}]
    samples = [{"forward_wall_ms": value} for value in (100.0, 10.0, 7.0)]
    rows = _pair_observations(trials, samples)
    assert [(row["forward_wall_ms"], row["outside_forward_ms"]) for row in rows] == [(10.0, 2.0), (7.0, 8.0)]


def test_paired_times_reject_missing_forward_or_inconsistent_boundary():
    trials = [{"requests": [{"ttft_ms": 10.0}]}]
    warmup, forward = {"forward_wall_ms": 3.0}, {"forward_wall_ms": 11.0}
    with pytest.raises(RuntimeError, match="one forward per trial"):
        _pair_observations(trials, [warmup])
    with pytest.raises(RuntimeError, match="inside the instrumented TTFT"):
        _pair_observations(trials, [warmup, forward])


@pytest.mark.parametrize("shape", [(2, 4), (1, 1), (4,)])
def test_probe_rejects_workloads_that_cannot_use_its_single_forward_boundary(shape):
    with pytest.raises(ValueError, match="one prompt"):
        run_first_token_probe(None, None, torch.zeros(shape, dtype=torch.long))
