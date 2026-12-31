"""F3: replay sees new token data and writes the correct fixed cache row."""
import pytest

from test_f2_backend import DEVICE, tiny_model, torch

from bench.cuda_graph_decode import PAIRS, measure_decode


@pytest.mark.parametrize("length", [8, 16])
def test_fixed_slot_cuda_graph_matches_public_eager(length):
    model = tiny_model(dtype=torch.float16)
    prompt = torch.arange(1, length + 1, device=DEVICE)
    result = measure_decode(model, prompt)
    first, second = result["parity"]
    assert first["input_token_id"] != second["input_token_id"]
    assert result["prompt_tokens"] == length
    assert result["visible_tokens"] == length + 1
    assert len(result["pairs"]) == PAIRS
    assert result["capture_ms"] > 0 and result["first_replay_ms"] > 0
