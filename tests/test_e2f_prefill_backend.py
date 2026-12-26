"""E2f: validate opt-in SDPA dispatch and parity on a mixed paged trace."""
import pytest

from test_f2_backend import TRACE, committed_kv, engine_for, forward, spy_kernel, tiny_model, torch
from tinyserve import paged_cache


def test_sdpa_prefill_options():
    model = tiny_model(dtype=torch.float16)
    assert engine_for(model, 4).cache.prefill_backend == "reference"
    with pytest.raises(ValueError, match="prefill_backend"):
        engine_for(model, 4, prefill_backend="unknown")
    with pytest.raises(ValueError, match="hoist_validation"):
        engine_for(model, 4, prefill_backend="sdpa")
    with pytest.raises(ValueError, match="CUDA float16"):
        engine_for(tiny_model(), 4, hoist_validation=True, prefill_backend="sdpa")
    with pytest.raises(ValueError, match="CUDA float16"):
        engine_for(tiny_model("cpu", torch.float16), 4, hoist_validation=True, prefill_backend="sdpa")


@pytest.mark.parametrize("decode_backend", ["gather", "triton"])
def test_sdpa_prefill_preserves_chunk_masks_and_decode_routing(monkeypatch, decode_backend):
    model = tiny_model(dtype=torch.float16)
    options = dict(hoist_validation=True, attention_backend=decode_backend)
    reference = engine_for(model, 16, **options).cache
    candidate = engine_for(model, 16, prefill_backend="sdpa", **options).cache
    assert candidate.prefill_backend == "sdpa"
    decode_calls = spy_kernel(monkeypatch)
    prefill_calls = []
    original = paged_cache.gathered_sdpa

    def spy(query, key, value, mask):
        prefill_calls.append((query.shape[0], key.shape[0]))
        return original(query, key, value, mask)

    monkeypatch.setattr(paged_cache, "gathered_sdpa", spy)
    expected_prefill = [[(5, 5), (3, 3)] * 2, [(4, 4)] * 2, [(2, 6)] * 2, []]
    expected_decode = [[], [2, 2], [2, 2], [3, 3]] if decode_backend == "triton" else [[]] * 4
    for rows, prefill, decode in zip(TRACE, expected_prefill, expected_decode):
        prefill_calls.clear()
        expected = forward(model, reference, rows)
        assert not prefill_calls
        decode_calls.clear()
        actual = forward(model, candidate, rows)
        assert prefill_calls == prefill
        assert decode_calls == decode
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        assert dict(candidate.lengths) == dict(reference.lengths)

    candidate_kv = committed_kv(candidate)
    for request_id, expected in committed_kv(reference).items():
        for actual, tensor in zip(candidate_kv[request_id], expected):
            torch.testing.assert_close(actual, tensor, atol=0.02, rtol=0.02)
