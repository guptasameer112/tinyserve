"""Compare the experimental INT8-V specialization with an independent paged oracle."""
import pytest

from test_f2_paged_decode import DEVICE, oracle, torch

from bench.int8_kv import _bytes
from bench.int8_paged_decode import pack_values
from tinyserve.kernels.paged_decode import _launch_paged_decode


@pytest.mark.parametrize("seed", [14, 27, 42])
def test_int8_v_matches_oracle_with_scrambled_and_shared_blocks(seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    params = {"device": DEVICE, "dtype": torch.float16, "generator": generator}
    keys = torch.randn((6, 16, 4, 64), **params)
    values = torch.randn(keys.shape, **params)
    query = torch.randn((3, 32, 64), **params)
    tables = torch.tensor([[4, 1, -1], [4, -1, -1], [3, -1, -1]], device=DEVICE, dtype=torch.int32)
    lengths = torch.tensor([19, 16, 1], device=DEVICE, dtype=torch.int32)
    codes, scales = pack_values(values)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float32
    assert codes.shape == keys.shape and codes.stride() == keys.stride()
    assert scales.shape == (*keys.shape[:-1], 1) and scales.is_contiguous()
    assert _bytes(keys, codes, scales) / _bytes(keys, values) == 0.765625

    for block, first_invalid_slot in [(0, 0), (1, 3), (2, 0), (3, 1), (5, 0)]:
        keys[block, first_invalid_slot:] = float("nan")
        scales[block, first_invalid_slot:] = float("nan")

    actual = torch.empty_like(query)
    _launch_paged_decode(actual, query, keys, codes, tables, lengths, scales)
    restored = (codes.float() * scales).half()
    expected = oracle(query, keys, restored, tables, lengths)
    assert torch.isfinite(actual).all(), "a poisoned slot leaked into the output"
    torch.testing.assert_close(actual.double().cpu(), expected, atol=2e-3, rtol=2e-3)

    # With just one visible value, no other position or query head can change the result.
    torch.testing.assert_close(actual[-1], restored[3, 0].repeat_interleave(8, dim=0), atol=0, rtol=0)
