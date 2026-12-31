"""Check INT8 storage and its effect on one-block reference attention."""
import math

import pytest

torch = pytest.importorskip("torch")

from bench.int8_kv import compare_block_attention, quantize_vectors, run_block_trial


def test_independent_scales_and_zero_vector():
    source = torch.tensor([[[0, 0, 0], [127, -127, 5]],
                           [[254, -254, 10], [0, 0, 0]]], dtype=torch.float16)
    codes, scales = quantize_vectors(source)
    assert codes.dtype == torch.int8 and codes.shape == source.shape
    assert scales.dtype == torch.float32 and scales.shape == (2, 2, 1)
    assert codes.device == scales.device == source.device
    assert scales.squeeze(-1).tolist() == [[1.0, 1.0], [2.0, 1.0]]
    assert codes.tolist() == [[[0, 0, 0], [127, -127, 5]], [[127, -127, 5], [0, 0, 0]]]


def test_round_trip_error_bound_including_fp16_extremes():
    source = torch.tensor([[[1.0, 0.42, -0.73, -0.01], [65504, -769, 1638, -65504]],
                           [[2**-24, -2**-24, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
                          dtype=torch.float16)
    codes, scales = quantize_vectors(source)
    original = source.float()
    restored = codes.float() * scales
    max_abs = original.abs().amax(dim=-1, keepdim=True)
    fp32_slack = 2 * torch.finfo(torch.float32).eps * max_abs
    assert int(codes.min()) >= -127 and int(codes.max()) <= 127
    assert torch.isfinite(scales).all() and (scales > 0).all()
    assert ((restored - original).abs() <= scales / 2 + fp32_slack).all()
    assert torch.count_nonzero(restored[1, 0]) == 2
    assert torch.count_nonzero(restored[1, 1]) == 0


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_quantization_rejects_nonfinite_values(bad_value):
    with pytest.raises(ValueError, match="finite"):
        quantize_vectors(torch.full((1, 1, 1), bad_value, dtype=torch.float16))


def test_quantization_requires_nonempty_fp16_vectors():
    for invalid in (torch.empty(1, 1, 0, dtype=torch.float16),
                    torch.zeros(1, 1, 1, dtype=torch.float32),
                    torch.zeros(1, 1, dtype=torch.float16)):
        with pytest.raises(ValueError, match="nonempty FP16"):
            quantize_vectors(invalid)


def test_attention_preserves_grouping_and_visibility():
    query = torch.ones(1, 4, 2, dtype=torch.float16)
    key = torch.zeros(2, 2, 2, dtype=torch.float16)
    value = torch.tensor([[[127, -7], [254, -14]], [[65504, 65504], [65504, 65504]]],
                         dtype=torch.float16)
    mask = torch.tensor([[True, False]])
    reference, restored, _ = compare_block_attention(query, key, value, mask)
    expected = torch.tensor([[[127, -7], [127, -7], [254, -14], [254, -14]]],
                            dtype=torch.float32)
    assert torch.equal(reference, expected)
    assert torch.equal(restored, expected)


def test_trial_counts_scale_storage_and_reports_error():
    trial = run_block_trial(0)
    assert trial["kv_shape"] == [16, 4, 64]
    assert trial["query_shape"] == [1, 32, 64]
    assert trial["storage"] == {"fp16_kv_bytes": 16_384, "int8_kv_bytes": 8_192,
                                "scale_bytes": 512, "total_int8_bytes": 8_704}
    assert 0 <= trial["attention_rmse"] <= trial["attention_max_abs_error"]
    assert math.isfinite(trial["attention_max_abs_error"])
