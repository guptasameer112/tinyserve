"""F4 ablation tables: exact arithmetic on made-up archives, then a structure check on the real ones."""
import pytest

from bench import ablation


def a3(weight_bytes=2e9, bandwidth_gb=200.0, hf_step=25.0, context=128):
    return {"data": {"inputs_from": {"weight_bytes": weight_bytes, "measured_bandwidth_gb_s": bandwidth_gb},
                     "batch_sweep": [{"batch": 1, "prompt_len": context, "step_ms": {"median": hf_step}}]}}


def f2d(requests=1, context=128, steps=(40.0, 30.0, 20.0)):
    names = ("baseline", "hoisted", "kernel")
    return {"data": {"fp16_cases": [{
        "requests": requests, "prompt_tokens": [context] * requests,
        "mean_step_ms": {name: {"median": ms} for name, ms in zip(names, steps)},
    }]}}


def test_weight_floor_and_step_metrics_are_exact():
    # 2 GB at 200 GB/s takes exactly 10 ms to stream once.
    assert ablation.weight_floor_ms(2e9, 200e9) == pytest.approx(10.0)
    metrics = ablation.step_metrics(20.0, 2e9, 200e9)
    assert metrics["steps_per_s"] == pytest.approx(50.0)
    assert metrics["mbu"] == pytest.approx(0.5)
    assert metrics["excess_over_weight_floor_ms"] == pytest.approx(10.0)
    assert ablation.step_metrics(10.0, 2e9, 200e9)["mbu"] == pytest.approx(1.0)  # exactly at the floor


@pytest.mark.parametrize("step_ms", [0, -1.0])
def test_step_metrics_reject_nonpositive_times(step_ms):
    with pytest.raises(ValueError):
        ablation.step_metrics(step_ms, 2e9, 200e9)


def test_hardware_constants_convert_gb_per_s_to_bytes_per_s():
    assert ablation.hardware_constants(a3()) == (2e9, 200e9)


def test_decode_table_computes_mbu_ratios_and_hf_reference():
    table = ablation.decode_step_table(f2d(), a3(hf_step=25.0))
    assert table["weight_floor_ms"] == pytest.approx(10.0)
    row = table["rows"][0]
    assert [row["variants"][name]["mbu"] for name in ("baseline", "hoisted", "kernel")] == pytest.approx(
        [0.25, 1 / 3, 0.5])
    assert row["variants"]["kernel"]["excess_over_weight_floor_ms"] == pytest.approx(10.0)
    assert row["hf_a3_step_ms"] == 25.0 and row["hf_a3_mbu"] == pytest.approx(0.4)
    assert row["kernel_step_over_hf_a3_step"] == pytest.approx(0.8)
    assert row["baseline_over_kernel_step"] == pytest.approx(2.0)


def test_decode_table_leaves_hf_blank_when_a3_has_no_matching_workload():
    row = ablation.decode_step_table(f2d(context=512), a3(context=128))["rows"][0]
    assert row["hf_a3_step_ms"] is None and row["hf_a3_mbu"] is None
    assert row["kernel_step_over_hf_a3_step"] is None


def test_missing_archive_fields_are_named():
    with pytest.raises(ValueError, match="fp16_cases"):
        ablation.decode_step_table({"data": {}}, a3())
    with pytest.raises(ValueError, match="inputs_from"):
        ablation.hardware_constants({"data": {}})


def test_fit_line_recovers_a_known_line_and_rejects_degenerate_input():
    fit = ablation.fit_line([(0, 5.0), (10, 25.0), (20, 45.0)])
    assert fit["intercept"] == pytest.approx(5.0) and fit["slope"] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        ablation.fit_line([(3, 1.0), (3, 2.0)])
    with pytest.raises(ValueError):
        ablation.fit_line([(3, 1.0)])


def test_decode_markdown_has_one_line_per_variant_and_the_floor_in_its_header():
    text = ablation.decode_markdown(ablation.decode_step_table(f2d(), a3())).splitlines()
    assert "10.0 ms floor" in text[0] and len(text) == 2 + 3
    assert text[-1].startswith("| 1 | 128 | kernel | 20.0 | 50% |") and text[-1].endswith("| 25.0 |")
    assert text[2].endswith("|  |")  # the HF reference appears once, on the kernel row


def test_real_archives_build_complete_consistent_tables():
    result = ablation.build()
    assert set(result["sources"]) == set(ablation.SOURCES)
    decode = result["decode_steps"]
    assert 9.0 < decode["weight_floor_ms"] < 9.3  # 2.2 GB at 241 GB/s
    assert len(decode["rows"]) == 5
    for row in decode["rows"]:
        assert 0 < row["variants"]["kernel"]["mbu"] < 1
        assert row["variants"]["kernel"]["step_ms"] < row["variants"]["baseline"]["step_ms"]
    first = next(row for row in decode["rows"] if (row["requests"], row["context"]) == (1, 128))
    assert 0.27 < first["variants"]["kernel"]["mbu"] < 0.31 and first["hf_a3_step_ms"] is not None

    ladder = result["end_to_end"]
    assert len(ladder) == 5
    assert all(set(row["e2b_budget_128"]) == {"default", "hoisted", "kernel"} for row in ladder)
    matched = [row for row in ladder if "e2c_kernel_by_budget" in row]
    assert matched and all(set(row["e2c_kernel_by_budget"]) == {"128", "512", "1024"} for row in matched)

    prefix = result["prefix_cache"]
    assert len(prefix) == 3 and all(row["later_request_rows_on"] < row["later_request_rows_off"] for row in prefix)
    cost = result["prefill_step_cost"]
    assert len(cost["points"]) >= 5 and cost["fit"]["slope"] > 0 and cost["fit"]["intercept"] > 0
    assert [point["rows"] for point in cost["points"]] == sorted(point["rows"] for point in cost["points"])
