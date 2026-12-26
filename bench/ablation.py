"""F4: consolidate archived results into ablation and MBU tables. Pure data: no GPU, model or timing."""
import json
from pathlib import Path

from tinyserve.roofline import model_bandwidth_utilization

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = ("A3_hf_baseline", "F2d_kernel_backend", "E2b_engine_vs_hf_backends", "E2c_prefill_budget",
           "F1d_prefix_cache_timing")


def load(name, results_dir=None):
    path = Path(results_dir or RESULTS) / (name + ".json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _scalar(value):
    return value[0] if isinstance(value, list) else value


def _need(mapping, *keys):
    """Index nested mappings, naming the missing key instead of raising a bare KeyError."""
    for key in keys:
        if not isinstance(mapping, (dict, list)) or (isinstance(mapping, dict) and key not in mapping):
            raise ValueError("archived result is missing %r" % (key,))
        mapping = mapping[key]
    return mapping


def hardware_constants(a3):
    """Weight bytes and measured bandwidth (bytes/s), as recorded by A2 and carried into A3."""
    inputs = _need(a3, "data", "inputs_from")
    return float(inputs["weight_bytes"]), float(inputs["measured_bandwidth_gb_s"]) * 1e9


def weight_floor_ms(weight_bytes, bandwidth):
    """Time to stream every weight once at the measured bandwidth. A decode step cannot beat it."""
    return weight_bytes / bandwidth * 1e3


def step_metrics(step_ms, weight_bytes, bandwidth):
    if not step_ms > 0:
        raise ValueError("step_ms must be positive")
    floor = weight_floor_ms(weight_bytes, bandwidth)
    steps_per_s = 1e3 / step_ms
    return {"step_ms": step_ms, "steps_per_s": steps_per_s,
            "mbu": model_bandwidth_utilization(steps_per_s, weight_bytes, bandwidth),
            "excess_over_weight_floor_ms": step_ms - floor}


def decode_step_table(f2d, a3):
    """Pure-decode step time for baseline, hoisted and kernel, with MBU and HF's A3 step as reference."""
    weight_bytes, bandwidth = hardware_constants(a3)
    hf_steps = {(entry["batch"], entry["prompt_len"]): entry["step_ms"]["median"]
                for entry in _need(a3, "data", "batch_sweep")}
    rows = []
    for case in _need(f2d, "data", "fp16_cases"):
        requests, context = case["requests"], _scalar(case["prompt_tokens"])
        variants = {name: step_metrics(case["mean_step_ms"][name]["median"], weight_bytes, bandwidth)
                    for name in ("baseline", "hoisted", "kernel")}
        hf_ms = hf_steps.get((requests, context))
        rows.append({
            "requests": requests, "context": context, "variants": variants,
            "hf_a3_step_ms": hf_ms,
            "hf_a3_mbu": step_metrics(hf_ms, weight_bytes, bandwidth)["mbu"] if hf_ms else None,
            "kernel_step_over_hf_a3_step": variants["kernel"]["step_ms"] / hf_ms if hf_ms else None,
            "baseline_over_kernel_step": variants["baseline"]["step_ms"] / variants["kernel"]["step_ms"],
        })
    return {"weight_bytes": weight_bytes, "bandwidth_bytes_per_s": bandwidth,
            "weight_floor_ms": weight_floor_ms(weight_bytes, bandwidth), "rows": rows}


def _e2_metrics(case):
    ts, hf = case["summaries"]["tinyserve"], case["summaries"]["hf"]
    return {"tinyserve_tokens_per_s": ts["output_tokens_per_s"]["median"],
            "hf_tokens_per_s": hf["output_tokens_per_s"]["median"],
            "hf_over_tinyserve_time": case["hf_over_tinyserve_total_time"]["median"],
            "tinyserve_ttft_ms": ts["ttft_ms"]["median"], "hf_ttft_ms": hf["ttft_ms"]["median"],
            "tokens_equal_to_hf": case["token_ids_equal_in_all_trials"]}


def end_to_end_table(e2b, e2c):
    """E2b's default, hoisted and kernel runs at budget 128, and E2c's larger budgets, per workload.

    The two experiments ran in different sessions. Compare within a source, not across them.
    """
    e2c_specs = [tuple(spec) for spec in _need(e2c, "data", "specs")]
    sweep = _need(e2c, "data", "fp16_sweep")
    rows = []
    for index, case in enumerate(_need(e2b, "data", "fp16_cases", "default")):
        requests, prompt = case["batch"], _scalar(case["prompt_tokens"])
        row = {"requests": requests, "prompt_tokens": prompt,
               "e2b_budget_128": {name: _e2_metrics(e2b["data"]["fp16_cases"][name][index])
                                  for name in ("default", "hoisted", "kernel")}}
        if (requests, prompt) in e2c_specs:
            position = e2c_specs.index((requests, prompt))
            row["e2c_kernel_by_budget"] = {budget: _e2_metrics(results[position])
                                           for budget, results in sweep.items()}
        rows.append(row)
    return rows


def prefix_table(f1d):
    rows = []
    for case in _need(f1d, "data", "fp16_cases"):
        off, on = case["summaries"]["off"], case["summaries"]["on"]
        rows.append({
            "shared_prefix_tokens": case["common_prefix_tokens"],
            "later_request_rows_off": case["forward_rows_by_request_off"][1],
            "later_request_rows_on": case["forward_rows_by_request_on"][1],
            "later_ttft_ms_off": off["later_request_ttft_ms"]["median"],
            "later_ttft_ms_on": on["later_request_ttft_ms"]["median"],
            "later_total_ms_off": off["later_request_total_ms"]["median"],
            "later_total_ms_on": on["later_request_total_ms"]["median"],
            "off_over_on_later_total_time_median": case["off_over_on_later_total_time"]["median"],
            "tokens_equal": case["token_ids_equal_in_all_trials"],
        })
    return rows


def fit_line(points):
    """Least-squares y = intercept + slope * x over (x, y) points."""
    if len(points) < 2 or len({x for x, _ in points}) < 2:
        raise ValueError("need at least two distinct x values to fit a line")
    n = len(points)
    mean_x, mean_y = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sum((x - mean_x) ** 2 for x, _ in points)
    return {"intercept": mean_y - slope * mean_x, "slope": slope}


def prefill_step_cost(e2c):
    """TTFT of runs whose whole prompt fits one forward, against the rows in that forward."""
    sweep = _need(e2c, "data", "fp16_sweep")
    points = []
    for budget, results in sweep.items():
        for case in results:
            rows = case["batch"] * _scalar(case["prompt_tokens"])
            if rows <= int(budget):
                points.append({"rows": rows, "budget": int(budget), "requests": case["batch"],
                               "prompt_tokens": _scalar(case["prompt_tokens"]),
                               "tinyserve_ttft_ms": case["summaries"]["tinyserve"]["ttft_ms"]["median"],
                               "hf_ttft_ms": case["summaries"]["hf"]["ttft_ms"]["median"]})
    points.sort(key=lambda point: (point["rows"], point["budget"]))
    return {"points": points,
            "fit": fit_line([(point["rows"], point["tinyserve_ttft_ms"]) for point in points])}


def build(results_dir=None):
    loaded = {name: load(name, results_dir) for name in SOURCES}
    a3, f2d, e2b, e2c, f1d = (loaded[name] for name in SOURCES)
    return {
        "sources": {name: {"timestamp_utc": result["timestamp_utc"], "git_sha": result["env"]["git_sha"]}
                    for name, result in loaded.items()},
        "decode_steps": decode_step_table(f2d, a3),
        "end_to_end": end_to_end_table(e2b, e2c),
        "prefill_step_cost": prefill_step_cost(e2c),
        "prefix_cache": prefix_table(f1d),
    }


def decode_markdown(table):
    lines = ["| Requests | Context | Variant | Step ms | MBU | Excess over %.1f ms floor | HF (A3) step ms |"
             % table["weight_floor_ms"], "|---|---|---|---|---|---|---|"]
    for row in table["rows"]:
        for name, metrics in row["variants"].items():
            hf = ("%.1f" % row["hf_a3_step_ms"]) if row["hf_a3_step_ms"] and name == "kernel" else ""
            lines.append("| %d | %d | %s | %.1f | %.0f%% | %.1f ms | %s |" % (
                row["requests"], row["context"], name, metrics["step_ms"], 100 * metrics["mbu"],
                metrics["excess_over_weight_floor_ms"], hf))
    return "\n".join(lines)
