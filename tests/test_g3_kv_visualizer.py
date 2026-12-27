"""G3: check the recorded ownership, visibility, and allocation transitions."""
import pytest

pytest.importorskip("torch")

from bench.kv_visualizer import render_kv_trace, run_kv_trace


def test_snapshot_ownership_and_capacity():
    trace = run_kv_trace()
    for snapshot in trace["snapshots"]:
        for request in snapshot["requests"]:
            table = request["table"]
            assert len(table) == len(set(table))
            assert set(table) <= set(range(trace["num_blocks"]))
            assert 0 <= request["committed"] <= request["capacity"] == len(table) * trace["block_size"]
        assert len(snapshot["blocks"]) == trace["num_blocks"]
        obtainable = set()
        for block, record in enumerate(snapshot["blocks"]):
            owners = [request for request in snapshot["requests"] if block in request["table"]]
            assert record["owners"] == [request["id"] for request in owners]
            assert record["refs"] == len(owners)
            if owners:
                assert record["state"] == ("live" if len(owners) == 1 else "shared")
                if record["indexed"]:
                    for request in owners:
                        end = (request["table"].index(block) + 1) * trace["block_size"]
                        assert end <= request["committed"]
            else:
                obtainable.add(block)
                assert record["state"] == ("cached" if record["indexed"] else "empty")
        assert set(snapshot["allocation_order"]) == obtainable
        assert len(snapshot["allocation_order"]) == len(obtainable)


def test_growth_sharing_release_and_eviction_are_visible():
    trace = run_kv_trace()
    snapshots = {row["label"]: row for row in trace["snapshots"]}
    assert len(snapshots) == len(trace["snapshots"]) == 10
    first = snapshots["A prefill: schedule"]["requests"][0]
    assert first["table"] == [0, 1] and first["committed"] == 0 and first["capacity"] == 4
    assert snapshots["A prefill: complete"]["requests"][0]["committed"] == 3
    reserve = snapshots["A decode, B shares: schedule"]
    assert reserve["blocks"][0] == {"state": "shared", "owners": [0, 1], "refs": 2, "indexed": True}
    assert reserve["requests"][1] == {"id": 1, "status": "running", "table": [0, 2],
                                      "committed": 2, "capacity": 4}
    assert reserve["reused_tokens"] == 2
    assert reserve["work"][1] == {"request_id": 1, "start": 2, "end": 3, "phase": "prefill"}
    assert snapshots["A decode, B shares: commit"]["requests"][1]["committed"] == 3
    released = snapshots["A decode, B shares: complete"]
    assert released["blocks"][0] == {"state": "live", "owners": [0], "refs": 1, "indexed": True}
    assert released["blocks"][2] == {"state": "empty", "owners": [], "refs": 0, "indexed": False}
    grown = snapshots["A grows and finishes: schedule"]["requests"][0]
    assert grown["table"] == [0, 1, 2] and grown["committed"] == 4 and grown["capacity"] == 6
    available = snapshots["A grows and finishes: complete"]
    assert [block["state"] for block in available["blocks"]] == ["cached", "cached", "empty", "empty"]
    assert available["allocation_order"] == [2, 3, 1, 0]
    claimed = snapshots["C needs four blocks: schedule"]
    assert claimed["requests"][2]["table"] == [2, 3, 1, 0] and claimed["requests"][2]["committed"] == 0
    assert claimed["reused_tokens"] == 2 and not claimed["allocation_order"]
    assert all(block["owners"] == [2] and not block["indexed"] for block in claimed["blocks"])
    finished = snapshots["C needs four blocks: complete"]
    assert all(request["status"] == "finished" for request in finished["requests"])
    assert len(finished["allocation_order"]) == 4


def test_timeline_puts_logical_and_physical_views_in_the_same_row():
    trace = run_kv_trace()
    lines = render_kv_trace(trace).splitlines()
    assert len(lines) == len(trace["snapshots"]) + 2
    assert all(line.count("|") == 10 for line in lines)
    assert "| A | B | C | Block 0 |" in lines[0]
    assert "| `[0, 2]` (2/4) | Not arrived | **shared** (A, B; 2 refs) |" in lines[5]
