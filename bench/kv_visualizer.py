"""G3: record a deterministic KV ownership trace without running attention."""
from dataclasses import asdict
from types import SimpleNamespace

import torch

from tinyserve.engine.scheduler import Scheduler
from tinyserve.paged_cache import ManagedPagedKVCache


def _snapshot(label, scheduler, plan=None):
    cache = scheduler.cache
    requests = []
    owners = [[] for _ in range(cache.num_blocks)]
    for owner, request in scheduler.requests.items():
        table = list(cache.block_tables.get(owner, ()))
        for block in table:
            owners[block].append(owner)
        requests.append({
            "id": owner, "status": request.status, "table": table,
            "committed": cache.lengths.get(owner, 0),
            "capacity": len(table) * cache.block_size,
        })

    cached = set(cache.cached_blocks)
    blocks = []
    for block, count in enumerate(cache.ref_counts):
        if count > 1:
            state = "shared"
        elif count == 1:
            state = "live"
        elif block in cached:
            state = "cached"
        else:
            state = "empty"
        blocks.append({
            "state": state, "owners": owners[block], "refs": count,
            "indexed": cache.prefix_index.contains_block(block),
        })
    return {
        "label": label, "requests": requests, "blocks": blocks,
        "allocation_order": list(cache.free_blocks), "reused_tokens": scheduler.reused_tokens,
        "work": [] if plan is None else [asdict(item) for item in plan.work],
    }


def run_kv_trace():
    """Use the real allocator/scheduler; stand in for model writes with metadata commits."""
    block_size = 2
    num_blocks = 4
    embedding = torch.nn.Embedding(32, 4, device="cpu")
    config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, num_attention_heads=1,
                             hidden_size=4, max_position_embeddings=16)
    model = SimpleNamespace(config=config, get_input_embeddings=lambda: embedding)
    cache = ManagedPagedKVCache(model, num_blocks, block_size, prefix_caching=True)
    inputs = [[1, 2, 3, 4, 5], [1, 2, 8], [10, 11, 12, 13, 14, 15, 16]]
    scheduler = Scheduler(cache, max_batch_tokens=8, prefix_tokens=lambda owner, limit: inputs[owner][:limit])
    snapshots = [_snapshot("Initial pool", scheduler)]

    def step(label, show_commit=False):
        plan = scheduler.schedule()
        if plan is None:
            raise RuntimeError(f"no work scheduled for {label}")
        snapshots.append(_snapshot(label + ": schedule", scheduler, plan))
        owners = [item.request_id for item in plan.work for _ in range(item.end - item.start)]
        cache.commit(torch.tensor(owners, dtype=torch.int64, device=embedding.weight.device))
        for item in plan.work:
            if item.end // block_size > item.start // block_size:
                cache.register_prefix(item.request_id, inputs[item.request_id][:item.end])
        if show_commit:
            snapshots.append(_snapshot(label + ": commit", scheduler, plan))
        scheduler.complete_step()
        snapshots.append(_snapshot(label + ": complete", scheduler, plan))

    scheduler.add_request(0, prompt_tokens=3, decode_steps=2)
    step("A prefill")
    scheduler.add_request(1, prompt_tokens=3)
    step("A decode, B shares", show_commit=True)
    step("A grows and finishes")
    scheduler.add_request(2, prompt_tokens=7)
    step("C needs four blocks")
    return {"block_size": block_size, "num_blocks": num_blocks, "input_token_ids": inputs,
            "snapshots": snapshots}


def render_kv_trace(trace):
    """Put logical tables and physical states in the same Markdown timeline."""
    names = ("A", "B", "C")
    headers = ["Checkpoint", *names, *("Block %d" % block for block in range(trace["num_blocks"])),
               "Allocation order"]
    rows = [headers, ["---"] * len(headers)]
    for snapshot in trace["snapshots"]:
        logical = ["Not arrived"] * len(names)
        for request in snapshot["requests"]:
            logical[request["id"]] = (
                f'`{request["table"]}` ({request["committed"]}/{request["capacity"]})'
                if request["table"] else request["status"]
            )
        physical = []
        for block in snapshot["blocks"]:
            owners = ", ".join(names[owner] for owner in block["owners"])
            detail = f"{owners}; {block['refs']} refs" if owners else "0 refs"
            physical.append(f"**{block['state']}** ({detail})")
        rows.append([snapshot["label"], *logical, *physical, f'`{snapshot["allocation_order"]}`'])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)
