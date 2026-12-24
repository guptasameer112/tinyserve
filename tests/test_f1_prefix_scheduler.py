"""F1c scheduler accounting with cached and shared blocks; policy-only, run in Colab."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tinyserve.engine.scheduler import Scheduler
from tinyserve.paged_cache import ManagedPagedKVCache

BLOCK = 2


class Sim:
    """Drive a prefix-caching scheduler without a model, mirroring the engine's step order:
    schedule, commit lengths, register newly full blocks, then acknowledge."""
    def __init__(self, num_blocks, tokens, budget=16):
        embedding = torch.nn.Embedding(64, 4)
        config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, num_attention_heads=1,
                                 hidden_size=4, max_position_embeddings=32)
        model = SimpleNamespace(config=config, get_input_embeddings=lambda: embedding)
        self.tokens = tokens
        self.pool = ManagedPagedKVCache(model, num_blocks, BLOCK, prefix_caching=True)
        self.scheduler = Scheduler(self.pool, budget, lambda owner, limit: self.tokens[owner][:limit])

    def add(self, owner, prompt_tokens):
        self.scheduler.add_request(owner, prompt_tokens, len(self.tokens[owner]) - prompt_tokens)

    def step(self):
        plan = self.scheduler.schedule()
        if plan is None:
            return None
        owners = [item.request_id for item in plan.work for _ in range(item.end - item.start)]
        self.pool.commit(torch.tensor(owners, dtype=torch.int64))
        for item in plan.work:
            if item.end // BLOCK > item.start // BLOCK:
                self.pool.register_prefix(item.request_id, self.tokens[item.request_id][:item.end])
        self.scheduler.complete_step()
        return plan

    def drain(self, limit=80):
        for _ in range(limit):
            if self.step() is None:
                return
        pytest.fail("scheduler did not finish")


def rows(plan):
    return [(item.request_id, item.start, item.end, item.phase) for item in plan.work]


def assert_pool_is_whole(sim, num_blocks):
    pool = sim.pool
    assert all(state.status == "finished" for state in sim.scheduler.requests.values())
    assert not pool.block_tables and not pool.lengths
    assert pool.ref_counts == (0,) * num_blocks and pool.num_free_blocks == num_blocks
    assert all(block in pool.cached_blocks for block in range(num_blocks)
               if pool.prefix_index.contains_block(block))


def test_claiming_cached_hit_blocks_is_not_counted_as_free_capacity():
    """Hit blocks are cached (obtainable) until claimed. Counting them as spare capacity would
    admit a request whose reservation then fails with BlockPoolExhausted."""
    tokens = {0: [1, 2, 3, 4, 5], 1: [50, 51, 52, 53, 54, 55], 2: [1, 2, 3, 4, 9, 9, 9]}
    sim = Sim(5, tokens)
    pool, scheduler = sim.pool, sim.scheduler
    sim.add(0, 5)
    sim.add(1, 4)
    sim.step()  # request 0 finishes; its two full blocks stay cached, block 2 becomes empty
    assert scheduler.requests[0].status == "finished"
    assert pool.cached_blocks == (1, 0)

    sim.add(2, 7)
    plan = sim.step()  # request 1 takes the empty block; request 2 would need two more blocks
    assert rows(plan) == [(1, 4, 5, "decode")]
    assert scheduler.requests[2].status == "waiting" and 2 not in pool.block_tables
    assert pool.cached_blocks == (1, 0) and pool.prefix_index.match(tokens[2]) == (0, 1)
    assert scheduler.reused_tokens == 0

    assert rows(sim.step()) == [(1, 5, 6, "decode")]  # still deferred; request 1 then finishes
    assert scheduler.requests[1].status == "finished" and scheduler.requests[2].status == "waiting"

    plan = sim.step()  # capacity exists now: the hit is claimed and only the new rows run
    assert rows(plan) == [(2, 4, 7, "prefill")] and plan.preempted == ()
    assert scheduler.reused_tokens == 4
    assert_pool_is_whole(sim, 5)


def test_preempting_a_request_with_shared_blocks_frees_only_unshared_ones():
    tokens = {
        0: [20, 21, 22, 23, 24, 25, 26, 27],
        1: [1, 2, 3, 4, 7, 30, 31, 32],
        2: [1, 2, 3, 4, 8, 40, 41, 42],
    }
    sim = Sim(6, tokens)
    pool, scheduler = sim.pool, sim.scheduler
    sim.add(0, 2)
    sim.add(1, 5)
    sim.step()
    sim.add(2, 5)
    sim.step()  # request 2 claims blocks 1 and 2 from request 1, then adds one private block
    assert dict(pool.block_tables) == {0: (0, 4), 1: (1, 2, 3), 2: (1, 2, 5)}
    assert pool.ref_counts == (1, 2, 2, 1, 1, 1) and pool.num_free_blocks == 0
    assert dict(pool.lengths) == {0: 3, 1: 6, 2: 5} and scheduler.reused_tokens == 4

    # Request 1 needs a block and none is free. Preempting request 2 frees only its private block.
    plan = sim.step()
    assert plan.preempted == (2,)
    assert rows(plan) == [(0, 3, 4, "decode"), (1, 6, 7, "decode")]
    assert scheduler.requests[2].status == "preempted" and scheduler.requests[2].preemptions == 1
    assert dict(pool.block_tables) == {0: (0, 4), 1: (1, 2, 3, 5)}
    assert pool.ref_counts == (1, 1, 1, 1, 1, 1)  # the shared blocks survived, now owned by request 1 alone

    sim.drain()
    assert scheduler.requests[2].preemptions >= 1
    assert_pool_is_whole(sim, 6)
