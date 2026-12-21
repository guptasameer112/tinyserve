"""F1b cached-block states, tail-first eviction, no stale hits and the prefix-caching cache API."""
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from tinyserve.engine.block_manager import BlockAllocator, BlockPoolExhausted
from tinyserve.engine.prefix_allocator import PrefixBlockAllocator
from tinyserve.engine.prefix_index import PrefixIndex


def make(num_blocks=6, block_size=2):
    index = PrefixIndex(block_size)
    return PrefixBlockAllocator(num_blocks, index), index


def cached_chain():
    """Blocks 0 and 1 hold tokens [1,2,3,4], released and cached; block 2 is empty."""
    allocator, index = make()
    blocks = allocator.allocate(3)
    assert blocks == (0, 1, 2)
    assert index.register([1, 2, 3, 4], blocks) == 2
    allocator.release_many(blocks)
    return allocator, index


def test_released_indexed_blocks_are_cached_tail_first():
    allocator, index = cached_chain()
    assert allocator.cached_blocks == (1, 0)
    assert allocator.free_blocks == (2, 3, 4, 5, 1, 0)
    assert allocator.num_free_blocks == 6 and allocator.ref_counts == (0,) * 6
    assert index.match([1, 2, 3, 4, 9]) == (0, 1)


def test_cached_block_is_revived_by_retain_without_recomputation():
    allocator, _ = cached_chain()
    allocator.retain(0)
    assert allocator.cached_blocks == (1,) and allocator.ref_counts[0] == 1
    allocator.retain(0)
    assert allocator.ref_counts[0] == 2
    with pytest.raises(ValueError):
        allocator.retain(5)  # empty, not live
    allocator.release(0)
    allocator.release(0)
    assert allocator.cached_blocks == (1, 0)


def test_allocation_uses_empty_blocks_first_then_evicts_oldest_cached():
    allocator, index = cached_chain()
    assert allocator.allocate(5) == (2, 3, 4, 5, 1)
    assert not index.contains_block(1) and index.contains_block(0)
    assert index.match([1, 2, 3, 4, 9]) == (0,)  # the chain's start survives
    assert allocator.cached_blocks == (0,)


def test_exhaustion_is_atomic_and_never_evicts_live_blocks():
    allocator, index = make(num_blocks=3)
    live = allocator.allocate(2)
    index.register([1, 2, 3, 4], live)
    before = (allocator.ref_counts, allocator.free_blocks, allocator.cached_blocks)
    with pytest.raises(BlockPoolExhausted):
        allocator.allocate(2)
    assert (allocator.ref_counts, allocator.free_blocks, allocator.cached_blocks) == before
    assert index.contains_block(0) and index.contains_block(1)


def test_default_allocator_release_many_keeps_in_order_release():
    allocator = BlockAllocator(4)
    blocks = allocator.allocate(3)
    allocator.release_many(blocks)
    assert allocator.free_blocks == (2, 1, 0, 3)


def check_partition(allocator, index, active, pool):
    cached = set(allocator.cached_blocks)
    empty = set(allocator.free_blocks) - cached
    refs = Counter(block for _, table in active.values() for block in table)
    live = {block for block in range(pool) if allocator.ref_counts[block] > 0}
    assert len(allocator.free_blocks) == len(cached | empty)
    assert not (cached & empty) and not (cached & live) and not (empty & live)
    assert cached | empty | live == set(range(pool))
    assert live == set(refs)
    assert all(allocator.ref_counts[block] == refs[block] for block in range(pool))
    assert all(index.contains_block(block) for block in cached)
    assert not any(index.contains_block(block) for block in empty)
    assert all(not index.contains_block(block) or block in cached or block in live
               for block in range(pool))
    assert allocator.num_free_blocks == pool - len(live)


@pytest.mark.parametrize("seed", range(8))
def test_randomized_trace_never_serves_a_stale_block(seed):
    rng = random.Random(seed)
    block_size, pool = 2, 8
    allocator, index = make(pool, block_size)
    storage = {}  # physical block -> the token prefix its K/V was computed from
    active, next_id = {}, 0
    for _ in range(400):
        if active and rng.random() < 0.4:
            allocator.release_many(active.pop(rng.choice(sorted(active)))[1])
        else:
            prompt = [rng.randrange(2) for _ in range(rng.randrange(1, 4 * block_size + 1))]
            hit = index.match(prompt)
            for i, block in enumerate(hit):
                assert storage[block] == tuple(prompt[:(i + 1) * block_size])
            need = -(-len(prompt) // block_size) - len(hit)  # at least one: the final token
            for block in hit:
                allocator.retain(block)
            if need > allocator.num_free_blocks:
                allocator.release_many(hit)
                continue
            new = allocator.allocate(need)
            for i, block in enumerate(new, start=len(hit)):
                storage[block] = tuple(prompt[:min((i + 1) * block_size, len(prompt))])
            table = tuple(hit) + new
            index.register(prompt, table)
            active[next_id] = (prompt, table)
            next_id += 1
        check_partition(allocator, index, active, pool)


def stub_pool(num_blocks=4, block_size=2, prefix_caching=True):
    torch = pytest.importorskip("torch")
    from tinyserve.paged_cache import ManagedPagedKVCache

    class StubModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(32, 16)
            self.config = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=1,
                                          num_attention_heads=2, hidden_size=16,
                                          max_position_embeddings=32)
            self.eval()

        def get_input_embeddings(self):
            return self.embedding

    return ManagedPagedKVCache(StubModel(), num_blocks, block_size, prefix_caching=prefix_caching)


def commit(pool, request_id, tokens):
    import torch
    pool.commit(torch.full((tokens,), request_id, dtype=torch.int64))


def test_prefix_lifecycle_reuse_growth_sharing_and_eviction():
    pool = stub_pool()
    first = [1, 2, 3, 4, 5, 6, 7]
    assert pool.admit_with_prefix(0, first) == 0
    assert pool.reserve(0, 7) == (0, 1, 2, 3)
    commit(pool, 0, 7)
    assert pool.register_prefix(0, first) == 3
    pool.release_request(0)
    assert pool.cached_blocks == (2, 1, 0) and pool.num_free_blocks == 4

    second = [1, 2, 3, 4, 9, 9, 9]
    assert pool.admit_with_prefix(1, second) == 4  # two full blocks reused
    assert pool.block_tables[1] == (0, 1) and pool.lengths[1] == 4
    assert pool.cached_blocks == (2,) and pool.ref_counts[:2] == (1, 1)
    assert pool.reserve(1, 7) == (0, 1, 3, 2)  # claimed blocks were not evicted; block 2 was
    assert not pool.prefix_index.contains_block(2) and pool.prefix_index.contains_block(0)
    assert pool.num_free_blocks == 0

    assert pool.admit_with_prefix(2, [1, 2, 3, 4, 8]) == 4  # a shared prefix
    assert pool.ref_counts[:2] == (2, 2)
    pool.release_request(1)
    assert pool.ref_counts[:2] == (1, 1) and pool.cached_blocks == ()
    pool.release_request(2)
    assert pool.cached_blocks == (1, 0) and pool.num_free_blocks == 4
    assert pool.ref_counts == (0,) * 4


def test_only_committed_full_blocks_are_indexed():
    pool = stub_pool()
    tokens = [1, 2, 3, 4, 5, 6, 7]
    pool.admit_with_prefix(0, tokens)
    pool.reserve(0, 7)
    commit(pool, 0, 3)
    assert pool.register_prefix(0, tokens) == 1  # tokens 0-1 fill one full block; token 2 is in a partial one
    assert len(pool.prefix_index) == 1


def test_prefix_methods_are_rejected_when_disabled():
    pool = stub_pool(prefix_caching=False)
    assert not pool.prefix_caching
    with pytest.raises(ValueError):
        pool.admit_with_prefix(0, [1, 2, 3])
    with pytest.raises(ValueError):
        pool.register_prefix(0, [1, 2, 3])
    with pytest.raises(ValueError):
        pool.cached_blocks
    pool.reserve(0, 2)
    pool.reset(0)  # the D3 behavior is unchanged
    assert pool.lengths[0] == 0


def test_reset_is_rejected_with_prefix_caching():
    pool = stub_pool()
    pool.admit_with_prefix(0, [1, 2, 3])
    pool.reserve(0, 3)
    state = (dict(pool.block_tables), dict(pool.lengths), pool.ref_counts)
    with pytest.raises(ValueError):
        pool.reset(0)
    assert (dict(pool.block_tables), dict(pool.lengths), pool.ref_counts) == state


@pytest.mark.parametrize("request_id", [-1, True, 1.5, "0", None])
def test_invalid_admission_ids_do_not_mutate(request_id):
    pool = stub_pool()
    with pytest.raises(ValueError):
        pool.admit_with_prefix(request_id, [1, 2, 3])
    assert dict(pool.block_tables) == {} and pool.num_free_blocks == 4


def test_invalid_prefix_calls_do_not_mutate():
    pool = stub_pool()
    pool.admit_with_prefix(0, [1, 2, 3, 4, 5])
    pool.reserve(0, 5)
    commit(pool, 0, 5)
    with pytest.raises(ValueError):
        pool.admit_with_prefix(0, [1, 2, 3])        # already admitted
    with pytest.raises(ValueError):
        pool.register_prefix(7, [1, 2, 3, 4, 5])    # unknown request
    with pytest.raises(ValueError):
        pool.register_prefix(0, [1, 2])             # does not cover the committed prefix
    with pytest.raises(ValueError):
        pool.admit_with_prefix(1, [1, -2, 3])       # invalid tokens
    assert len(pool.prefix_index) == 0 and set(pool.block_tables) == {0}
