"""F2a: Triton decode attention equals an independent oracle on random paged layouts; run only in Colab."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from tinyserve.kernels.paged_decode import paged_decode_attention

DEVICE = "cuda"


def oracle(query, key_pool, value_pool, tables, lengths):
    """float64 attention by explicit loops: gather each request's K/V by hand, one query head at a time."""
    rows, query_heads, head_dim = query.shape
    block_size, kv_heads = key_pool.shape[1], key_pool.shape[2]
    group = query_heads // kv_heads
    out = torch.empty(rows, query_heads, head_dim, dtype=torch.float64)
    for row in range(rows):
        length = int(lengths[row])
        positions = torch.arange(length)
        blocks = tables[row].cpu()[positions // block_size].long().to(key_pool.device)
        slots = (positions % block_size).to(key_pool.device)
        for head in range(query_heads):
            keys = key_pool[blocks, slots, head // group].double().cpu()
            values = value_pool[blocks, slots, head // group].double().cpu()
            scores = keys @ query[row, head].double().cpu() / head_dim ** 0.5
            out[row, head] = torch.softmax(scores, dim=0) @ values
    return out


def random_layout(seed, dtype, block_size=None, head_dim=None, kv_heads=None, group=None, share=True):
    rng = random.Random(seed)
    block_size = block_size or rng.choice([2, 4, 8, 16, 32])
    head_dim = head_dim or rng.choice([16, 32, 64])
    kv_heads = kv_heads or rng.choice([1, 2, 4])
    group = group or rng.choice([1, 2, 4, 8])
    rows = rng.randint(1, 6)
    max_blocks = rng.randint(1, 7)
    lengths = []
    for _ in range(rows):
        choice = rng.random()
        if choice < 0.25:
            lengths.append(block_size * rng.randint(1, max_blocks))      # exact block boundary
        elif choice < 0.4:
            lengths.append(block_size * rng.randint(0, max_blocks - 1) + 1)  # one slot into a block
        else:
            lengths.append(rng.randint(1, block_size * max_blocks))
    needed = [-(-length // block_size) for length in lengths]
    shared_blocks = rng.randint(0, min(needed)) if share else 0
    total = sum(needed) + rng.randint(0, 4)  # spare blocks no table refers to
    order = list(range(total))
    rng.shuffle(order)
    prefix, cursor = order[:shared_blocks], shared_blocks
    tables = torch.zeros(rows, max_blocks, dtype=torch.int32)
    tables.fill_(rng.randrange(total))  # padding entries are valid IDs but must never be read
    used = set(prefix)
    for row, count in enumerate(needed):
        fresh = order[cursor:cursor + count - shared_blocks]
        cursor += count - shared_blocks
        tables[row, :count] = torch.tensor(prefix + fresh, dtype=torch.int32)
        used.update(fresh)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pool_shape = (total, block_size, kv_heads, head_dim)
    key_pool = torch.randn(pool_shape, generator=generator).to(DEVICE, dtype)
    value_pool = torch.randn(pool_shape, generator=generator).to(DEVICE, dtype)
    query = torch.randn(rows, kv_heads * group, head_dim, generator=generator).to(DEVICE, dtype)
    # Poison everything the kernel must not read; one NaN anywhere would leak into an output.
    for block in range(total):
        if block not in used:
            key_pool[block] = value_pool[block] = float("nan")
    for row, length in enumerate(lengths):
        last = int(tables[row, needed[row] - 1])
        if last not in prefix and length % block_size:
            key_pool[last, length % block_size:] = value_pool[last, length % block_size:] = float("nan")
    return query, key_pool, value_pool, tables.to(DEVICE), torch.tensor(lengths, dtype=torch.int32, device=DEVICE)


def check(query, key_pool, value_pool, tables, lengths, atol, rtol):
    actual = paged_decode_attention(query, key_pool, value_pool, tables, lengths)
    torch.cuda.synchronize()
    expected = oracle(query, key_pool, value_pool, tables, lengths)
    assert actual.dtype == query.dtype and actual.shape == query.shape
    assert torch.isfinite(actual).all(), "a poisoned slot leaked into the output"
    torch.testing.assert_close(actual.double().cpu(), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_fp32_matches_oracle(seed):
    check(*random_layout(seed, torch.float32), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("seed", range(100, 140))
def test_fuzz_fp16_matches_oracle(seed):
    check(*random_layout(seed, torch.float16), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("block_size", [2, 4, 8, 16, 32])
@pytest.mark.parametrize("seed", range(3))
def test_every_supported_block_size(block_size, seed):
    check(*random_layout(200 + seed, torch.float16, block_size=block_size, head_dim=64), atol=2e-3, rtol=2e-3)


def test_tinyllama_shape_group_of_eight_and_block_sixteen():
    check(*random_layout(300, torch.float16, block_size=16, head_dim=64, kv_heads=4, group=8),
          atol=2e-3, rtol=2e-3)


def test_length_one_returns_the_only_value_whatever_the_query():
    query, key_pool, value_pool, tables, _ = random_layout(7, torch.float32, block_size=4, head_dim=32,
                                                            kv_heads=2, group=2, share=False)
    lengths = torch.ones(query.shape[0], dtype=torch.int32, device=DEVICE)
    out = paged_decode_attention(query, key_pool, value_pool, tables, lengths)
    for row in range(query.shape[0]):
        value = value_pool[int(tables[row, 0]), 0]
        expected = value.repeat_interleave(query.shape[1] // value.shape[0], dim=0)
        torch.testing.assert_close(out[row], expected)


def test_large_scores_do_not_overflow_the_online_softmax():
    query, key_pool, value_pool, tables, lengths = random_layout(11, torch.float32, head_dim=64)
    check(query * 40, key_pool, value_pool, tables, lengths, atol=1e-4, rtol=1e-4)


def test_identical_keys_average_the_values():
    query, key_pool, value_pool, tables, lengths = random_layout(13, torch.float32, block_size=8, head_dim=16,
                                                                  kv_heads=1, group=2, share=False)
    anchor = key_pool[int(tables[0, 0]), 0, 0].clone()  # slot 0 of a request's first block is never poisoned
    key_pool.copy_(torch.where(torch.isnan(key_pool), key_pool, anchor.expand_as(key_pool)))
    check(query, key_pool, value_pool, tables, lengths, atol=2e-5, rtol=2e-5)


def test_query_may_be_a_strided_view_and_pool_a_layer_slice():
    query, key_pool, value_pool, tables, lengths = random_layout(17, torch.float16, block_size=16, head_dim=64,
                                                                  kv_heads=4, group=8)
    wide = torch.zeros(query.shape[0], query.shape[1], 2 * query.shape[2], device=DEVICE, dtype=query.dtype)
    wide[..., :query.shape[2]] = query
    layers_k = torch.stack([torch.full_like(key_pool, float("nan")), key_pool])
    layers_v = torch.stack([torch.full_like(value_pool, float("nan")), value_pool])
    view = wide[..., :query.shape[2]]
    assert not view.is_contiguous()
    actual = paged_decode_attention(view, layers_k[1], layers_v[1], tables, lengths)
    expected = paged_decode_attention(query, key_pool, value_pool, tables, lengths)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_matches_the_production_gather_path_for_one_request():
    from tinyserve.models.gqa import grouped_query_attention

    query, key_pool, value_pool, tables, lengths = random_layout(19, torch.float32, block_size=4, head_dim=32,
                                                                  kv_heads=2, group=4, share=False)
    actual = paged_decode_attention(query, key_pool, value_pool, tables, lengths)
    for row in range(query.shape[0]):
        length = int(lengths[row])
        positions = torch.arange(length, device=DEVICE)
        blocks = tables[row].long()[positions // key_pool.shape[1]]
        slots = positions % key_pool.shape[1]
        keys, values = key_pool[blocks, slots], value_pool[blocks, slots]
        reference, _ = grouped_query_attention(
            query[row:row + 1], keys, values, torch.ones(1, length, dtype=torch.bool, device=DEVICE),
        )
        torch.testing.assert_close(actual[row:row + 1], reference, atol=2e-5, rtol=2e-5)


def valid_inputs():
    return random_layout(23, torch.float32, block_size=4, head_dim=32, kv_heads=2, group=2, share=False)


@pytest.mark.parametrize("mutate", [
    lambda q, k, v, t, n: (q.cpu(), k, v, t, n),
    lambda q, k, v, t, n: (q.double(), k.double(), v.double(), t, n),
    lambda q, k, v, t, n: (q, k, v, t.long(), n),
    lambda q, k, v, t, n: (q, k, v, t, n.long()),
    lambda q, k, v, t, n: (q, k[..., :24], v[..., :24], t, n),   # head_dim 24 is not a power of two
    lambda q, k, v, t, n: (q, k, v, t, n - n),               # length 0
    lambda q, k, v, t, n: (q, k, v, t[:, :1], n * 100),      # length exceeds the table
    lambda q, k, v, t, n: (q, k, v, t * 0 + k.shape[0], n),  # block ID out of range
    lambda q, k, v, t, n: (q, k, v, t[:-1], n),              # wrong row count
])
def test_invalid_inputs_are_rejected(mutate):
    with pytest.raises(ValueError):
        paged_decode_attention(*mutate(*valid_inputs()))


def test_query_heads_must_be_a_multiple_of_kv_heads():
    query, key_pool, value_pool, tables, lengths = valid_inputs()
    with pytest.raises(ValueError):
        paged_decode_attention(query[:, :3], key_pool, value_pool, tables, lengths)


def test_block_size_above_the_register_limit_is_rejected():
    pool = torch.zeros(3, 64, 1, 16, device=DEVICE)
    with pytest.raises(ValueError):
        paged_decode_attention(torch.zeros(1, 1, 16, device=DEVICE), pool, pool,
                               torch.zeros(1, 1, dtype=torch.int32, device=DEVICE),
                               torch.ones(1, dtype=torch.int32, device=DEVICE))


def test_validate_false_skips_sync_checks_but_not_shape_checks():
    query, key_pool, value_pool, tables, lengths = valid_inputs()
    expected = paged_decode_attention(query, key_pool, value_pool, tables, lengths)
    actual = paged_decode_attention(query, key_pool, value_pool, tables, lengths, validate=False)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(ValueError):
        paged_decode_attention(query, key_pool, value_pool, tables.long(), lengths, validate=False)
