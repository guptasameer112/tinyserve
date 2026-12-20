"""F1a hash-chain properties, the final-token rule, collisions and a reference trace."""
import random

import pytest

from tinyserve.engine.prefix_index import PrefixIndex

B = 4


def blocks_of(count, start=0):
    return list(range(start, start + count))


def test_chain_digests_depend_on_every_earlier_token():
    index = PrefixIndex(B)
    base = list(range(12))
    digests = index.block_hashes(base)
    assert len(digests) == 3
    early = index.block_hashes([99] + base[1:])
    late = index.block_hashes(base[:-1] + [99])
    assert all(a != b for a, b in zip(digests, early))
    assert digests[:2] == late[:2] and digests[2] != late[2]


def test_partial_block_has_no_digest_and_salt_and_block_size_separate_chains():
    assert PrefixIndex(B).block_hashes(list(range(7))) == PrefixIndex(B).block_hashes(list(range(4)))
    assert len(PrefixIndex(B).block_hashes(list(range(3)))) == 0
    tokens = list(range(8))
    assert PrefixIndex(B).block_hashes(tokens) != PrefixIndex(B, salt=b"fp16").block_hashes(tokens)
    assert PrefixIndex(B).block_hashes(tokens) != PrefixIndex(2).block_hashes(tokens)


def test_match_shares_full_blocks_but_never_the_final_token():
    index = PrefixIndex(B)
    prompt = list(range(12))
    assert index.register(prompt, blocks_of(3, 10)) == 3
    assert index.match(prompt) == (10, 11)           # 12 tokens: last block holds the final token
    assert index.match(prompt + [7]) == (10, 11, 12)  # one extra token frees the third block
    assert index.match(prompt[:4]) == ()
    assert index.match(prompt[:5]) == (10,)
    assert index.match([]) == ()


def test_match_stops_at_first_divergence_and_is_read_only():
    index = PrefixIndex(B)
    index.register(list(range(12)), blocks_of(3))
    other = list(range(4)) + [50, 51, 52, 53] + list(range(8, 12)) + [0]
    assert index.match(other) == (0,)
    assert len(index) == 3


def test_register_keeps_first_duplicate_and_is_idempotent():
    index = PrefixIndex(B)
    tokens = list(range(8))
    assert index.register(tokens, [3, 4]) == 2
    assert index.register(tokens, [3, 4]) == 0
    assert index.register(tokens, [8, 9]) == 0
    assert index.match(tokens + [0]) == (3, 4)
    assert not index.contains_block(8)


def test_register_indexes_only_full_blocks_and_only_given_blocks():
    index = PrefixIndex(B)
    assert index.register(list(range(10)), blocks_of(3)) == 2
    assert PrefixIndex(B).register(list(range(12)), [5]) == 1


def test_block_cannot_be_reindexed_for_other_content_until_forgotten():
    index = PrefixIndex(B)
    index.register(list(range(4)), [2])
    with pytest.raises(ValueError):
        index.register([9, 9, 9, 9], [2])
    assert len(index) == 1 and index.match(list(range(5))) == (2,)
    assert index.forget(2) and not index.forget(2)
    assert index.register([9, 9, 9, 9], [2]) == 1


def test_forgetting_a_middle_block_makes_later_blocks_unreachable():
    index = PrefixIndex(B)
    tokens = list(range(12)) + [0]
    index.register(tokens, blocks_of(3))
    index.forget(1)
    assert index.match(tokens) == (0,)
    assert len(index) == 2


class CollidingIndex(PrefixIndex):
    def _digest(self, parent, block_tokens):
        return b"same"


def test_hash_collision_is_a_miss_and_never_served():
    index = CollidingIndex(B)
    index.register([1, 2, 3, 4], [0])
    assert index.match([1, 2, 3, 4, 0]) == (0,)
    assert index.match([5, 6, 7, 8, 0]) == ()
    assert index.register([5, 6, 7, 8], [1]) == 0
    assert not index.contains_block(1)


@pytest.mark.parametrize("size", [0, -1, True, 1.5, "4"])
def test_invalid_block_size(size):
    with pytest.raises(ValueError):
        PrefixIndex(size)


@pytest.mark.parametrize("tokens", [[-1], [True], [1.0], "abc", None, [[1]]])
def test_invalid_tokens_are_rejected(tokens):
    index = PrefixIndex(B)
    with pytest.raises(ValueError):
        index.match(tokens)
    with pytest.raises(ValueError):
        index.register(tokens, [0])


@pytest.mark.parametrize("blocks", [[-1], [True], [1, 1], "ab", None])
def test_invalid_blocks_do_not_mutate(blocks):
    index = PrefixIndex(B)
    with pytest.raises(ValueError):
        index.register(list(range(8)), blocks)
    assert len(index) == 0


@pytest.mark.parametrize("seed", range(5))
def test_randomized_trace_matches_naive_reference(seed):
    rng = random.Random(seed)
    index = PrefixIndex(B)
    reference = {}  # token-prefix tuple -> physical block
    free_ids = list(range(40))
    for _ in range(300):
        tokens = [rng.randrange(2) for _ in range(rng.randrange(1, 4 * B + 2))]
        action = rng.random()
        if action < 0.5 and len(free_ids) >= len(tokens) // B:
            blocks = [free_ids.pop() for _ in range(len(tokens) // B)]
            index.register(tokens, blocks)
            for i, block in enumerate(blocks):
                key = tuple(tokens[:(i + 1) * B])
                if key not in reference:
                    reference[key] = block
            for block in blocks:
                if block not in reference.values():
                    free_ids.append(block)
        elif action < 0.65 and reference:
            victim = rng.choice(sorted(reference.values()))
            index.forget(victim)
            for key in [k for k, v in reference.items() if v == victim]:
                del reference[key]
            free_ids.append(victim)
        expected = []
        for i in range(max(len(tokens) - 1, 0) // B):
            block = reference.get(tuple(tokens[:(i + 1) * B]))
            if block is None:
                break
            expected.append(block)
        assert index.match(tokens) == tuple(expected)
        assert len(index) == len(reference)
