"""G2: suffix selection, causal row alignment, and speculative cache rollback."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from bench.prompt_lookup import _propose, prompt_lookup_generate  # noqa: E402
from tinyserve.generation import generate  # noqa: E402


@pytest.mark.parametrize("prompt,history,limit,expected", [
    ([1, 2, 3, 4, 2, 3, 8, 9], [1, 2, 3, 4, 2, 3, 8, 9, 1, 2, 3], 4, [4, 2, 3, 8]),
    ([1, 2, 3, 1, 2, 7, 9], [1, 2, 3, 1, 2, 7, 9, 1, 2], 1, [7]),
    ([1, 2, 3], [1, 2, 3, 6, 7], 4, []),
    ([1, 2, 1, 2], [1, 2, 1, 2], 4, []),
    ([1, 2, 3], [1, 2, 3, 6, 7, 8, 6, 7], 4, []),
])
def test_prompt_lookup_uses_longest_then_latest_without_self_match(prompt, history, limit, expected):
    assert _propose(prompt, history, limit) == expected


class ScriptedModel(torch.nn.Module):
    def __init__(self, eos=None):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 1)
        self.config = SimpleNamespace(max_position_embeddings=32, eos_token_id=eos)
        self.picks = {7: 8, 8: 9, 9: 12, 10: 11, 12: 13, 13: 14, 14: 15}
        self.calls = []

    def get_input_embeddings(self):
        return self.embedding

    def new_kv_cache(self, capacity):
        return SimpleNamespace(length=0, tokens=[None] * capacity)

    def forward(self, ids, positions, metadata):
        cache = metadata.cache
        start = cache.length
        rows = ids.tolist()
        assert positions.tolist() == list(range(start, start + len(rows)))
        self.calls.append((tuple(cache.tokens[:start]), tuple(rows)))
        cache.tokens[start:start + len(rows)] = rows
        cache.length += len(rows)
        picks = [self.picks.get(token, token + 1) for token in rows]
        return torch.nn.functional.one_hot(ids.new_tensor(picks), 32).float()


PROMPT = [1, 7, 8, 9, 10, 11, 1, 7]


def test_mismatch_keeps_correction_and_hides_speculative_suffix():
    model = ScriptedModel().eval()
    ids = torch.tensor(PROMPT)
    actual, counts = prompt_lookup_generate(model, ids, 6)
    assert actual == [8, 9, 12, 13, 14, 15]
    assert model.calls[1] == (tuple(PROMPT), (8, 9, 10, 11))
    assert model.calls[2] == (tuple(PROMPT + [8, 9]), (12,))
    assert counts == {"forwards": 5, "decode_rows": 7, "draft_rounds": 1,
                      "proposed_tokens": 3, "accepted_tokens": 1}
    assert generate(model, ids, 6, use_cache=True).tolist() == PROMPT + actual
    assert ids.tolist() == PROMPT


def test_all_drafts_match_and_emit_bonus_at_budget():
    model = ScriptedModel().eval()
    model.picks.update({9: 10, 11: 12})
    tokens, counts = prompt_lookup_generate(model, torch.tensor(PROMPT), 5)
    assert tokens == [8, 9, 10, 11, 12]
    assert counts["forwards"] == 2
    assert counts["proposed_tokens"] == counts["accepted_tokens"] == 3


def test_first_draft_mismatch_keeps_only_the_pending_input_row():
    model = ScriptedModel().eval()
    model.picks[8] = 12
    tokens, counts = prompt_lookup_generate(model, torch.tensor(PROMPT), 4)
    assert tokens == [8, 12, 13, 14]
    assert model.calls[1] == (tuple(PROMPT), (8, 9, 10))
    assert model.calls[2] == (tuple(PROMPT + [8]), (12,))
    assert counts["forwards"] == 4
    assert (counts["proposed_tokens"], counts["accepted_tokens"]) == (2, 0)


@pytest.mark.parametrize("eos,expected", [(None, [8, 9, 12]), (8, [8]), (9, [8, 9]), (12, [8, 9, 12])])
def test_eos_and_remaining_budget_stop_without_extra_outputs(eos, expected):
    model = ScriptedModel(eos).eval()
    ids = torch.tensor(PROMPT)
    tokens, counts = prompt_lookup_generate(model, ids, 3)
    assert tokens == expected
    assert counts["proposed_tokens"] == (0 if eos == 8 else 1)
    assert generate(model, ids, 3, use_cache=True).tolist() == PROMPT + expected


def test_matching_eos_stops_before_later_drafts_and_bonus():
    model = ScriptedModel(eos=9).eval()
    model.picks.update({9: 10, 11: 12})
    tokens, counts = prompt_lookup_generate(model, torch.tensor(PROMPT), 6)
    assert tokens == [8, 9]
    assert counts["forwards"] == 2
    assert (counts["proposed_tokens"], counts["accepted_tokens"]) == (3, 1)


def test_no_match_zero_budget_and_invalid_cap():
    model = ScriptedModel().eval()
    ids = torch.tensor([1, 7])
    tokens, counts = prompt_lookup_generate(model, ids, 3)
    assert (tokens, counts) == prompt_lookup_generate(model, ids, 3, max_draft_tokens=0)
    assert tokens == [8, 9, 12] and counts["forwards"] == 3 and counts["proposed_tokens"] == 0
    tokens, counts = prompt_lookup_generate(model, ids, 0)
    assert tokens == [] and not any(counts.values())
    with pytest.raises(ValueError, match="max_draft_tokens"):
        prompt_lookup_generate(model, ids, 3, max_draft_tokens=True)
