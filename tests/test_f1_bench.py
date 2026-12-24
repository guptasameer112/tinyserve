"""F1d benchmark harness: fixed work, exact reuse accounting and restored state; run only in Colab."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from bench.prefix_cache import common_prefix_length, expected_reused_tokens, run_case
from tinyserve.paged_cache import ManagedPagedKVCache


class ScriptedModel(torch.nn.Module):
    """Next token is (last input token + 1) % 64; EOS is configurable to prove it gets disabled."""
    def __init__(self, eos=None):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 4)
        self.config = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, num_attention_heads=1,
            hidden_size=4, max_position_embeddings=64, eos_token_id=eos,
        )
        self.eval()

    def get_input_embeddings(self):
        return self.embedding

    def new_managed_paged_cache(self, num_blocks, block_size, prefix_caching=False):
        return ManagedPagedKVCache(self, num_blocks, block_size, prefix_caching=prefix_caching)

    def forward(self, ids, positions, attention_metadata):
        pool = attention_metadata.paged_cache
        pool.validate_request(self, positions, attention_metadata.sequence_ids)
        logits = self.embedding.weight.new_zeros((ids.numel(), 64))
        logits.scatter_(1, ((ids.long() + 1) % 64)[:, None], 2.0)
        pool.commit(attention_metadata.sequence_ids)
        return logits.float()


def prompts_with_prefix(prefix, suffix_starts, suffix_length=3):
    return [torch.tensor(prefix + [start + offset for offset in range(suffix_length)])
            for start in suffix_starts]


@pytest.mark.parametrize("rows,expected", [
    ([[1, 2, 3], [1, 2, 9]], 2),
    ([[1, 2, 3], [1, 2, 3]], 3),
    ([[1, 2, 3], [9, 2, 3]], 0),
    ([[1, 2, 3, 4], [1, 2], [1, 2, 7]], 2),
])
def test_common_prefix_length(rows, expected):
    assert common_prefix_length([torch.tensor(row) for row in rows]) == expected


@pytest.mark.parametrize("shared,prompt,block,expected", [
    (6, 9, 2, 6), (7, 9, 2, 6), (6, 6, 2, 4), (1, 9, 2, 0), (16, 40, 16, 16), (15, 40, 16, 0),
])
def test_expected_reused_tokens_use_whole_blocks_and_skip_the_final_token(shared, prompt, block, expected):
    assert expected_reused_tokens(shared, prompt, block) == expected


def test_run_case_counts_rows_matches_tokens_and_restores_eos():
    model = ScriptedModel(eos=7)
    prefix = [1, 2, 3, 4, 5, 6]
    prompts = prompts_with_prefix(prefix, [10, 20, 30])
    result = run_case(model, prompts, new_tokens=3, trials=2, block_size=2, max_batch_tokens=16)
    assert model.config.eos_token_id == 7 and result["original_eos_token_id"] == 7
    assert result["common_prefix_tokens"] == 6 and result["trials"] == 2
    assert result["token_ids_equal_in_all_trials"]
    assert result["reused_tokens_by_request"] == [0, 6, 6]
    assert result["reused_tokens_by_request"] == result["expected_reused_tokens_by_request"]
    assert result["forward_rows_by_request_off"] == [9 + 3 - 1 - 0] * 3 == [11, 11, 11]
    assert result["forward_rows_by_request_on"] == [11, 5, 5]
    assert [p["order"] for p in result["trial_records"]] == [["off", "on"], ["on", "off"]]
    for pair in result["trial_records"]:
        assert pair["off"]["reused_tokens_by_request"] == [0, 0, 0]
        assert all(len(r["generated_token_ids"]) == 3 for r in pair["on"]["requests"])
    assert result["summaries"]["on"]["later_request_total_ms"]["n"] == 4  # 2 later requests x 2 trials
    assert result["summaries"]["off"]["first_request_ttft_ms"]["n"] == 2
    assert result["off_over_on_later_total_time"]["n"] == 2


def test_prefix_shorter_than_a_block_saves_nothing():
    prompts = prompts_with_prefix([1], [10, 20, 30])
    result = run_case(ScriptedModel(), prompts, new_tokens=2, trials=1, block_size=4, max_batch_tokens=16)
    assert result["common_prefix_tokens"] == 1
    assert result["reused_tokens_by_request"] == [0, 0, 0]
    assert result["forward_rows_by_request_on"] == result["forward_rows_by_request_off"]


@pytest.mark.parametrize("prompts", [
    [], [torch.tensor([1, 2, 3])], [torch.tensor([1, 2]), torch.tensor([[1, 2]])],
    [torch.tensor([1, 2]), torch.tensor([], dtype=torch.int64)],
    [torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])],
])
def test_invalid_prompts_are_rejected(prompts):
    with pytest.raises(ValueError):
        run_case(ScriptedModel(), prompts, new_tokens=2, trials=1)


@pytest.mark.parametrize("kwargs", [{"new_tokens": 0}, {"trials": 0}, {"block_size": 0},
                                    {"max_batch_tokens": True}])
def test_invalid_numbers_are_rejected(kwargs):
    settings = {"new_tokens": 2, "trials": 1, "block_size": 2, "max_batch_tokens": 8}
    settings.update(kwargs)
    with pytest.raises(ValueError):
        run_case(ScriptedModel(), prompts_with_prefix([1, 2], [10, 20]), **settings)
