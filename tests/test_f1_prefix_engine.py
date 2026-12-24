"""F1c engine integration: reuse skips forward rows and never changes outputs; run only in Colab."""
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory
from tinyserve.engine.scheduler import Scheduler
from tinyserve.generation import generate
from tinyserve.paged_cache import ManagedPagedKVCache


class ScriptedModel(torch.nn.Module):
    """Next token is (last input token + 1) % 64; records every forward's rows."""
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, 4)
        self.config = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, num_attention_heads=1,
            hidden_size=4, max_position_embeddings=32, eos_token_id=None,
        )
        self.calls = []
        self.fail = False
        self.eval()

    def get_input_embeddings(self):
        return self.embedding

    def new_managed_paged_cache(self, num_blocks, block_size, prefix_caching=False):
        return ManagedPagedKVCache(self, num_blocks, block_size, prefix_caching=prefix_caching)

    def forward(self, ids, positions, attention_metadata):
        pool = attention_metadata.paged_cache
        pool.validate_request(self, positions, attention_metadata.sequence_ids)
        self.calls.append((ids.clone(), positions.clone(), attention_metadata.sequence_ids.clone()))
        if self.fail:
            raise RuntimeError("injected forward failure")
        logits = self.embedding.weight.new_zeros((ids.numel(), 64))
        logits.scatter_(1, ((ids.long() + 1) % 64)[:, None], 2.0)
        pool.commit(attention_metadata.sequence_ids)
        return logits.float()


def engine_for(model, blocks=6, block_size=2, batch_tokens=8, prefix_caching=True):
    one_block = plan_kv_memory(model, 10**6, block_size).bytes_per_block
    return InferenceEngine(model, blocks * one_block, block_size, batch_tokens,
                           prefix_caching=prefix_caching)


def drain(engine):
    while engine.has_pending_requests:
        engine.step()


def test_second_request_processes_only_unshared_rows():
    model = ScriptedModel()
    engine = engine_for(model)
    engine.add_request(0, torch.tensor([1, 2, 3, 4, 5]), 1)
    drain(engine)
    assert model.calls[0][0].tolist() == [1, 2, 3, 4, 5]
    engine.add_request(1, torch.tensor([1, 2, 3, 4, 9]), 1)
    drain(engine)
    ids, positions, owners = model.calls[1]
    assert ids.tolist() == [9] and positions.tolist() == [4] and owners.tolist() == [1]
    assert engine.prefix_reused_tokens == 4
    assert engine.get_output(1).generated_tokens == (10,)


def test_exact_repeat_still_runs_the_last_block():
    model = ScriptedModel()
    engine = engine_for(model)
    for owner in (0, 1):
        engine.add_request(owner, torch.tensor([1, 2, 3, 4]), 1)
        drain(engine)
    ids, positions, _ = model.calls[1]
    assert ids.tolist() == [3, 4] and positions.tolist() == [2, 3]  # the final token's block reruns
    assert engine.prefix_reused_tokens == 2
    assert engine.get_output(0).token_ids == engine.get_output(1).token_ids


def test_prefix_caching_is_off_by_default():
    model = ScriptedModel()
    engine = engine_for(model, prefix_caching=False)
    assert not engine.cache.prefix_caching
    for owner, last in ((0, 5), (1, 9)):
        engine.add_request(owner, torch.tensor([1, 2, 3, 4, last]), 1)
        drain(engine)
    assert model.calls[1][0].tolist() == [1, 2, 3, 4, 9]
    assert engine.prefix_reused_tokens == 0


def test_forward_failure_retries_without_readmitting_the_prefix():
    model = ScriptedModel()
    engine = engine_for(model)
    engine.add_request(0, torch.tensor([1, 2, 3, 4, 5]), 1)
    drain(engine)
    engine.add_request(1, torch.tensor([1, 2, 3, 4, 9]), 1)
    model.fail = True
    with pytest.raises(RuntimeError):
        engine.step()
    assert engine.prefix_reused_tokens == 4 and engine.cache.lengths[1] == 4
    model.fail = False
    engine.step()
    assert engine.prefix_reused_tokens == 4
    assert model.calls[-1][0].tolist() == [9]
    assert engine.get_output(1).generated_tokens == (10,)


def test_close_releases_every_lease_with_prefix_caching():
    model = ScriptedModel()
    engine = engine_for(model)
    engine.add_request(0, torch.tensor([1, 2, 3, 4, 5]), 4)
    engine.step()
    engine.close()
    assert engine.cache.ref_counts == (0,) * engine.cache.num_blocks
    assert engine.cache.num_free_blocks == engine.cache.num_blocks and not engine.cache.block_tables


def test_scheduler_rejects_prefix_lookup_without_a_prefix_cache():
    engine = engine_for(ScriptedModel(), prefix_caching=False)
    with pytest.raises(ValueError):
        Scheduler(engine.cache, 3, prefix_tokens=lambda owner, limit: [])


def tiny_model():
    transformers = pytest.importorskip("transformers")
    from tinyserve.models.llama import LlamaForCausalLM

    torch.manual_seed(29)
    config = transformers.LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=32, eos_token_id=None, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    reference = transformers.LlamaForCausalLM(config).eval()
    return LlamaForCausalLM.from_huggingface(reference)


def test_shared_prefix_workloads_match_generate():
    """Preemption is not forced here (the run printed 0). Forced cases: test_f1_prefix_scheduler.py."""
    model = tiny_model()
    shared = [5, 9, 3, 7, 11, 2]
    total_reused = total_preemptions = 0
    for seed in range(4):
        rng = random.Random(seed)
        jobs = [(owner,
                 torch.tensor(shared + [rng.randrange(1, 64) for _ in range(rng.randrange(1, 4))]),
                 rng.randrange(1, 5)) for owner in range(6)]
        expected = {owner: tuple(generate(model, prompt, new).tolist()) for owner, prompt, new in jobs}
        engine = engine_for(model, blocks=9, block_size=2, batch_tokens=5)
        pending, steps = list(jobs), 0
        while pending or engine.has_pending_requests:
            if pending and rng.random() < 0.5:
                owner, prompt, new = pending.pop(0)
                engine.add_request(owner, prompt, new)
            if engine.has_pending_requests:
                engine.step()
            steps += 1
            assert steps < 400
        for owner, _, _ in jobs:
            assert engine.get_output(owner).token_ids == expected[owner]
        cache = engine.cache
        assert not cache.block_tables and not cache.lengths
        assert cache.ref_counts == (0,) * cache.num_blocks
        assert cache.num_free_blocks == cache.num_blocks
        assert all(block in cache.cached_blocks for block in range(cache.num_blocks)
                   if cache.prefix_index.contains_block(block))
        total_reused += engine.prefix_reused_tokens
        total_preemptions += sum(state.preemptions for state in engine.scheduler.requests.values())
    assert total_reused > 0
    print("reused tokens:", total_reused, "preemptions:", total_preemptions)
