"""Check cache advancement, mixed-step fallback, and pending logits on Colab."""
import pytest

from test_f2_backend import DEVICE, committed_kv, tiny_model, torch

import tinyserve.engine.engine as engine_module
from tinyserve.engine.engine import InferenceEngine
from tinyserve.engine.memory import plan_kv_memory


def make_engine(model, graph=False):
    block_bytes = plan_kv_memory(model, 10**6, 16).bytes_per_block
    return InferenceEngine(model, 4 * block_bytes, hoist_validation=True, attention_backend="triton",
                           cuda_graph_decode=graph)


def test_graph_advances_across_a_block_and_reuses_capture_for_next_request():
    model = tiny_model(dtype=torch.float16)
    eager, graph = make_engine(model), make_engine(model, True)
    for owner, length in [(0, 15), (1, 8)]:
        prompt = torch.arange(1, length + 1, device=DEVICE)
        for engine in (eager, graph):
            engine.add_request(owner, prompt, max_new_tokens=5)
        for step in range(5):
            assert graph.step() == eager.step()
            assert dict(graph.cache.lengths) == dict(eager.cache.lengths)
            if step < 4:
                expected = committed_kv(eager.cache)[owner]
                actual = committed_kv(graph.cache)[owner]
                for result, reference in zip(actual, expected):
                    torch.testing.assert_close(result, reference, atol=2e-3, rtol=2e-3)
            if step == 2 and owner == 0:
                assert graph.cache.lengths[owner] == 17
                assert len(graph.cache.block_tables[owner]) == 2
                captured = graph._graph_decode.graph
        assert graph.cache.num_free_blocks == graph.cache.num_blocks
        assert graph._graph_decode.graph is captured
    assert graph._graph_decode.replays == 8
    graph.close()
    assert graph._graph_decode is None
    eager.close()


def test_graph_skips_mixed_and_multiple_decode_rows():
    model = tiny_model(dtype=torch.float16)
    eager, graph = make_engine(model), make_engine(model, True)
    prompt = torch.arange(1, 5, device=DEVICE)
    for engine in (eager, graph):
        engine.add_request(0, prompt, max_new_tokens=5)
    assert graph.step() == eager.step()
    for engine in (eager, graph):
        engine.add_request(1, prompt + 1, max_new_tokens=5)
    assert graph.step() == eager.step()  # decode plus prefill
    assert graph.step() == eager.step()  # two decode rows
    assert graph._graph_decode.graph is None
    assert graph.run() == eager.run()
    assert graph._graph_decode.replays == 1  # last request alone
    graph.close()
    eager.close()


def test_sampling_retry_does_not_replay_or_commit_twice(monkeypatch):
    model = tiny_model(dtype=torch.float16)
    graph = make_engine(model, True)
    graph.add_request(0, torch.arange(1, 5, device=DEVICE), max_new_tokens=3)
    graph.step()

    def fail(*args, **kwargs):
        raise RuntimeError("injected sampling failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine_module, "sample_token", fail)
        with pytest.raises(RuntimeError, match="injected sampling failure"):
            graph.step()
    assert graph._graph_decode.replays == 1
    assert graph.cache.lengths[0] == 5
    graph.step()
    assert graph._graph_decode.replays == 1
    assert graph.cache.lengths[0] == 5
    graph.close()


def test_graph_requires_fp16():
    with pytest.raises(ValueError, match="cuda_graph_decode requires"):
        make_engine(tiny_model(), True)
