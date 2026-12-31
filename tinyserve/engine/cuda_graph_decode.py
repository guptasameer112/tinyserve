"""Optional CUDA graph for one scheduled FP16 decode row."""
import time

import torch

from tinyserve.models.attention import AttentionMetadata
from tinyserve.models.llama import LlamaForCausalLM
from tinyserve.paged_cache import _ForwardPlan


class SingleDecodeGraph:
    """Keep one graph per engine. The scheduler still owns all cache allocation."""

    def __init__(self, model, cache):
        if (type(model) is not LlamaForCausalLM or not cache.key.is_cuda or cache.key.dtype != torch.float16
                or cache.attention_backend != "triton" or not cache.hoist_validation):
            raise ValueError("cuda_graph_decode requires TinyServe Llama, CUDA FP16, Triton and hoisted validation")
        self.model, self.cache = model, cache
        self.graph = None
        self.replays = 0
        self.setup_ms = None
        self.setup_allocated_delta_bytes = None
        self.input_ids = cache.key.new_empty(1, dtype=torch.int64)
        positions, owners, slots = (torch.empty_like(self.input_ids) for _ in range(3))
        self.metadata = AttentionMetadata(positions, owners, paged_cache=cache)
        table = cache.key.new_zeros((1, cache.num_blocks), dtype=torch.int32)
        lengths = table.new_empty(1)
        self.plan = _ForwardPlan(positions, owners, {}, slots, {}, {}, (), (None, True, table, lengths))

    def _capture(self):
        device = self.input_ids.device
        current = torch.cuda.current_stream(device)
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(current)

        def launch():
            hidden = self.model.model._forward_prevalidated(self.input_ids, self.metadata)
            return self.model.lm_head(hidden).float()

        live_plan = self.cache._plan
        self.cache._plan = self.plan
        try:
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    launch()
            current.wait_stream(warmup)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=warmup):
                logits = launch()
            return graph, logits
        finally:
            self.cache._plan = live_plan

    def forward(self, ids, metadata):
        """Use the same validation and commit as eager, but replay only the model math."""
        positions, owners = metadata.positions, metadata.sequence_ids
        self.cache.prepare_forward(self.model, positions, owners)
        self.model.model._validate_inputs(ids, positions, metadata)
        live = self.cache._plan
        if ids.numel() != 1 or live is None or live.kernel is None or not live.kernel[1]:
            raise RuntimeError("graph decode requires one prepared Triton row")
        _, _, table, lengths = live.kernel
        _, _, static_table, static_lengths = self.plan.kernel
        self.input_ids.copy_(ids)
        self.plan.positions.copy_(positions)
        self.plan.sequence_ids.copy_(owners)
        self.plan.slots.copy_(live.slots)
        static_table[:, :table.shape[1]].copy_(table)
        # The kernel uses the visible length, so it never reads the unused table tail.
        static_lengths.copy_(lengths)
        if self.graph is None:
            device = ids.device
            before = torch.cuda.memory_allocated(device)
            begin = time.perf_counter()
            self.graph, self.logits = self._capture()
            self.setup_ms = (time.perf_counter() - begin) * 1e3
            self.setup_allocated_delta_bytes = torch.cuda.memory_allocated(device) - before
        self.graph.replay()
        self.cache.commit(owners)
        self.replays += 1
        return self.logits
