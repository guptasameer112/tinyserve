"""G4c: end-to-end greedy generation with INT8 values in a contiguous cache."""
import torch

from bench.int8_kv import quantize_vectors
from tinyserve.cache import KVCache
from tinyserve.generation import _validate_generation_request
from tinyserve.models.attention import AttentionMetadata


class Int8ValueCache(KVCache):
    """Keep FP16 keys and store values as INT8 codes with one FP32 scale per vector."""

    def _allocate_value_storage(self, weight, shape):
        if weight.dtype != torch.float16:
            raise ValueError("INT8 value cache requires an FP16 model")
        self.value_codes = weight.new_empty(shape, dtype=torch.int8)
        self.value_scales = weight.new_empty((*shape[:-1], 1), dtype=torch.float32)

    @property
    def allocated_bytes(self):
        return sum(tensor.numel() * tensor.element_size()
                   for tensor in (self.key, self.value_codes, self.value_scales))

    @property
    def bytes_per_token(self):
        return self.allocated_bytes // self.capacity

    def write(self, layer_index, key, value):
        end = self._validate_write(layer_index, key, value)
        start = self.length
        codes, scales = quantize_vectors(value)
        self.key[layer_index, start:end].copy_(key)
        self.value_codes[layer_index, start:end].copy_(codes)
        self.value_scales[layer_index, start:end].copy_(scales)
        if start:
            history = self.value_codes[layer_index, :start].float() * self.value_scales[layer_index, :start]
            value = torch.cat((history.to(value.dtype), value), dim=0)
        return self.key[layer_index, :end], value


def _greedy_logits(model, prompt_ids, output_tokens, cache):
    """Fixed output budget: EOS IDs are recorded but do not stop this experiment."""
    logits = []
    inputs = prompt_ids
    for _ in range(output_tokens):
        positions = torch.arange(cache.length, cache.length + inputs.numel(),
                                 device=inputs.device, dtype=inputs.dtype)
        scores = model(inputs, positions, AttentionMetadata(positions, cache=cache))[-1].clone()
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("greedy comparison requires finite logits")
        logits.append(scores)
        inputs = scores.argmax().reshape(1)
    return torch.stack(logits)


def _compare_logits(reference, candidate):
    reference_ids = reference.argmax(dim=-1).tolist()
    candidate_ids = candidate.argmax(dim=-1).tolist()
    first_mismatch = next((index for index, (old, new) in enumerate(zip(reference_ids, candidate_ids))
                           if old != new), None)
    aligned = len(reference_ids) if first_mismatch is None else first_mismatch + 1
    error = (reference[:aligned] - candidate[:aligned]).abs().amax(dim=-1)
    return {
        "fp16_token_ids": reference_ids, "int8_v_token_ids": candidate_ids,
        "first_mismatch_index": first_mismatch, "aligned_rows": aligned,
        "aligned_logit_max_abs_errors": error.tolist(),
    }


@torch.no_grad()
def compare_generation(model, prompt_ids, output_tokens):
    """Compare independent continuations using the same model and attention path."""
    eos_ids = _validate_generation_request(model, prompt_ids, output_tokens, 0.0, 0, 1.0, None, True)
    if output_tokens == 0:
        raise ValueError("comparison requires at least one output token")
    capacity = prompt_ids.numel() + output_tokens
    reference = model.new_kv_cache(capacity)
    fp16_logits = _greedy_logits(model, prompt_ids, output_tokens, reference)
    if reference.length != capacity - 1:
        raise RuntimeError("FP16 run did not commit the expected positions")
    fp16_bytes = reference.allocated_bytes
    del reference

    candidate = Int8ValueCache(model, capacity)
    int8_logits = _greedy_logits(model, prompt_ids, output_tokens, candidate)
    if candidate.length != capacity - 1:
        raise RuntimeError("INT8 run did not commit the expected positions")
    return {
        **_compare_logits(fp16_logits, int8_logits),
        "capacity": capacity, "committed_positions": candidate.length,
        "fp16_cache_bytes": fp16_bytes, "int8_v_cache_bytes": candidate.allocated_bytes,
        "eos_ids_not_used_for_stopping": list(eos_ids),
    }
