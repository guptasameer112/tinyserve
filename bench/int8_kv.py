"""G4: compare one INT8 KV block with FP16 storage without changing the engine."""
import torch

from tinyserve.models.gqa import grouped_query_attention


def quantize_vectors(source):
    """Store one signed INT8 vector and one FP32 scale per token and KV head."""
    if source.ndim != 3 or source.numel() == 0 or source.dtype != torch.float16:
        raise ValueError("source must be nonempty FP16 with shape (tokens, KV heads, head_dim)")
    if not bool(torch.isfinite(source).all()):
        raise ValueError("source values must be finite")
    source_fp32 = source.float()
    peak = source_fp32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    codes = (source_fp32 / scale).round().clamp(-127, 127).to(torch.int8)
    return codes, scale


def _bytes(*tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def compare_block_attention(query, key, value, allowed_mask):
    """Keep query, mask and FP32 attention math fixed; change only KV storage."""
    key_codes, key_scale = quantize_vectors(key)
    value_codes, value_scale = quantize_vectors(value)
    query_fp32 = query.float()
    reference, _ = grouped_query_attention(query_fp32, key.float(), value.float(), allowed_mask)
    restored, _ = grouped_query_attention(query_fp32, key_codes.float() * key_scale,
                                         value_codes.float() * value_scale, allowed_mask)
    codes_bytes = _bytes(key_codes, value_codes)
    scale_bytes = _bytes(key_scale, value_scale)
    storage = {"fp16_kv_bytes": _bytes(key, value), "int8_kv_bytes": codes_bytes,
               "scale_bytes": scale_bytes, "total_int8_bytes": codes_bytes + scale_bytes}
    return reference, restored, storage


def run_block_trial(seed, outlier=False):
    """One synthetic 16-token block with TinyLlama's head shapes, on CPU."""
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu").half()

    query = sample((1, 32, 64))
    key = sample((16, 4, 64))
    value = sample(key.shape)
    if outlier:
        key[0, 0, 0] = 32
        value[0, 0, 0] = 32
    allowed = torch.ones((query.shape[0], key.shape[0]), dtype=torch.bool, device=query.device)
    reference, restored, storage = compare_block_attention(query, key, value, allowed)
    error = restored - reference
    return {"seed": seed, "outlier": outlier, "query_shape": list(query.shape), "kv_shape": list(key.shape),
            "storage": storage, "attention_max_abs_error": error.abs().max().item(),
            "attention_rmse": error.square().mean().sqrt().item()}
