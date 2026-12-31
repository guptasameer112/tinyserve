"""G4b: isolate K and V quantization on a baseline decode's activations."""
from contextlib import ExitStack

import torch

from bench.int8_kv import quantize_vectors
from tinyserve.models.attention import AttentionMetadata
from tinyserve.models.gqa import grouped_query_attention
from tinyserve.models.rope import apply_rope, rope_cos_sin


def compare_decode_attention(query, key, value):
    """Replay one last query; quantize only history, not the current K/V row."""
    if query.ndim != 3 or query.shape[0] != 1 or key.ndim != 3 or key.shape[0] < 2 or key.shape != value.shape:
        raise ValueError("expected one query and matching K/V with history plus a current row")

    def restore_history(tensor):
        codes, scales = quantize_vectors(tensor[:-1])
        return torch.cat((codes.float() * scales, tensor[-1:].float()), dim=0)

    allowed = torch.ones((1, key.shape[0]), device=query.device, dtype=torch.bool)
    query_fp32 = query.float()
    key_fp32, value_fp32 = key.float(), value.float()
    reference, weights = grouped_query_attention(query_fp32, key_fp32, value_fp32, allowed)
    key_restored, value_restored = restore_history(key), restore_history(value)

    reference_rms = reference.square().mean().sqrt().item()
    modes = {}
    for mode, used_key, used_value in (
        ("k_only", key_restored, value_fp32),
        ("v_only", key_fp32, value_restored),
        ("k_and_v", key_restored, value_restored),
    ):
        output, probabilities = grouped_query_attention(query_fp32, used_key, used_value, allowed)
        error = output - reference
        rmse = error.square().mean().sqrt().item()
        modes[mode] = {
            "output_max_abs_error": error.abs().max().item(),
            "output_rmse": rmse,
            "output_relative_rmse": rmse / reference_rms if reference_rms else None,
            "weights_max_abs_error": (probabilities - weights).abs().max().item(),
        }
    return modes


@torch.no_grad()
def probe_decode(model, prompt_ids):
    """Capture one normal FP16 cached decode, then replay each layer in isolation."""
    if model.training or model.get_input_embeddings().weight.dtype != torch.float16:
        raise ValueError("expected an FP16 TinyServe model in eval mode")
    if prompt_ids.ndim != 1 or prompt_ids.numel() == 0:
        raise ValueError("expected a nonempty 1-D prompt")

    history = prompt_ids.numel()
    cache = model.new_kv_cache(history + 1)
    positions = torch.arange(history, device=prompt_ids.device, dtype=prompt_ids.dtype)
    logits = model(prompt_ids, positions, AttentionMetadata(positions, cache=cache))
    decode_input = logits[-1:].argmax(dim=-1)
    del logits
    decode_position = positions[-1:] + 1
    if cache.length != history:
        raise RuntimeError("prefill did not commit the prompt")
    layers = model.model.layers
    queries = {}

    def capture(index):
        def record(_module, _inputs, output):
            queries[index] = output.detach()
        return record

    with ExitStack() as hooks:
        for index, layer in enumerate(layers):
            handle = layer.self_attn.q_proj.register_forward_hook(capture(index))
            hooks.callback(handle.remove)
        model(decode_input, decode_position, AttentionMetadata(decode_position, cache=cache))

    if cache.length != history + 1 or set(queries) != set(range(len(layers))):
        raise RuntimeError("decode did not commit one row and capture every query projection")

    rows = []
    for index, layer in enumerate(layers):
        attention = layer.self_attn
        query = queries[index].reshape(1, attention.query_heads, attention.head_dim)
        cos, sin = rope_cos_sin(decode_position, attention.head_dim, attention.theta, query.dtype)
        rotated_query = apply_rope(query, cos, sin)
        # The normal cache already holds post-RoPE keys and unrotated values.
        key, value = cache.key[index, :cache.length], cache.value[index, :cache.length]
        rows.append({"layer": index, "modes": compare_decode_attention(rotated_query, key, value)})
    return {"history_tokens": history, "decode_input_id": decode_input.item(),
            "query_shape": [1, layers[0].self_attn.query_heads, layers[0].self_attn.head_dim],
            "visible_kv_shape": list(cache.key.shape[1:]), "layers": rows}
