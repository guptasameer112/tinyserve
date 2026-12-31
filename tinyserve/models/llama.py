"""Flattened-token Llama and shared decoder math for compatible architectures."""
import torch
from torch import nn

from tinyserve.cache import KVCache
from tinyserve.models.gqa import grouped_query_attention
from tinyserve.models.mlp import MLP
from tinyserve.models.norm import RMSNorm
from tinyserve.models.rope import apply_rope, get_rope_theta, rope_cos_sin
from tinyserve.paged_cache import ManagedPagedKVCache, PagedKVCache
from tinyserve.weights import head_dim


class SelfAttention(nn.Module):
    """Q/K/V projections -> RoPE -> GQA attention -> output projection."""
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = head_dim(config)
        self.theta = get_rope_theta(config)
        hidden = config.hidden_size
        if (self.query_heads <= 0 or self.kv_heads <= 0 or self.head_dim <= 0
                or self.query_heads % self.kv_heads != 0 or self.head_dim % 2 != 0
                or self.query_heads * self.head_dim != hidden):
            raise ValueError("attention requires valid GQA heads, an even head_dim, and Hq * D == hidden_size")
        qkv_bias = getattr(config, "model_type", None) == "qwen2"
        if not qkv_bias and getattr(config, "attention_bias", False):
            raise ValueError("this Llama attention supports bias-free projections only")
        self.q_proj = nn.Linear(hidden, self.query_heads * self.head_dim, bias=qkv_bias, device=device, dtype=dtype)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=qkv_bias, device=device, dtype=dtype)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=qkv_bias, device=device, dtype=dtype)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, device=device, dtype=dtype)

    def forward(self, hidden_states, positions, allowed_mask, cache=None, layer_index=0,
                paged_cache=None, sequence_ids=None):
        tokens = hidden_states.shape[0]
        query = self.q_proj(hidden_states).reshape(tokens, self.query_heads, self.head_dim)
        key = self.k_proj(hidden_states).reshape(tokens, self.kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).reshape(tokens, self.kv_heads, self.head_dim)
        cos, sin = rope_cos_sin(positions, self.head_dim, self.theta, query.dtype)
        query, key = apply_rope(query, cos, sin), apply_rope(key, cos, sin)
        if paged_cache is not None:
            output = paged_cache.attend(layer_index, query, key, value, positions, sequence_ids)
        else:
            if cache is not None:
                key, value = cache.write(layer_index, key, value)
            output, _ = grouped_query_attention(query, key, value, allowed_mask)
        return self.o_proj(output.reshape(tokens, self.query_heads * self.head_dim))


class DecoderLayer(nn.Module):
    """Pre-norm decoder: x += attention(norm(x)); x += mlp(norm(x)).

    hidden_states (N, hidden), metadata AttentionMetadata -> (N, hidden).
    No dropout or final model norm. State keys match an HF decoder layer.
    """
    def __init__(self, config, device=None, dtype=None, layer_index=0):
        super().__init__()
        self.layer_index = layer_index
        if config.hidden_act != "silu" or getattr(config, "mlp_bias", False):
            raise ValueError("this decoder requires a bias-free SiLU MLP")
        self.self_attn = SelfAttention(config, device=device, dtype=dtype)
        self.mlp = MLP(config.hidden_size, config.intermediate_size, device=device, dtype=dtype)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, hidden_states, metadata):
        hidden_size = self.input_layernorm.weight.numel()
        if hidden_states.ndim != 2 or hidden_states.shape[1] != hidden_size:
            raise ValueError("hidden_states must have shape (tokens, hidden_size)")
        if metadata.positions.shape != (hidden_states.shape[0],) or metadata.positions.device != hidden_states.device:
            raise ValueError("positions must match the hidden-state token count and device")
        mask = metadata.allowed_mask() if metadata.paged_cache is None else None
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), metadata.positions, mask, metadata.cache, self.layer_index,
            metadata.paged_cache, metadata.sequence_ids,
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class LlamaModel(nn.Module):
    """Embedding -> decoder stack -> final RMSNorm, with HF-compatible keys."""
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        if config.num_hidden_layers <= 0:
            raise ValueError("the model must contain at least one decoder layer")
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size,
                                        padding_idx=config.pad_token_id, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            DecoderLayer(config, device=device, dtype=dtype, layer_index=index)
            for index in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, input_ids, positions, attention_metadata):
        self._validate_inputs(input_ids, positions, attention_metadata)
        return self._forward_prevalidated(input_ids, attention_metadata)

    def _validate_inputs(self, input_ids, positions, attention_metadata):
        if input_ids.ndim != 1 or input_ids.numel() == 0 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be a nonempty integer (N,) tensor")
        if input_ids.device != self.embed_tokens.weight.device:
            raise ValueError("input_ids must be on the model device")
        if bool((input_ids < 0).any()) or bool((input_ids >= self.embed_tokens.num_embeddings).any()):
            raise ValueError("input_ids must be within the model vocabulary")
        if positions.shape != input_ids.shape or positions.device != input_ids.device:
            raise ValueError("positions must match input_ids in shape and device")
        if (positions.dtype not in (torch.int32, torch.int64) or bool((positions < 0).any())):
            raise ValueError("positions must contain nonnegative integers")
        if (attention_metadata.positions.device != positions.device
                or attention_metadata.positions.dtype != positions.dtype
                or not torch.equal(attention_metadata.positions, positions)):
            raise ValueError("explicit positions and attention_metadata.positions must agree")

    def _forward_prevalidated(self, input_ids, attention_metadata):
        """Run decoder math with already validated inputs and prepared attention metadata."""
        hidden_states = self.embed_tokens(input_ids)
        for decoder in self.layers:
            hidden_states = decoder(hidden_states, attention_metadata)
        return self.norm(hidden_states)


class _DecoderForCausalLM(nn.Module):
    """Full logits (new_tokens, vocab), no HF forward calls; optional C3 cache."""
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self._validate_config(config)
        self.config = config
        self.model = LlamaModel(config, device=device, dtype=dtype)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _validate_config(config):
        rope_params = (getattr(config, "rope_parameters", None)
                       or getattr(config, "rope_scaling", None) or {})
        rope_type = rope_params.get("rope_type", rope_params.get("type", "default"))
        if rope_type != "default":
            raise ValueError("only default, unscaled RoPE is supported")

    @classmethod
    def from_huggingface(cls, reference, *, device=None):
        """Copy weights strictly in source dtype; default to the source device."""
        parameter = next(reference.parameters())
        ours = cls(reference.config, device=parameter.device if device is None else device, dtype=parameter.dtype)
        ours.load_state_dict(reference.state_dict(), strict=True)
        return ours.eval()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def new_kv_cache(self, capacity):
        return KVCache(self, capacity)

    def new_paged_cache(self, num_blocks, block_size, block_tables):
        return PagedKVCache(self, num_blocks, block_size, block_tables)

    def new_managed_paged_cache(self, num_blocks, block_size, prefix_caching=False, hoist_validation=False,
                                attention_backend="gather", *, prefill_backend="reference"):
        return ManagedPagedKVCache(self, num_blocks, block_size, prefix_caching=prefix_caching,
                                   hoist_validation=hoist_validation, attention_backend=attention_backend,
                                   prefill_backend=prefill_backend)

    def forward(self, input_ids, positions, attention_metadata):
        cache = attention_metadata.cache
        paged_cache = attention_metadata.paged_cache
        if cache is not None and paged_cache is not None:
            raise ValueError("choose either contiguous or paged cache, not both")
        if cache is not None:
            cache.validate_request(self, positions, attention_metadata.sequence_ids)
        if paged_cache is not None:
            paged_cache.prepare_forward(self, positions, attention_metadata.sequence_ids)
        # Return FP32 scores; this does not undo rounding inside an FP16 model.
        logits = self.lm_head(self.model(input_ids, positions, attention_metadata)).float()
        if cache is not None:
            cache.length += input_ids.numel()
        if paged_cache is not None:
            paged_cache.commit(attention_metadata.sequence_ids)
        return logits


class LlamaForCausalLM(_DecoderForCausalLM):
    """Native Llama model."""
    @staticmethod
    def _validate_config(config):
        if config.model_type != "llama":
            raise ValueError("only Llama checkpoints are supported")
        _DecoderForCausalLM._validate_config(config)
