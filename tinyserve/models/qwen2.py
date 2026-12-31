"""Native Qwen2 decoder for full causal attention and default RoPE."""
from tinyserve.models.llama import _DecoderForCausalLM


class Qwen2ForCausalLM(_DecoderForCausalLM):
    """Qwen2 shares the Llama decoder layout but uses Q/K/V biases."""
    @staticmethod
    def _validate_config(config):
        if config.model_type != "qwen2":
            raise ValueError("expected a Qwen2 checkpoint")
        layer_types = getattr(config, "layer_types", None)
        if (getattr(config, "use_sliding_window", False)
                or (layer_types is not None and (
                    len(layer_types) != config.num_hidden_layers
                    or any(kind != "full_attention" for kind in layer_types)
                ))):
            raise ValueError("Qwen2 requires full_attention in every decoder layer")
        _DecoderForCausalLM._validate_config(config)
