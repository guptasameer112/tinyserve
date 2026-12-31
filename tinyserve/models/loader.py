"""Select a native decoder by checkpoint architecture; HF only reads weights and tokenizer."""
from copy import deepcopy

import torch

from tinyserve.basics import MODEL_ID
from tinyserve.models.llama import LlamaForCausalLM
from tinyserve.models.qwen2 import Qwen2ForCausalLM

_MODELS = {"llama": LlamaForCausalLM, "qwen2": Qwen2ForCausalLM}


def _native_class(config):
    model_type = getattr(config, "model_type", None)
    cls = _MODELS.get(model_type)
    if cls is None:
        raise ValueError(f"unsupported native model_type {model_type!r}; supported: {', '.join(_MODELS)}")
    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("native loading requires an unquantized checkpoint")
    return cls


def from_huggingface(reference, *, device=None):
    """Copy an HF model into its native decoder and import only the checkpoint's EOS defaults."""
    model = _native_class(reference.config).from_huggingface(reference, device=device)
    model.config = deepcopy(reference.config)
    eos = getattr(getattr(reference, "generation_config", None), "eos_token_id", None)
    if eos is not None:
        model.config.eos_token_id = deepcopy(eos)
    return model


def load_native_model(model_id=MODEL_ID, *, device="cuda", dtype=torch.float16, revision=None):
    """Load a tokenizer and native eval model from a Hub ID or local HF checkpoint directory."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    _native_class(config)._validate_config(config)
    revision = getattr(config, "_commit_hash", None) or revision
    reference, loading_info = AutoModelForCausalLM.from_pretrained(
        model_id, config=config, revision=revision, trust_remote_code=False, dtype=dtype,
        output_loading_info=True,
    )
    problems = {kind: details for kind, details in loading_info.items() if details}
    if problems:
        raise ValueError(f"checkpoint weights did not load cleanly: {problems}")
    model = from_huggingface(reference, device=device)
    del reference
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    return tokenizer, model
