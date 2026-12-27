"""G2: single-request, greedy prompt lookup over the C3 contiguous cache."""
from numbers import Integral

import torch

from tinyserve.generation import _validate_generation_request
from tinyserve.models.attention import AttentionMetadata


def _propose(prompt, history, limit):
    """Copy after the longest matching suffix, preferring the latest earlier match."""
    for width in (4, 3, 2):
        if width > len(history):
            continue
        suffix = history[-width:]
        # The source and its continuation must end before the current suffix.
        end = min(len(prompt), len(history) - width)
        for start in range(end - width - 1, -1, -1):
            after = start + width
            if prompt[start:after] == suffix:
                return prompt[after:min(after + limit, end)]
    return []


def _forward_logits(model, rows, cache):
    start = cache.length
    positions = torch.arange(start, start + rows.numel(), device=rows.device)
    return model(rows, positions, AttentionMetadata(positions, cache=cache))


@torch.no_grad()
def prompt_lookup_generate(model, input_ids, max_new_tokens, max_draft_tokens=4):
    """Return new greedy token IDs and work counts; a zero draft cap is the baseline."""
    if (isinstance(max_draft_tokens, bool) or not isinstance(max_draft_tokens, Integral)
            or max_draft_tokens < 0):
        raise ValueError("max_draft_tokens must be a nonnegative integer")
    eos_ids = _validate_generation_request(model, input_ids, max_new_tokens, 0.0, 0, 1.0, None, True)
    counts = {"forwards": 0, "decode_rows": 0, "draft_rounds": 0,
              "proposed_tokens": 0, "accepted_tokens": 0}
    if max_new_tokens == 0:
        return [], counts

    prompt = input_ids.tolist()
    cache = model.new_kv_cache(len(prompt) + max_new_tokens)
    generated = [_forward_logits(model, input_ids, cache)[-1].argmax().item()]
    counts["forwards"] = 1
    while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
        remaining = max_new_tokens - len(generated)
        limit = min(max_draft_tokens, remaining - 1)
        draft = _propose(prompt, prompt + generated, limit) if limit else []
        start = cache.length
        # The last emitted token is not cached yet. Its row scores the first draft token.
        rows = input_ids.new_tensor([generated[-1], *draft])
        picks = _forward_logits(model, rows, cache).argmax(dim=-1).tolist()
        accepted = 0
        for proposed, picked in zip(draft, picks):
            if proposed != picked:
                break
            accepted += 1
        emitted = picks[:accepted + 1]  # matching prefix, then correction or bonus
        for index, token in enumerate(emitted):
            if token in eos_ids:
                emitted = emitted[:index + 1]
                break
        # Keep inputs that precede the last emitted token. Later cache rows are invisible.
        cache.length = start + len(emitted)
        generated.extend(emitted)
        counts["forwards"] += 1
        counts["decode_rows"] += rows.numel()
        counts["draft_rounds"] += bool(draft)
        counts["proposed_tokens"] += len(draft)
        counts["accepted_tokens"] += min(accepted, len(emitted))
    return generated, counts
