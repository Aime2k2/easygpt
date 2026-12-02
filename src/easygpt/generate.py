"""Decoding: temperature, top-p (nucleus) sampling and autoregressive generation.

Docs: docs/part1/sampling.md
"""

import torch
from torch import Tensor, nn

from easygpt.functional import softmax


def top_p_filter(probs: Tensor, top_p: float) -> Tensor:
    """Keep the smallest set of most likely tokens whose total mass is ``>= top_p``.

    Args:
        probs: probabilities of shape ``(..., vocab_size)`` (rows sum to 1).
        top_p: threshold in ``(0, 1]``.

    Returns:
        A tensor with the same shape as ``probs`` where the probabilities
        outside the "nucleus" are set to 0 and the remaining ones are
        renormalized to sum to 1. The most likely token is always kept.
    """
    sorted_probs, order = torch.sort(probs, dim=-1, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Use the mass before each token so the token that crosses the threshold stays.
    previous = torch.cat((torch.zeros_like(cumulative[..., :1]), cumulative[..., :-1]), dim=-1)
    keep = previous < top_p
    keep[..., 0] = True
    kept = sorted_probs.masked_fill(~keep, 0)
    normalized = kept / kept.sum(dim=-1, keepdim=True)
    return torch.zeros_like(probs).scatter(-1, order, normalized)


def sample_next_token(
    logits: Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one token id per row of ``logits``.

    Args:
        logits: shape ``(batch, vocab_size)``.
        temperature: ``0`` means greedy decoding (argmax); otherwise logits are
            divided by ``temperature`` before the softmax.
        top_p: nucleus threshold; ``1.0`` disables the filter.
        generator: optional ``torch.Generator`` for reproducibility.

    Returns:
        A ``torch.long`` tensor of shape ``(batch,)``.
    """
    if temperature == 0:
        return logits.argmax(dim=-1)
    # Lower temperatures concentrate probability on the highest-scoring tokens.
    probs = softmax(logits / temperature)
    if top_p < 1:
        probs = top_p_filter(probs, top_p)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Autoregressively extend ``prompt_ids`` with at most ``max_new_tokens`` tokens.

    At each step the model only sees the last ``context_length`` tokens, the
    next token is drawn with :func:`sample_next_token` from the logits of the
    *last* position and appended to the sequence. Generation stops early if
    ``eos_id`` is produced (it is included in the output).

    Returns:
        The list of *new* token ids (the prompt is not included).
    """
    device = next(model.parameters()).device
    tokens = list(prompt_ids)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            # Feed the sampled token back into the model, keeping a bounded context.
            context = torch.tensor([tokens[-context_length:]], device=device, dtype=torch.long)
            logits = model(context)[:, -1, :]
            token = sample_next_token(logits, temperature, top_p, generator).item()
            tokens.append(token)
            if token == eos_id:
                break
    finally:
        model.train(was_training)
    return tokens[len(prompt_ids):]
