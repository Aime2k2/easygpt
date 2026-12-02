"""Character-level tokenizer and random batches of training sequences.

Docs: docs/part1/data.md
"""

import numpy as np
import torch
from torch import Tensor


class CharTokenizer:
    """Map each distinct character of a text to an integer id.

    The vocabulary is the *sorted* list of distinct characters of the text
    given to the constructor: ``self.chars[i]`` is the character with id ``i``.
    """

    def __init__(self, text: str):
        # Vocabulary = every distinct character, sorted by Unicode code point.
        # Sorting makes ids deterministic: "\n" -> 0, " " -> 1, ... (65 chars for Shakespeare).
        self.chars = sorted(set(text))
        # Reverse lookup (character -> id) so encoding is a fast dictionary access.
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        # Number of distinct tokens = size of the model's output layer later.
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Return the list of ids of the characters of ``text``."""
        # Text -> list of ids, one per character. Unknown char -> KeyError (required).
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Inverse of :meth:`encode`."""
        # Ids -> text: id i is the i-th character of the vocabulary.
        # int(i) lets us also decode tensors/numpy ints.
        return "".join(self.chars[int(i)] for i in ids)

    # -- serialization (given) ----------------------------------------------
    def to_dict(self) -> dict:
        return {"type": "char", "chars": "".join(self.chars)}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])


def get_batch(
    data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample ``batch_size`` random windows of the token sequence ``data``.

    Args:
        data: 1D integer array of token ids (possibly a ``np.memmap``).
        batch_size: number of sequences ``B``.
        context_length: length ``T`` of each sequence.
        device: device of the returned tensors.
        generator: optional ``torch.Generator`` used to draw the start
            positions (for reproducibility).

    Returns:
        ``(x, y)``, two ``torch.long`` tensors of shape ``(B, T)`` such that
        ``x[b] = data[s : s + T]`` and ``y[b] = data[s + 1 : s + T + 1]`` for a
        start position ``s`` drawn uniformly among all valid positions.
    """
    T = context_length

    # Each window needs T+1 ids (T inputs + 1 extra for the last target),
    # so a start s is valid iff s + T + 1 <= len(data), i.e. s in {0, ..., len(data)-T-1}.
    # torch.randint(high) samples uniformly in {0, ..., high-1}  ->  high = len(data) - T.
    # Passing the generator makes the batches reproducible with a fixed seed.
    starts = torch.randint(len(data) - T, (batch_size,), generator=generator)

    # Inputs: T consecutive ids starting at s.
    # We slice only the sampled windows (cheap even if data is a huge memory-mapped file)
    # and cast to int64, because embeddings need torch.long ids.
    x = torch.stack(
        [torch.from_numpy(np.asarray(data[s : s + T], dtype=np.int64)) for s in starts.tolist()]
    )

    # Targets: the same window shifted by one -> y[b, t] is the token that follows x[b, :t+1].
    # So one window gives T next-token prediction problems at once.
    y = torch.stack(
        [torch.from_numpy(np.asarray(data[s + 1 : s + T + 1], dtype=np.int64)) for s in starts.tolist()]
    )

    # Move both (B, T) tensors to the model's device (CPU or GPU).
    return x.to(device), y.to(device)