# easygpt: a small modern GPT implemented from scratch

My implementation of **[easygpt](https://svaiter.github.io/easygpt/)**, a course by Samuel Vaiter (Université Côte d'Azur) on building a modern GPT in PyTorch, guided by tests. The course provides the package skeleton, exercises and tests. **I wrote the implementations of all ten exercise pages** (see the commit history, one commit per task) and answered the course questions in [`EXERCISE_NOTES.md`](EXERCISE_NOTES.md).

## What I implemented

| Task | Component |
| --- | --- |
| 1 | Character tokenizer and random batch sampling |
| 2 | Bigram language model (baseline) |
| 3 | Causal multi-head self-attention |
| 4 | Rotary position embeddings (RoPE) |
| 5 | Pre-norm Transformer block with RMSNorm and SwiGLU |
| 6 | AdamW, learning-rate schedule, gradient clipping |
| 7 | Training loop, evaluation, checkpoints |
| 8 | Autoregressive sampling (temperature, top-p) |
| 9 | Byte-level BPE training with incremental pair counts |
| 10 | BPE encoding and decoding |

## Measurements from my implementation

- **Model size:** 869,760 parameters for the CPU Shakespeare preset, derived analytically as $2Vd + L(4d^2+3df+2d)+d$ and checked by instantiating the model.
- **Count-based bigram baseline:** 2.4519 nats per character on the Shakespeare training split, the floor a bigram model can reach.
- **BPE training speed:** 27.18 s (naive recount) vs **1.97 s (incremental pair counts)** on 1M characters, about 14× faster.
- **BPE tokenizer (2,048 tokens, TinyStories):** 10.84M training tokens; 3.69 bytes/token on TinyStories vs 2.27 on Shakespeare, showing the vocabulary's bias towards its training corpus. Encoding throughput: 7.85 MB/s.
- **Optimiser study:** SGD vs AdamW over four learning rates on a toy problem, with an analysis of why AdamW's first step has magnitude ≈ lr (see notes, §6).

<!-- TODO (Jean Aime): fill in after running the two presets on your laptop:
- **Part I, Shakespeare (character level):** final validation loss = ____ after ____ steps (____ min on CPU).
- **Part II, TinyStories (BPE):** final validation loss = ____ ; sample story below.
-->

## Run it

```bash
uv sync
uv run pytest                                   # all tests pass
uv run easygpt download shakespeare
uv run easygpt train --preset shakespeare
uv run easygpt generate checkpoints/shakespeare.pt --prompt "ROMEO:"
```

## Credits

Course, skeleton and tests: [Samuel Vaiter, easygpt](https://svaiter.github.io/easygpt/). Architecture and most exercises adapted from [Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics); Shakespeare setup from [nanoGPT](https://github.com/karpathy/nanoGPT); [TinyStories](https://arxiv.org/abs/2305.07759) dataset.

---

## Original course README


Build and train a small **modern GPT** (RMSNorm, RoPE, SwiGLU, pre-norm, AdamW, byte-level BPE) from scratch with PyTorch, on a laptop CPU.
You implement each piece yourself in a minimal Python package, guided by tests.

1. **Part I**: a character-level Transformer trained on Tiny Shakespeare (0.9M parameters, ~5 min on a CPU).
2. **Part II**: your own BPE tokenizer (2048 tokens) and a 2.6M-parameter model trained on TinyStories (~20–25 min on a CPU).

The whole course (explanations, exercises, questions) is on the website: **https://svaiter.github.io/easygpt/**

## Exercises

It is recommended to use [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                          # everything fails at first: that's expected
uv run pytest tests/test_data.py -x    # work page by page
```

Each `src/easygpt/*.py` module marks its exercises with `raise NotImplementedError(...)` and a pointer to the docs page that explains the task.
Once the tests pass, the `easygpt` command trains *your* model:

```bash
uv run easygpt download shakespeare
uv run easygpt train --preset shakespeare
uv run easygpt generate checkpoints/shakespeare.pt --prompt "ROMEO:"
```

## Docs site

```bash
uv run zensical serve   # preview the docs site locally
uv run zensical build   # build the static site into site/
```

## Resources

- [Stanford CS336, Assignment 1](https://github.com/stanford-cs336/assignment1-basics): the architecture and most exercises are adapted from it.
- [nanoGPT](https://github.com/karpathy/nanoGPT): the character-level Shakespeare setup.
- [TinyStories](https://arxiv.org/abs/2305.07759): the dataset of Part II.
- [easygrad](https://github.com/svaiter/easygrad): the companion course on automatic differentiation.
