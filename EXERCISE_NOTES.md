# EasyGPT exercise notes

The [course guide](https://svaiter.github.io/easygpt/) labels pages 1–10 as implementation exercises. The code follows that order. Page 11 uses the same model with BPE token IDs. These notes record the short answers and the measurements available before the full Transformer runs.

## 1. Characters and batches

1. The Shakespeare training split has 1,003,854 characters. At context 128 there are 1,003,726 valid start positions. Each contributes 128 next-token targets, for 128,476,928 prediction instances across all windows, with repeated targets because the windows overlap.
2. Equal lengths let a batch fit into dense rectangular tensors and run all positions together. Every input position has one shifted target.
3. In the full text, `$` appears once, `&` three times, and `3` 27 times. These rare characters produce few training updates and unreliable probability estimates.

## 2. Bigram baseline

1. For standard normal logits, the mean of the exponentials tends to $e^{1/2}$ as vocabulary size grows. The approximate initial loss is therefore $\log V + 1/2$, since the expected target logit is zero. Truncation and finite vocabulary size affect the approximation. The course baseline run started at training loss 4.506 and ended at validation loss 2.492.
2. Counting adjacent character pairs on the training split gives **2.451913 nats per target**. For each current character, cross-entropy equals the entropy of its empirical next-character distribution plus its KL divergence to the model distribution. Using empirical frequencies makes the KL term zero. With finite logits, probabilities of unseen transitions can approach zero.
3. A bigram has $V^2$ logits (4,225 for Shakespeare), a trigram has $V^3$ (274,625), and an $n$-gram has $V^n$. Both table size and the number of contexts that need observations grow exponentially.

## 3. Causal attention

1. With neither a causal mask nor positional information, permuting $X$ by a permutation matrix $P$ sends $Q,K,V$ to $PQ,PK,PV$. The score matrix becomes $PSP^\top$. Row-wise softmax commutes with the matching row and column permutations, and multiplying by $PV$ gives $P$ times the original output. The attention layer has no way to distinguish absolute positions in this setting.
2. The four bias-free projections contribute $4d^2$ parameters. Changing the number of heads at fixed width redistributes the same channels.
3. One attention weight tensor contains $BHT^2$ elements, or $4BHT^2$ bytes in float32. Attention mixing costs $O(BT^2d)$ operations, and projections cost $O(BTd^2)$.

## 4. Rotary position embeddings

1. Rotations compose by addition and transpose reverses the angle, hence $R(a)^\top R(b)=R(b-a)$. In complex form rotation sends $z$ to $e^{ia}z$. The real part of $z_q\overline{z_k}$ is the dot product, so rotating at both positions changes the complex product by $e^{i(a-b)}$.
2. Queries and keys within each head must use the same frequency rule for the score to depend on a relative offset. Sharing the table across heads and layers keeps a consistent rule and saves memory. Different heads or layers could use different frequencies if their own queries and keys agree. Values carry content to be mixed after the scores are computed, so the model leaves them in their original coordinates.
3. The model rejects sequences beyond the configured context because its RoPE buffers cover only that range. The rotation formula can compute positions beyond the training range after extending the buffers. Quality at those lengths needs measurement.
4. For head dimension 32 and base 10,000, the shortest wavelength is $2\pi\approx6.28$ tokens and the longest is $2\pi\cdot10^{3.75}\approx35{,}333$ tokens. Some pairs make many turns within 128 tokens while the slowest barely rotate.

## 5. Transformer size and computation

1. With vocabulary size $V$, width $d$, $L$ layers and feed-forward dimension $f$, the total is $2Vd+L(4d^2+3df+2d)+d$. Instantiating both Shakespeare presets gives 869,760 parameters on CPU and 10,671,744 for the GPU preset.
2. Counting dense matrix multiplications for one sequence, the four projections cost $8LTd^2$. Score and value multiplication cost $4LT^2d$. The three SwiGLU projections cost $6LTdf$. The language-model head costs $2TdV$.

| Model | Projections | Attention mixing | SwiGLU | LM head |
| --- | ---: | ---: | ---: | ---: |
| Shakespeare CPU | 67.1M | 33.6M | 151.0M | 2.1M |
| TinyStories CPU | 151.0M | 50.3M | 302.0M | 100.7M |
| GPT-2 XL dimensions | 1.007T | 0.322T | 2.023T | 0.165T |

   SwiGLU is the largest matrix multiplication cost in these three examples.
3. Applying a weight once costs one multiplication and one addition. Backpropagating through that multiplication computes gradients for both the weight and its input, roughly doubling the forward cost. The $6N$ rule ignores attention mixing, activation and normalization costs, optimizer work, and the difference between an input embedding lookup and a dense projection.
4. Each pre-norm block can increase the scale along its residual stream because the residual sum comes after normalization. The final RMSNorm gives the vocabulary projection a normalized input. A post-norm block already normalizes its output.

## 6. Optimization

The toy experiment used the same seeded initial weights for each run. Each entry is the loss before the corresponding update.

| Optimizer | Learning rate | Step 0 | Step 1 | Step 9 |
| --- | ---: | ---: | ---: | ---: |
| SGD | 1 | 26.2714 | 25.2311 | 18.2622 |
| SGD | 10 | 26.2714 | 16.8137 | 0.4733 |
| SGD | 100 | 26.2714 | 26.2714 | 26.2714 |
| SGD | 1000 | 26.2714 | 9483.9766 | 2.74e24 |
| AdamW | 1 | 26.2714 | 19.2259 | 2.2716 |
| AdamW | 10 | 26.2714 | 45.8165 | 14.1454 |
| AdamW | 100 | 26.2714 | 9221.6973 | 2583.8306 |
| AdamW | 1000 | 26.2714 | 991977.9375 | 267645.25 |

SGD multiplies each coordinate by $1-2\alpha/100$. At 100 the coordinates flip signs without changing the loss, and at 1000 their magnitudes grow. AdamW without decay still overshoots at large learning rates. At its first step $\hat m=g$ and $\hat v=g^2$, so the gradient update is $-\alpha g/(|g|+\epsilon)$. Its magnitude is near $\alpha$ when $|g|\gg\epsilon$, which explains why a smaller initial learning rate can help. The effective averaging window is roughly $1/(1-\beta_2)$, about 1,000 or 20 updates for 0.999 and 0.95. Float32 weights, gradients and two moments require $16N$ bytes, or about 112 GB (104.3 GiB) for 7B parameters before activations.

## 7. Training experiments

Use the Shakespeare preset to produce the baseline checkpoint and JSON history. Compare training loss with held-out validation loss for overfitting. A sustained rise in validation loss while training loss falls is the relevant signal.

- Sweep learning rates 0.0003, 0.001, 0.003, 0.01 and 0.03 with 1,000 steps. Record the final validation loss and plot it against the learning rate on a log axis.
- Use 8,000 steps at batch size 8 and 500 steps at batch size 128 to match the 2,000-step, batch-size-32 token budget. Record validation loss and elapsed time.
- The course reports roughly 1.49 for its Shakespeare run and roughly 1.88 for the nanoGPT CPU baseline. The batch sizes and context lengths imply about 8.19M versus 1.54M tokens in 2,000 steps. Architecture, optimization, context and token budget all change. A matched comparison or ablation is needed to attribute the difference.

## 8. Sampling

1. Greedy decoding repeatedly chooses the same continuation when it encounters the same effective context, so recurring patterns can reinforce themselves into loops.
2. During the model run, generate 20 continuations across prompts and search the **generated** spans against the training split. Report exact long matches and the length distribution of the longest matching substrings.
3. Top-$p$ adapts the number of candidates to model confidence. Top-$k$ uses the same candidate count when one token dominates and when the model assigns similar probabilities to many tokens.
4. Score the observed next tokens using the same context cutoff as generation. This returns log-likelihood conditional on the first token. Use the same first token in the shuffled comparison.

```python
import torch

from easygpt.functional import cross_entropy


@torch.no_grad()
def text_log_likelihood(model, tokenizer, text, context_length):
    ids = tokenizer.encode(text)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        log_likelihood = 0.0
        for position in range(1, len(ids)):
            start = max(0, position - context_length)
            prefix = torch.tensor([ids[start:position]], device=device)
            target = torch.tensor([ids[position]], device=device)
            logits = model(prefix)[:, -1, :]
            log_likelihood -= cross_entropy(logits, target).item()
        return log_likelihood
    finally:
        model.train(was_training)
```

## 9. Byte-level BPE

- UTF-8 uses one byte per ASCII character. For `A small model.`, the encoded lengths in UTF-8, UTF-16 and UTF-32 are 14, 30 and 60 bytes respectively with Python's default byte-order marks for UTF-16 and UTF-32. The character `é` is encoded as `c3 a9`, which fails when decoded one byte at a time. The two bytes `ff ff` are invalid UTF-8.
- The 2048-token run produced 10,840,924 training tokens and 1,084,034 validation tokens. Long learned tokens include leading-space versions of `unexpected`, `remembered`, `everywhere`, `understand` and `everything`. The first 50 merges build leading-space letters, common fragments (`he`, `ed`), common words (` the`, ` and`, ` was`) and suffixes (`ing`).
- On the first million characters, profiling took 27.18 s for naive BPE and 1.97 s for incremental BPE. The naive version spent most of its time repeatedly merging and recounting. The incremental version spent 1.48 s scanning for the best pair, compared with 0.20 s collecting pre-token counts.
- A heap can prioritize frequency and the lexicographically greatest pair. Insert fresh entries when counts change and discard stale entries when popped by comparing their count to the live count table.

## 10. Encoding and decoding

1. Measured bytes per token with the TinyStories vocabulary.

   | Text | Bytes per token |
   | --- | ---: |
   | TinyStories validation | 3.690 |
   | Tiny Shakespeare | 2.274 |
   | [Wikipedia article paragraphs on the Transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)) | 2.312 |

   The corpus used to learn the merges has more overlap with the simple, repeated vocabulary of TinyStories. Plays and technical articles require more pieces for unfamiliar forms.

2. With the course sentence, `Higgs` becomes `" H" + "ig" + "g" + "s"`, `boson` becomes `" bo" + "s" + "on"`, and `CERN` becomes `" C" + "E" + "R" + "N"`.
3. Encoding throughput was 7.85 MB/s on the TinyStories validation file. At that rate, 2.2 GB would take about 4.7 min and 825 GB about 29.2 h using decimal units. Corpus differences affect throughput. Parallel story chunks, bounded caching, or a compiled tokenizer can improve throughput.
4. `uint16` stores IDs 0–65,535 in two bytes, so it supports up to 65,536 tokens.
5. The learned tokenizer encodes `"a\n\n b"` as IDs `[97, 843, 264]` as one string and `[97, 10, 10, 264]` one line at a time. The single-string version merges the two newlines. A special-token boundary is safe because even whole-string encoding splits there before pre-tokenization.

## 11. TinyStories model run

- The standard run processes $4000\times32\times128=16{,}384{,}000$ tokens, or about 1.51 passes by token count. Random windows may overlap or miss examples. Assess overfitting from the validation curve. The course example still showed declining validation loss at the end.
- Generate ten stories across prompts and record grammar, character consistency, story structure and logic.
- Compare 1,024, 2,048 and 4,096 BPE vocabulary sizes at fixed steps using validation bits per byte. Use distinct checkpoint paths for each tokenizer.
- For the character-level comparison use the same raw TinyStories split and a matched wall-clock budget. Report held-out bits per byte and generated story quality.

The full Shakespeare and TinyStories model runs, their checkpoint-based comparisons above, and the guide's Going further ablations belong to the model-running phase.
