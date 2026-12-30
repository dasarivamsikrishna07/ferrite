# 04 — The GPT-2 transformer, end to end

Ember uses the GPT-2 "small" architecture ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)),
which is a decoder-only version of the transformer from
[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762). This chapter walks a batch of token ids
through the model, explains why each piece is there, and counts exactly where the 124M parameters
live.

Configuration (from `DESIGN.md`):

| Hyper-parameter | Symbol | Value |
|---|---|---|
| layers | $L$ | 12 (9–10 for a smaller variant, see §9) |
| width / channels | $C$ | 768 |
| heads | $H$ | 12 |
| head dim | $D = C/H$ | 64 |
| context length | $T$ | 1024 |
| vocabulary | $V$ | 50,257 (GPT-2 BPE), padded to 50,304 |
| MLP hidden width | $4C$ | 3072 |

## 1. The big picture

```
ids [B,T]
   │  token embedding  wte[V,C]   ─┐
   │  position embedding wpe[T,C] ─┴─►  x = wte[ids] + wpe[0..T]        [B,T,C]
   ▼
┌───────────── Block 1 … Block L (identical shapes, separate weights) ─────────────┐
│   x = x + Attn( LN1(x) )          ← residual stream: every block reads x and adds │
│   x = x + MLP ( LN2(x) )                                                         │
└───────────────────────────────────────────────────────────────────────────────────┘
   ▼
 LN_f(x)                                                               [B,T,C]
   ▼
 logits = LN_f(x) · wteᵀ      (tied: the same matrix as the token embedding) [B,T,V]
   ▼
 cross-entropy vs targets (ids shifted left by one)                    scalar
```

```mermaid
flowchart TB
  ids["token ids [B,T]"] --> emb["wte[ids] + wpe[pos]"]
  emb --> r0(("x"))
  r0 --> ln1["LayerNorm 1"] --> att["Causal multi-head self-attention"] --> add1(("+"))
  r0 --> add1
  add1 --> ln2["LayerNorm 2"] --> mlp["MLP: Linear C→4C, GELU, Linear 4C→C"] --> add2(("+"))
  add1 --> add2
  add2 -->|"repeat ×L"| lnf["Final LayerNorm"]
  lnf --> head["logits = x · wteᵀ  (tied)"]
  head --> loss["cross-entropy"]
```

**In Ferrite**, the model is [`ferrite-nn/src/gpt.rs`](../../ferrite-nn/src/gpt.rs), built from the layers in
[`ferrite-nn/src/layers.rs`](../../ferrite-nn/src/layers.rs): `Gpt` holds `wte` (an `Embedding`), `wpe`
(an `Embedding`, absent with RoPE), `blocks: Vec<Block>` and the final norm `lnf`. Each `Block` holds
`ln1`, `attn` (a `CausalSelfAttention` with `qkv` and `proj` `Linear`s), `ln2` and `mlp` (`fc` and
`proj`, or `gate`, `up` and `proj` for SwiGLU). `Block::forward` is the two residual lines of §3,
and `Gpt::forward` is the big picture above. Every layer implements the `Module` trait
([`module.rs`](../../ferrite-nn/src/module.rs)), which lists its parameters under dotted names
(`h0.attn.qkv.w`, `lnf.b`, …) that are also the checkpoint names.

## 2. Embeddings: tokens and positions

- **Token embedding** `wte`: `[V, C]`. Row $v$ is a learned 768-number vector for token $v$. The lookup
  `wte[ids]` turns `[B,T]` integers into `[B,T,C]` vectors (the `embedding` op, chapter 3 §8).
- **Position embedding** `wpe`: `[T, C]`. Attention by itself (without a mask) is **permutation-equivariant**: shuffle the
  input tokens and every token's output is the same, just shuffled. Without position information,
  "dog bites man" and "man bites dog" would look alike. GPT-2 *learns* one vector per position
  (0…1023) and adds it to the token vector. (The original transformer used fixed sinusoids instead.
  Modern models mostly use rotary embeddings, [RoPE](https://arxiv.org/abs/2104.09864).)

$$x^{(0)}_{b,t} = \text{wte}_{\text{ids}_{b,t}} + \text{wpe}_t.$$

The addition is a broadcast `[B,T,C] + [T,C]`, so in backward `wpe`'s gradient is summed over the
batch (chapter 3 §1).

## 3. The residual stream and pre-LN blocks

Each block **adds** its output to $x$ instead of replacing it:

$$x \leftarrow x + \text{Attn}(\text{LN}_1(x)),\qquad x \leftarrow x + \text{MLP}(\text{LN}_2(x)).$$

Think of $x$ as a shared "residual stream" (a running workspace). Every sub-layer reads a normalised
copy of it and writes a correction back. Two consequences:

1. **Gradients flow straight through.** The derivative of $x + f(x)$ is $I + f'(x)$, so the identity
   path carries the gradient from the loss back to the first layer without being squashed by every
   layer on the way ([He et al., 2015](https://arxiv.org/abs/1512.03385) introduced residual
   connections for this reason).
2. **Pre-LN vs post-LN.** The original transformer applied LayerNorm *after* the addition
   ($\text{LN}(x + f(x))$, "post-LN"). GPT-2 moved it *inside* the branch, before the sub-layer
   ("pre-LN"), and added a final LayerNorm after the last block.
   [Xiong et al., 2020](https://arxiv.org/abs/2002.04745) showed that post-LN produces large gradients
   near the output at initialisation and needs a careful learning-rate warmup, while pre-LN keeps
   gradients well-behaved and trains more stably. The residual stream is never normalised, so
   the identity path is untouched.

**LayerNorm** (chapter 3 §7) rescales each position's 768-vector to mean 0 and variance 1, then applies
a learned per-channel scale $\gamma$ and shift $\beta$. This keeps the sub-layers' inputs in a stable
range however much the residual stream has grown.

## 4. Multi-head causal self-attention

This is the only place where positions exchange information. Everything else acts on each position
separately.

**Step 1: project.** One Linear layer `c_attn` (weight `[C, 3C]`, bias `[3C]`) maps each position's
normalised vector $h$ to a **query**, **key** and **value**, each of size $C$:

$$[q, k, v] = h W_{qkv} + b_{qkv}.$$

Intuitively, the query says *what am I looking for*, the key says *what do I contain*, and the value
says *what do I hand over if chosen*.

**Step 2: split into heads.** Reshape each of $q, k, v$ from `[B,T,C]` to `[B,T,H,D]` and transpose to
`[B,H,T,D]`. With 12 heads of 64 dimensions each, the model can attend in 12 different ways at once
(one head might track the previous token, another the subject of the sentence).

**Step 3: scores, mask, softmax, mix.** For each head:

$$S = \frac{QK^\top}{\sqrt{D}}\;[T,T],\qquad S_{ij} = -\infty \text{ for } j>i,\qquad P = \text{softmax}(S),\qquad O = PV\;[T,D].$$

Row $i$ of $P$ is a probability distribution over positions $0\dots i$. Output $i$ is the weighted
average of their values.

**Step 4: merge and project.** Transpose back to `[B,T,H,D]`, reshape to `[B,T,C]`, and apply the
output Linear `c_proj` (`[C,C]` + bias).

### Why divide by $\sqrt{D}$?

Suppose the entries of $q$ and $k$ are independent with mean 0 and variance 1. Then
$q\cdot k = \sum_{d=1}^D q_d k_d$ has variance $D$, so a standard deviation of $\sqrt{64} = 8$. Softmax over
scores that big is nearly one-hot: one weight close to 1, the rest close to 0. In that regime the
softmax gradient $s\odot(g - g\cdot s)$ (chapter 3 §5) is nearly zero, so learning stalls. Dividing by
$\sqrt D$ brings the variance back to 1 ([Vaswani et al., §3.2.1](https://arxiv.org/abs/1706.03762)).

### Why the causal mask?

Training predicts the next token at **every** position in parallel: position $t$ must predict token
$t+1$. If position $t$ could attend to position $t+1$, it could just copy the answer. The loss would go
to zero during training and the model would be useless at generation time, when the future does not
exist yet. Setting future scores to $-\infty$ makes $e^{-\infty} = 0$, so those weights vanish exactly.
This is also what makes the model *autoregressive*: the distribution at position $t$ depends only on
tokens $0..t$.

In Ferrite, the scale, the mask and the softmax are one fused op, `causal_softmax`, and the rest of
attention is ordinary matmuls, permutes and reshapes (`CausalSelfAttention::forward` in `layers.rs`).
The golden case `causal_attention` checks the composition against PyTorch (chapter 3 §10).

## 5. The MLP

Applied to each position independently:

$$\text{MLP}(h) = \text{GELU}(h W_1 + b_1)\,W_2 + b_2,\qquad W_1: [C, 4C],\ W_2: [4C, C].$$

The 4× expansion (768 → 3072 → 768) follows the original transformer ($d_{ff} = 2048 = 4\times512$). The
MLP holds two-thirds of each block's parameters. Interpretability research suggests the MLPs act like key-value memories that store much of the model's
learned associations ([Geva et al., 2020](https://arxiv.org/abs/2012.14913)), while attention moves
information between positions.
GELU ([Hendrycks & Gimpel](https://arxiv.org/abs/1606.08415)) is a smooth version of ReLU. GPT-2 uses
its tanh approximation.

## 6. Final LayerNorm and the tied output head

After the last block, the final LayerNorm `ln_f` normalises $x$, and the **output head** turns each
768-vector into $V$ logits:

$$\text{logits} = \text{LN}_f(x)\,\text{wte}^\top\quad [B,T,V].$$

**Weight tying** ([Press & Wolf, 2016](https://arxiv.org/abs/1608.05859)): the head reuses the token
embedding matrix (transposed) instead of a separate `[C,V]` matrix. Reasons:

- It saves $V\cdot C \approx 38.6$M parameters, almost a third of the model.
- The input and output both deal with "which token is this", so sharing the representation is a
  reasonable inductive bias. It improved perplexity in Press & Wolf's experiments.
- Ferrite computes the head with `matmul_t` (chapter 3 §16), which reads `wte` in its stored `[V, C]`
  layout instead of building a transposed copy. At GPT-2 size this cut the head's allocations by
  about 4× (chapter 1 §8).
- For autograd, `wte` is now used **twice**. Its gradient is the sum of the embedding scatter-add
  (chapter 3 §8) and the matmul gradient from the head (chapter 3 §2). The `gpt_tiny` golden test checks
  exactly this.

Why pad $V$ to 50,304? The `[B·T, C] × [C, V]` head matmul is the largest single matmul in the model.
GPU matmul kernels are tiled in multiples of 64 or 128. 50,257 is odd, so it forces ragged edge tiles;
50,304 = 393 × 128 does not. nanoGPT and llm.c both pad the vocabulary for this reason. The 47 extra
rows are never targets, and their logits are learned to be very low.

## 7. Initialisation

Following GPT-2 / nanoGPT (implemented in `Gpt::new`):

- Linear and token-embedding weights $\sim\mathcal N(0, 0.02^2)$; the learned position table
  $\sim\mathcal N(0, 0.01^2)$ in Ferrite; biases 0; LayerNorm $\gamma = 1, \beta = 0$ (RMSNorm gains 1).
- The two projections that **write into the residual stream** (attention `c_proj` and MLP `c_proj`) are
  scaled by $1/\sqrt{2L}$. The GPT-2 paper scales "the weights of residual layers at initialization by
  a factor of $1/\sqrt N$ where $N$ is the number of residual layers". Each block adds two residual
  contributions, so $N = 2L$. Without this, the variance of the residual stream grows with depth.

## 8. Counting parameters: why 12 layers × 768 = 124M

Per block:

| Tensor | Shape | Count |
|---|---|---|
| ln_1 γ, β | 2 × [768] | 1,536 |
| attn c_attn W, b | [768, 2304], [2304] | 1,769,472 + 2,304 = 1,771,776 |
| attn c_proj W, b | [768, 768], [768] | 589,824 + 768 = 590,592 |
| ln_2 γ, β | 2 × [768] | 1,536 |
| mlp c_fc W, b | [768, 3072], [3072] | 2,359,296 + 3,072 = 2,362,368 |
| mlp c_proj W, b | [3072, 768], [768] | 2,359,296 + 768 = 2,360,064 |
| **block total** | | **7,087,872** |

In general a block holds $3C^2 + C^2 + 4C^2 + 4C^2 = 12C^2$ weights, plus $3C + C + 4C + C = 9C$ biases
and $4C$ LayerNorm parameters: **$12C^2 + 13C$**. With $C = 768$: $7{,}077{,}888 + 9{,}984 = 7{,}087{,}872$ ✔.

Whole model:

| Component | Formula | V = 50,257 | V = 50,304 |
|---|---|---|---|
| wte (tied, so counted once) | $VC$ | 38,597,376 | 38,633,472 |
| wpe | $TC$ | 786,432 | 786,432 |
| 12 blocks | $L(12C^2+13C)$ | 85,054,464 | 85,054,464 |
| ln_f | $2C$ | 1,536 | 1,536 |
| **total** | | **124,439,808** | **124,475,904** |

$$N_{\text{total}} = VC + TC + L(12C^2 + 13C) + 2C.$$

So "GPT-2 124M" is 124.4M parameters. **Non-embedding parameters** (excluding `wte` and `wpe`, as
in [Kaplan et al., 2020](https://arxiv.org/abs/2001.08361), who found this the better predictor of
scaling behaviour) are $85{,}054{,}464 + 1{,}536 \approx$ **85.1M**. Kaplan's shortcut $N\approx 12LC^2$
gives $12\cdot12\cdot768^2 = 84.9$M, which is close. This is the sense in which Ember is a
"~85M (non-embedding) / 124M (total)" model.

## 9. The "≤100M total" variant: a correction

`DESIGN.md` says a 9–10 layer variant gives ≤100M parameters. Counting exactly with the GPT-2
vocabulary (V = 50,304, tied):

| Layers | Total params | Non-embedding |
|---|---|---|
| 8 | 96.1M | 56.7M |
| 9 | 103.2M | 63.8M |
| 10 | 110.3M | 70.9M |
| 12 | 124.5M | 85.1M |

So with the GPT-2 vocabulary, **≤100M total needs 8 layers**. 9–10 layers stay under 100M only if the
vocabulary also shrinks. `compute-research.md` pairs the smaller model with "a 32k BPE trained on the
data": with V = 32,768, 10 layers come to 25.2M + 0.8M + 70.9M ≈ **96.8M** total. The trade-off is that a
custom vocabulary makes val-loss comparisons with GPT-2 invalid, because loss per token depends on the
tokenizer. HellaSwag accuracy is still comparable. The variant will be chosen once throughput is
measured.

## 10. Shapes through one block (B=8, T=1024)

| Step | Shape | Notes |
|---|---|---|
| input x | [8, 1024, 768] | residual stream |
| LN1(x) | [8, 1024, 768] | |
| qkv | [8, 1024, 2304] | matmul with [768, 2304] |
| q, k, v | [8, 12, 1024, 64] each | split + transpose |
| S, P | [8, 12, 1024, 1024] | 100.7M values: the memory hot spot |
| O | [8, 12, 1024, 64] → [8, 1024, 768] | transpose + reshape |
| attn out | [8, 1024, 768] | c_proj |
| MLP hidden | [8, 1024, 3072] | c_fc, then GELU |
| block out | [8, 1024, 768] | |
| logits (after last block) | [8, 1024, 50304] | 412M values: the largest activation |

## 11. FLOPs per token

A matmul with $N_w$ weights costs $2N_w$ FLOPs per token forward (one multiply and one add per weight).
Attention adds $QK^\top$ and $PV$: $2\cdot 2\cdot T\cdot C$ per token per layer, counting the full $T$ and
ignoring that the mask zeroes half of it. Forward + backward ≈ 3× forward, so:

$$\text{FLOPs/token} \approx 6N + 12\,L\,C\,T = 6(124\text{M}) + 12\cdot12\cdot768\cdot1024 \approx 0.744 + 0.113 = 0.86\ \text{GFLOP}.$$

This is the formula used in nanoGPT and the [PaLM paper's](https://arxiv.org/abs/2204.02311) MFU
appendix. Chapter 5 uses it for the compute budget.

## 12. Generation and the KV cache

To generate text: feed the prompt, take the logits at the **last** position, choose a token, append
it, repeat.

Done naively, every new token re-runs the whole sequence, which is $O(T^2)$ work per token for
attention. But the keys and values of earlier positions **never change** (thanks to the causal mask,
position $i$ depends only on positions $\le i$). So we cache them:

1. **Prefill:** run the prompt once and store $K, V$ for every layer: `[L, 2, B, H, T_prompt, D]`.
2. **Decode:** for each new token, compute $q, k, v$ for that **one** position, append $k, v$ to the cache,
   and attend $q$ against all cached keys ($O(T)$ work, not $O(T^2)$).

Memory per sequence at full context: $2\cdot L\cdot T\cdot C = 2\cdot12\cdot1024\cdot768 \approx 18.9$M values
= 75 MB in f32. When the context reaches $T = 1024$, GPT-2 has no position embedding beyond 1023, so the
sampler must stop or slide a window (re-prefilling the last 1024 tokens).

The KV cache is an inference-only path: no tape and no gradients.

**In Ferrite** ([`ferrite-nn/src/kv_cache.rs`](../../ferrite-nn/src/kv_cache.rs)):

- `KvCache` holds, per layer, one `Vec<f32>` of keys and one of values laid out `[position, KV·D]`
  (key/value head `g` of position `j` is the slice `j·W + g·D .. j·W + (g+1)·D`, with `W = KV·D`;
  `KV = H` unless grouped-query attention is on), preallocated to the context length, plus the number
  of cached positions. One `KvCache` holds one sequence (batches: see below). With RoPE the cached
  keys are stored already rotated, since a key's rotation never changes.
- `Gpt::forward_cached(ids, &mut cache)` runs only the new positions: embeddings at positions
  `cache.len() ..`, then per layer the norm → one qkv matmul for the new rows → append their k, v
  to the cache → each new query attends to cached keys `0..=its own position` → output projection →
  MLP. A prompt goes in as one call (prefill), each generated token as a one-token call (decode).
  `next_logits` is the same but applies the output head to the last position only.
- It works on plain slices with the same kernels as the tensor ops (`ferrite_core::kernels`:
  matmul, the norms, softmax, the activations) and the same summation order, so its logits are not just close
  to `Gpt::forward`'s, they are bit-identical (`ferrite-nn/tests/kv_cache.rs` checks every position
  to 1e-5 relative and reports how many differ; none do). A one-row decode matmul splits the output
  columns across threads, since the shared kernel parallelises over rows and a decode step has one.
- `Gpt::generate` uses it. Past the context length it slides the window: positions shift, so the
  cache is cleared and the last `ctx_len` tokens are re-prefilled each step. That is exactly what the
  uncached loop computes, and the test checks both return identical tokens (greedy and sampled).
  `Gpt::generate_uncached` keeps the old full-recompute loop as the reference.
- **Batched generation** ([`kv_cache/batch.rs`](../../ferrite-nn/src/kv_cache/batch.rs)):
  `BatchKvCache` is one `KvCache` per row, each with its own length, i.e. *ragged* rather than
  padded. `Gpt::batch_next_logits(&[(row, new_ids), …], &mut cache)` stacks the new tokens of all
  rows into one `[Σ mᵣ, C]` matrix for every position-wise step (embeddings, norms, the qkv, output
  and MLP matmuls, the output head), so each weight matrix is read once per step for the whole
  batch, and runs attention per row against that row's own keys. The usual alternative pads
  prompts to a common length (left-padding, for decoder-only models) and then needs an attention
  mask that hides pad keys plus per-row position ids that skip the pads; a mistake in either
  silently leaks one sequence into another or shifts positions. Ragged rows have no pads, so there
  is nothing to mask. One call can mix a prefill for one row with decode steps for others, and a
  finished row is simply left out of later calls. Because the arithmetic per element is the same,
  a row's logits are identical to running it alone (`ferrite-nn/tests/generation.rs` checks this
  against `next_logits` and the full forward, and that every row of `generate_batch` equals a
  single `generate_with` call).

`cargo run -p ferrite-nn --release --example bench_generate` measures both (greedy, random weights,
asserting identical tokens). Measured on the i5-1235U while another training job was using most of
the CPU, so treat the absolute numbers as a lower bound; the ratio is the point:

| model | tokens | without cache | with cache | speed-up |
|---|---|---|---|---|
| 6 layers × 384, ctx 512, vocab 512 (11.0M) | 16-token prompt + 256 | 1.4 tok/s | 52.0 tok/s | 38× |
| GPT-2 small shape (124.4M) | 16-token prompt + 32 | 0.3 tok/s | 3.0 tok/s | 9× |

The gap grows with sequence length, because the uncached loop's cost per token grows with $T$ and the
cached one's barely does. At GPT-2 size a decode step is bound by reading the weights (~500 MB per
token in f32), so the next speed-ups are lower precision and batching several sequences per step, not
more cache.

## 13. Sampling: temperature, top-k, top-p, repetition penalty

The model outputs a probability distribution, and a sampler picks a token from it.

- **Greedy** (always the argmax) is deterministic but tends to loop and repeat.
- **Temperature** $\tau$: sample from $\text{softmax}(z/\tau)$. $\tau<1$ sharpens the distribution (safer,
  more repetitive), $\tau>1$ flattens it (more diverse, more errors), and $\tau\to0$ becomes greedy.
- **Top-k:** keep only the $k$ highest logits (e.g. $k = 50$), set the rest to $-\infty$, renormalise
  and sample. In Ferrite, `top_k = 0` means no top-k filter (the Hugging Face convention), and
  temperature ≤ 0 means greedy whatever `top_k` is. This cuts off the long tail of unlikely tokens, each individually rare but together often
  several percent of the probability mass, which is where incoherent text comes from.
- **Top-p (nucleus)** ([Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)): keep the smallest set
  of tokens whose cumulative probability is ≥ p. It adapts to how confident the model is: a
  confident step keeps one or two tokens, an uncertain one keeps many.
- **Repetition penalty** ([CTRL, Keskar et al., 2019](https://arxiv.org/abs/1909.05858)): before
  anything else, the logit $z$ of every token already in the sequence becomes $z/\theta$ if $z>0$
  and $z\cdot\theta$ otherwise ($\theta > 1$ discourages repeats). It is a blunt tool: it also
  penalises tokens that *should* repeat (names, punctuation).

**In Ferrite** ([`sampling.rs`](../../ferrite-nn/src/sampling.rs),
[`generation.rs`](../../ferrite-nn/src/generation.rs)): a `SamplingConfig` holds `temperature`,
`top_k`, `top_p`, `repetition_penalty`, `max_new_tokens`, `stop_tokens` and `seed`, applied in
Hugging Face's order: penalty → (greedy if τ ≤ 0) → top-k → temperature → top-p → draw. Top-p keeps
the shortest descending prefix whose mass reaches p, at least one token. Candidates are ordered by
logit and then by index, so every filter is deterministic, and the RNG is a fixed xorshift64
stream, so a seed reproduces its text on any machine. With `top_p = 1` and no penalty it is exactly
the earlier temperature + top-k sampler, so old seeds still give the same text.

- `Gpt::generate_with(prompt, &cfg)` returns the new tokens and a `FinishReason` (`Stop(token)`,
  the stop token not included, or `Length`).
- `Gpt::stream(prompt, &cfg)` is an iterator that runs one decode step per `next()`;
  `generate_streaming` takes a callback instead. `ferrite-train generate --stream` prints tokens as
  they arrive (holding back a token that ends inside a multi-byte UTF-8 character until it is
  complete).
- `Gpt::generate_batch(&prompts, &cfg)` / `stream_batch` decode prompts of different lengths
  together on a `BatchKvCache` with per-row finished flags; row `r` samples with seed `seed + r`
  and returns exactly what `generate_with` returns for it. `ferrite-train generate --prompt-file`
  uses it (one prompt per line).
- `Gpt::generate_uncached_with` is the full-recompute reference; the tests check it matches.

## 14. Weight-only quantization: INT8 and INT4 on the CPU

Section 12 ended on the observation that a decode step is bound by **reading the weights**: one
token at batch 1 touches every parameter once and does just two flops with it. Storing the weights
in fewer bits is therefore the direct lever on decode speed, and it also shrinks the file.
*Weight-only* quantization stores the weights as small integers but keeps the activations, the
KV cache and all arithmetic in f32.

**The format** ([`ferrite-core/src/quant.rs`](../../ferrite-core/src/quant.rs)). It is symmetric
and per group. Each row of a weight matrix is cut into groups of $g$ consecutive inputs ($g = 32$
by default, 64 allowed), and each group gets one scale

$$s = \frac{\max_i |w_i|}{q_{\max}},\qquad q_i = \operatorname{clamp}\big(\operatorname{round}(w_i / s), -q_{\max}, q_{\max}\big),\qquad \hat w_i = q_i\, s,$$

with $q_{\max} = 127$ for INT8 and $7$ for INT4. Rounding is to nearest, with halves away from
zero, so the error per weight is at most $s/2$ (the unit test checks that bound, plus float
slack, on every element). Symmetric means there is no zero point, so a dequantized weight is a
single multiply. INT4 codes are stored as the nibble $q + 8$, two per byte.

- **Scales are f32, not f16.** An f16 scale would round $s$ a second time, and it underflows for
  groups of tiny weights (f16 subnormals start at $6\cdot10^{-5}$). Its saving is small: at
  $g = 32$, f32 scales cost 1 bit per weight and f16 would cost 0.5. Bits per weight are
  INT8 g32 9.0, INT8 g64 8.5, INT4 g32 5.0 and INT4 g64 4.5.
- **What is quantized:** every linear layer in the blocks (qkv, attention output, the MLP
  matrices), plus the tied token-embedding / output-head table. That table is INT8 by default
  even in an INT4 model (`--head-bits 8|4|32`, where 32 keeps it f32), for the reason the GPT-2
  numbers below make plain. Biases, norm weights, the learned position table and the KV cache
  stay f32. They are a tiny fraction of the bytes.
- **The file** is an ordinary safetensors file. It holds an `I8` (INT8) or `U8` (packed INT4)
  tensor `<name>.qweight` with an `F32` `<name>.scales` tensor per quantized matrix, plus the
  f32 tensors. Its metadata says `format = ferrite-quant`, `format_version = 1`, `bits`,
  `group_size`, `head_bits` and `scale_dtype = F32`, and it carries the full model config as
  JSON. Loading never guesses. A quantized file loads as a quantized model and a checkpoint as an
  f32 model, and each command prints which one it got (`weights INT4 g32, head INT8 (kernel
  avx2-fma)`). Anything malformed is an error: a wrong length, an out-of-range code, a non-zero
  padding nibble, a negative or non-finite scale, or a metadata mismatch.

**The kernel** ([`kernels/qgemm.rs`](../../ferrite-core/src/kernels/qgemm.rs)). `qmatmul(x, m, w)`
computes $x W^\top$ for a small batch of rows. Weights are repacked at load into panels of 16
output rows, interleaved by input column, so the 16 codes of one column are contiguous: 16 bytes
for INT8, 8 bytes for INT4. The AVX2 path (selected at run time when the CPU has AVX2 and FMA)
widens them to two 8-lane f32 vectors, multiplies by the group scale and does an FMA into
accumulators for up to 4 input rows at once. A row's result therefore never depends on the batch
size or the thread count. There is an FMA-only scalar path, and a portable path without FMA for
other CPUs.

**Exactness.** Every path computes each output as $\sum_k x_k\,(q_k s)$ in increasing $k$, with
the same multiply-add as the f32 GEMM (fused if and only if `gemm::uses_fma()`). So a quantized
model's logits are bit-identical to the f32 model built from its dequantized weights, not merely
close. `ferrite-nn/tests/quant.rs` checks this for prefill, decode, sliding-window and batched
generation, on GPT-2 and Llama-style (GQA) configs. That turns "is the kernel right?" into an
exact test, and it means every quantization error measured below is the error of the format, not
of the kernel.

**Using it** ([`ferrite-nn/src/quant.rs`](../../ferrite-nn/src/quant.rs)):

```text
ferrite-train quantize --ckpt run/best.safetensors --bits 4 --out run/best-int4.safetensors
ferrite-train quantize --hf-gpt2 model.safetensors --bits 8 --out gpt2-int8.safetensors
ferrite-train generate --ckpt run/best-int4.safetensors --prompt "def "
ferrite-train perplexity --ckpt gpt2-int8.safetensors --tokenizer ferrite-tok/testdata/gpt2 --text test.txt
ferrite-train bench-decode --ckpt run/best-int4.safetensors --batch 1 --tokens 128
```

`eval/ferrite-gen --ckpt` accepts a quantized file as well. In code, `QuantGpt::quantize(&gpt,
QuantSpec::new(Bits::Int4))` produces the model. `QuantGpt` and `Gpt` both implement the
`Decoder` trait, so the generation functions (`generation::generate_with`, `stream_batch`, ...)
and `eval::perplexity` accept either one.

### Measured (Kaggle CPU: 4 vCPU Intel Xeon @ 2.20 GHz with AVX2 + FMA, 31 GB)

**GPT-2 124M** (Hugging Face weights, sha256-checked). Perplexity is measured on the first 32,768
GPT-2 tokens of WikiText-2-raw *test*, with the rows joined by blank lines (text sha256
`696cca6b…`). It uses 32 non-overlapping 1024-token windows, so 32,736 tokens are scored. The
same windows through Hugging Face transformers (torch 2.11, f32) give **31.8222**, with the same
token fingerprint. Ferrite's f32 number agrees to all printed digits.

| weights | file size | ratio vs. f32 tensors | perplexity | Δ vs. f32 |
|---|---|---|---|---|
| f32 | 474.7 MiB (tensors) | 1.00× | 31.822 | |
| INT8 g32, head INT8 | 136.0 MiB | 3.49× | 32.204 | +1.2% |
| INT4 g32, head f32 | 201.3 MiB | 2.36× | 34.955 | +9.8% |
| INT4 g32, head INT8 (default) | 95.5 MiB | 4.97× | 35.377 | +11.2% |
| INT4 g64, head INT8 | 88.2 MiB | 5.39× | 37.413 | +17.6% |
| INT4 g32, head INT4 | 77.1 MiB | 6.16× | **898.85** | catastrophic |

GPT-2's tied embedding/head table does not survive INT4. Per-group round-to-nearest with only 15
levels destroys it: perplexity rises 28×, while the same INT4 blocks with an INT8 table cost
11%. This is why the table defaults to INT8. Plain round-to-nearest INT4 costs about 10% on
GPT-2. Methods that choose the rounding with calibration data (GPTQ, AWQ) are designed to
recover most of that, and Ferrite does not implement them.

**Ember 30M pilot** (the T4 pilot's `best.safetensors`; Llama-style, vocab 16,384). Perplexity
is measured on the first 65,536 tokens of the `ember-smol-tokens` validation split, in 128
windows of 512.

| weights | file | perplexity | Δ |
|---|---|---|---|
| f32 checkpoint | 120.2 MiB (126,000,480 bytes) | 10.8009 | |
| INT8 g32, head INT8 | 33.8 MiB | 10.7995 | −0.01% |
| INT4 g32, head INT8 | 22.8 MiB | 10.9332 | +1.2% |
| INT4 g64, head INT8 | 20.9 MiB | 10.9681 | +1.5% |
| INT4 g32, head INT4 | 18.8 MiB | 11.0753 | +2.5% |

The small code model is far more tolerant than GPT-2: INT8 is free, and even an INT4 head costs
only 2.5%.

**Decode speed** (`ferrite-train bench-decode`, greedy, a 32-token prompt then 128 new tokens.
Tokens/s counts new tokens after the first, summed over the batch, median of 3 runs after one
warm-up. Every run must produce identical tokens.)

| model | batch | f32 | INT8 | INT4 (head 8) | INT4 (head 4) |
|---|---|---|---|---|---|
| GPT-2 124M (HF weights) | 1 | 15.1 tok/s | 51.4 | 52.3 | 52.4 |
| GPT-2 124M | 8 | 32.2 | 105.7 | 99.7 | 99.4 |
| Ember 30M pilot | 1 | 39.6 | 149.0 | 154.6 | 149.6 |
| Ember 30M pilot | 8 | 108.3 | 372.7 | 362.6 | 355.1 |
| Ember-100M shape (random init, 12 × 768, 12/4 heads, vocab 16,384) | 1 | 17.8 | 80.1 | 83.1 | 82.4 |
| Ember-100M shape | 8 | 47.7 | 184.8 | 174.8 | 172.2 |
| Ember-100M shape, 1 thread | 1 | 11.6 | 42.7 | 50.1 | 50.5 |

(The 100M rows come from `cargo run --release -p ferrite-nn --example bench_quant`, which also
saves each variant to measure its size: f32 336.1 MiB, INT8 94.6 MiB, INT4 58.6 MiB, INT4 with an
INT4 head 52.6 MiB.)

These speeds come from one Kaggle session. A second session on the merged branch reproduced every
perplexity and file size above exactly, but its speeds moved by up to about 15% in both
directions; shared vCPUs are noisy. For example, GPT-2 at batch 1 measured f32 13.0, INT8 44.7
and INT4 40.6 tok/s. Read the ratios, not the third digit.

How to read the speed table:

- **INT8 decodes 3.3 to 4.7× faster than f32**, roughly in line with reading about 3.5× fewer
  bytes. INT4 reads 5 to 6× fewer bytes than f32 but is barely faster than INT8 on 4 threads, and
  sometimes slower: unpacking nibbles and the per-element scale multiply now cost about as much
  as the memory reads they save. Only on one thread, where compute is scarcer relative to memory
  bandwidth, is INT4 measurably faster than INT8 (50.1 vs 42.7 tok/s).
- **Prefill is not faster.** At GPT-2 batch 8 the prompt costs 1136 ms in f32 and 1142 to 1268 ms
  quantized. With many rows the f32 GEMM is compute-bound and cache-blocked, and the quantized
  kernel re-dequantizes each weight once per group of 4 rows. Weight-only quantization is a
  decode optimisation.
- The perplexity runs show the same thing: scoring 1024-token windows (all prefill) runs at 58
  tok/s in f32 and 93 to 98 tok/s in INT8/INT4, a much smaller gain than in decode.

Limitations, stated plainly. There are no integer dot products: activations stay f32, so this is
not INT8 *compute*, and there is no VNNI path. There is no calibration-based rounding (GPTQ/AWQ).
There are no f16 scales. The kernels are CPU only: `QuantGpt::quantize` refuses GPU tensors, and
there is no CUDA kernel. A model with LoRA adapters attached is refused, and a quantized model
cannot be fine-tuned.

## What GPT-2 does *not* have (and modern small models do)

GPT-2 lacks rotary position embeddings, grouped-query attention ([GQA](https://arxiv.org/abs/2305.13245)),
SwiGLU MLPs ([Shazeer, 2020](https://arxiv.org/abs/2002.05202)), RMSNorm, QK-norm and no-bias linears.
`compute-research.md` lists these as cheap later upgrades, each to be added as a *measured* ablation,
not all at once.

Ferrite now has all of them except QK-norm, as switches in `Arch` (`gpt.rs`), with GPT-2 as the
default so the GPT-2 results stay reproducible. They are verified against PyTorch by the `llama_tiny`
golden case and measured in [Experiment 01](../experiments/01-modern-upgrades.md): at 0.82M parameters
on character-level text, RoPE and SwiGLU each helped by about 0.1 nats/char, RMSNorm and GQA were
within seed noise, and all of them together (Llama-style) reached val loss 1.083 against the GPT-2
baseline's 1.264.
