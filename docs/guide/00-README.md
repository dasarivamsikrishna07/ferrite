# Ferrite and Ember: a guide to building a language model from scratch

This guide explains two linked projects, written so that someone who knows basic Python and
high-school maths can follow it. It goes deep enough to hold up in an interview at an AI company.

- **Ferrite** is a small deep-learning engine written from scratch in Rust. It has tensors, reverse-mode
  automatic differentiation (autograd), the building blocks of GPT-2, the AdamW optimiser and a byte-level
  BPE tokenizer. It runs on the CPU today; a CUDA backend is planned (milestone M7 in the
  [roadmap](../DEVELOPMENT_ROADMAP.md)).
- **Ember** is a planned small language model (SLM) of about 100M parameters (GPT-2-small shape), to be
  trained with Ferrite on free Kaggle GPUs (2× NVIDIA T4).

> **Status note.** Ferrite's CPU engine, model, optimiser, checkpoints, KV cache and tokenizer are
> implemented and verified (see [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md)); the chapters
> point to the code where it exists. The GPU backend, mixed precision and Ember's
> training run do not exist yet. Where a chapter describes one of those, it is the plan from the project
> design ([`DESIGN.md`](../ember/DESIGN.md)) and the compute research
> ([`compute-research.md`](../ember/compute-research.md)), and a marked placeholder
> `> [code reference: filled in after implementation]` stands where the code will be. Every number
> about Ember's quality is labelled as a **target** or an **expectation**, never a result.

---

## 1. What was built, and why

Most engineers who "work with LLMs" call an API or fine-tune a model with PyTorch. Both are useful, but
neither shows that you understand what happens inside. Ferrite and Ember are meant to show the whole
stack, from the bottom up:

| Layer | Question it answers | Chapter |
|---|---|---|
| Tensors | How is an n-dimensional array stored, and why does precision matter? | [01](01-tensors.md) |
| Autograd | How does a program compute derivatives of a million-parameter function automatically? | [02](02-autograd.md) |
| Backward maths | What exactly is the gradient of softmax, LayerNorm, attention...? | [03](03-backward-derivations.md) |
| Transformer | What is GPT-2, layer by layer, and where do its 124M parameters live? | [04](04-transformer.md) |
| Training | How do you turn "predict the next token" into a run that lasts weeks? | [05](05-training.md) |
| Verification | How do you *know* each piece is correct? | [06](06-verification.md) |
| GPU | Why GPUs are fast, and how Ferrite plans to use one | [07](07-gpu.md) |
| Evaluation | How good is the model, measured honestly? | [08](08-evaluation.md) |
| Interview Q&A | 30 questions you should be able to answer | [09](09-interview-qa.md) |
| Fine-tuning | How do you adapt a trained model cheaply (LoRA) to follow prompts (SFT)? | [10](10-peft.md) |

Why Rust? Rust is not the usual choice for ML research. Here it is a feature. With no PyTorch
underneath, every gradient, every kernel and every optimiser step has to be written and tested by hand.
Rust adds memory safety, fearless parallelism (via `rayon` on the CPU) and a single static binary that
can be copied onto a Kaggle machine that has no Rust toolchain.

Why GPT-2 small? It is the most studied small model there is. Its weights are public, so we can load
them into Ferrite and check that our implementation gives the same outputs (chapter 6). Strong public
reproductions exist too, such as Karpathy's [llm.c](https://github.com/karpathy/llm.c) and
[nanoGPT](https://github.com/karpathy/nanoGPT), so Ember's results can be compared with known numbers
(chapter 8).

## 2. How to read this guide

- **If you are new to deep learning**, read in order. Each chapter assumes only the ones before it.
  Skip the derivations in chapter 3 the first time. Their final formulas are enough to read chapters 4–5.
- **If you are an interviewer or an ML engineer**, go straight to chapters 3 (backward passes),
  5 (numerics and training), 6 (verification) and 9 (Q&A).
- **Notation.** Shapes are written in square brackets, e.g. `[B, T, C]`. $\odot$ is elementwise
  multiplication, $A^\top$ is a transpose, and $\frac{\partial L}{\partial X}$ (often written $dX$ or
  $\bar X$) is the gradient of the scalar loss $L$ with respect to $X$. It always has the same shape as $X$.

Standard symbols used throughout:

| Symbol | Meaning | Ember value |
|---|---|---|
| $B$ | batch size (sequences per micro-batch) | 8–16 per GPU (planned) |
| $T$ | sequence length / context | 1024 |
| $C$ or $d$ | model width (channels) | 768 |
| $H$ | attention heads | 12 |
| $D = C/H$ | head dimension | 64 |
| $L$ | number of layers (blocks) | 12 (or 9–10 for the ≤100M variant) |
| $V$ | vocabulary size | 50,257 (GPT-2), padded to 50,304 |
| $N$ | number of parameters | ≈124M |

## 3. One-page architecture overview

```mermaid
flowchart LR
    A[Raw text<br/>FineWeb-Edu] --> B[ferrite-tok<br/>byte-level BPE]
    B --> C[uint16 token shards<br/>~2 bytes/token]
    C --> D[Data loader<br/>x = tokens 0..T-1<br/>y = tokens 1..T]
    D --> E[ferrite-nn GPT model<br/>embeddings → 12 blocks → LN → head]
    E --> F[Cross-entropy loss<br/>vs next token]
    F --> G[ferrite-core autograd<br/>backward through tape]
    G --> H[Grad clip + AdamW<br/>LR warmup + cosine]
    H -->|updated weights| E
    H --> I[Checkpoint<br/>weights + m + v + step + RNG + data cursor<br/>→ HF Hub]
    I -->|resume next 12h session| D
    E --> J[Evaluation<br/>val loss, HellaSwag, samples]
```

The same loop as ASCII, for places where mermaid does not render:

```
 text ──► tokenizer ──► token ids [B,T+1]
                              │
             ┌────────────────┴──────────── inputs x [B,T], targets y [B,T]
             ▼
   ┌─────────────────────── FORWARD (records a tape) ───────────────────────┐
   │ wte[x] + wpe[0..T]  →  Block ×L  →  LayerNorm  →  x·wteᵀ = logits [B,T,V] │
   │ Block: x += Attn(LN1(x));  x += MLP(LN2(x))                              │
   └──────────────────────────────────────────────────────────────────────────┘
             │
             ▼
     loss = mean cross-entropy(logits, y)        (a single number)
             │
             ▼
   BACKWARD: walk the tape in reverse, apply each op's local gradient rule
             │
             ▼
   clip global grad-norm to 1.0 → AdamW step → zero grads → next batch
             │
             └──► every ~30 min: checkpoint ──► Hugging Face Hub
```

### Code layout

```
ferrite/ (cargo workspace)
├── ferrite-core   Tensor (f32, shape, contiguous storage), define-by-run autograd with version
│                counters, ops with hand-written backward passes, NumPy broadcasting,
│                CPU kernels (rayon, register-blocked matmul), safetensors I/O
├── ferrite-nn     Module trait (named parameters, freezing), Linear, Embedding, LayerNorm, RMSNorm,
│                GELU / SwiGLU MLPs, causal self-attention (RoPE, GQA), GPT, AdamW, cosine LR
│                schedule, gradient clipping, checkpoints, KV cache, Hugging Face GPT-2 loader
├── ferrite-tok    byte-level BPE: trainer + encoder/decoder; loads the GPT-2 vocabulary
└── reference/   Python + PyTorch scripts that write golden tensors (inputs, outputs, gradients)
                 that the Rust tests must match

├── ferrite-data/   token shards, manifest, resumable sampler (M4)
├── ferrite-train/  training CLI (M4)

planned: ferrite-cuda (M7: cudarc, cuBLAS matmuls,
         NVRTC kernels ported from llm.c)
```

The crate-by-crate map of the main types and files is section 11 of the
[architecture overview](../architecture/README.md#11-where-to-find-things).

### The tokenizer, in one paragraph

A neural network works with numbers, not text. A **tokenizer** turns text into a sequence of integer ids.
GPT-2 uses **byte-level Byte-Pair Encoding** (BPE; [Sennrich et al., 2015](https://arxiv.org/abs/1508.07909),
adapted to bytes in the [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)).
It starts from the 256 possible bytes, so any string can be encoded and nothing is ever "unknown".
It then applies 50,000 learned merges ("t"+"h" → "th", "th"+"e" → "the", ...), plus one special
`<|endoftext|>` token: 256 + 50,000 + 1 = 50,257 tokens. Ember pads the vocabulary to 50,304
(= 393 × 128). The extra rows are never used as targets, but matrix dimensions that are multiples of
64/128 run faster on GPUs. On average a GPT-2 token covers roughly 4 characters of English text.
`ferrite-tok` trains BPE itself and also loads GPT-2's published vocabulary, which is required to
compare against GPT-2. With that vocabulary it produces the same ids as OpenAI's `tiktoken`.

### Milestones

The current, dependency-ordered plan is [DEVELOPMENT_ROADMAP.md](../DEVELOPMENT_ROADMAP.md). In short:

| Stage | Deliverable | Status |
|---|---|---|
| Engine | tensors, autograd, every op verified against PyTorch and finite differences | done (M1–M2) |
| Model | GPT-2 and Llama-style variants on a module system, AdamW, checkpoints, KV cache | done (M3) |
| GPT-2 parity | BPE tokenizer, GPT-2 vocabulary and 124M weight loader | done: logits match Hugging Face to 3.929e-4, 16/16 greedy tokens |
| Training infrastructure | token shards, resumable sampler, training CLI, gradient accumulation | done (M4) |
| GPU | CUDA backend, then fp16 mixed precision with loss scaling | planned (M7–M8); one GPU training step must match the CPU step |
| Ember | 100M-token smoke run → 1B → 2.5B tokens | planned; val loss and HellaSwag to be reported next to GPT-2 124M on the same data |

## 4. What success looks like (and what it does not)

Honest targets, from `compute-research.md`:

- At ~2.5B training tokens (about 20 tokens per parameter, the
  [Chinchilla](https://arxiv.org/abs/2203.15556) rule of thumb), a plain GPT-2 recipe is expected to reach
  FineWeb-Edu validation loss of roughly **3.35–3.5** and HellaSwag of roughly **27–29%** *(estimate)*.
- The reference points are random guessing at 25%, the original GPT-2 124M at **29.4%**, and llm.c's
  10B-token reproduction at **29.9%**.
- Models such as SmolLM-135M (41.2% HellaSwag) were trained on **600B** tokens, about 240× more. Ember is
  not trying to compete with them, and claiming otherwise would be dishonest.

The headline we are aiming for is: *"matched or approached GPT-2 124M with an engine I wrote myself,
trained on free GPUs, with every component verified against PyTorch."*

A rule the project follows: a PyTorch run may be used **only as a labelled baseline**, never presented as
the Rust result.

## 5. Glossary

| Term | Plain-English meaning |
|---|---|
| **Activation** | Any intermediate value computed during the forward pass. |
| **AdamW** | An optimiser that adapts the step size per parameter using running averages of the gradient and its square. Weight decay is applied separately ("decoupled"). Ch. 5. |
| **All-reduce** | A collective operation in which every GPU ends up with the sum (or mean) of all GPUs' tensors. It is used to average gradients. Ch. 5. |
| **Attention** | A layer in which each position takes a weighted average of other positions' vectors, with weights computed from how well their "query" and "key" vectors match. Ch. 4. |
| **Autograd** | Automatic differentiation: the engine records operations and computes gradients of the loss with respect to every input. Ch. 2. |
| **Backward pass** | Computing gradients from the loss back to the parameters (the chain rule, applied in reverse). |
| **bf16 / fp16 / f32** | 16-bit "brain float", 16-bit IEEE half precision, 32-bit single precision. Ch. 1. |
| **BPE** | Byte-Pair Encoding, a tokenizer that repeatedly merges the most frequent adjacent pair of symbols. |
| **Broadcasting** | Treating a smaller tensor as if it were repeated to match a larger one, e.g. adding a bias `[C]` to `[B,T,C]`. |
| **Causal mask** | It stops a position from attending to future positions, so the model can't "cheat" by looking at the token it must predict. |
| **Checkpoint** | A saved snapshot of everything needed to resume training exactly. |
| **Chinchilla** | A 2022 DeepMind study that found compute-optimal training uses about 20 tokens per parameter. |
| **Contiguous** | Elements stored one after another in memory in the order the shape implies. |
| **Cross-entropy** | The loss $-\log p(\text{correct token})$, averaged over positions. |
| **cuBLAS** | NVIDIA's tuned linear-algebra library (matrix multiplication). |
| **cudarc** | A Rust crate that wraps the CUDA driver, NVRTC, cuBLAS and NCCL. |
| **Embedding** | A lookup table that maps each token id (or position) to a learned vector. |
| **Epoch** | One full pass over the dataset. Ember trains for less than one epoch of FineWeb-Edu's `sample-10BT`. |
| **FLOP** | One floating-point operation (an add or a multiply). |
| **GELU** | A smooth activation function, roughly "x if positive, ~0 if negative". |
| **Gradient** | The vector of partial derivatives. It points in the direction in which the loss grows fastest. |
| **Gradient accumulation** | Summing gradients over several micro-batches before one optimiser step, to simulate a larger batch. |
| **Golden test** | A test that compares Ferrite's outputs and gradients with values saved from PyTorch. |
| **HellaSwag** | A 4-way multiple-choice benchmark of commonsense sentence completion. Ch. 8. |
| **Kernel** | A function that runs on the GPU across thousands of threads. |
| **KV cache** | During generation, stored attention keys/values of past tokens, so they aren't recomputed. |
| **LayerNorm** | Normalises each vector to mean 0 and variance 1, then applies a learned scale and shift. |
| **Logits** | Raw, unnormalised scores, one per vocabulary entry. Softmax turns them into probabilities. |
| **Loss scaling** | Multiplying the loss by a large factor before backward in fp16, so small gradients don't underflow to zero. |
| **MFU** | Model FLOPs Utilisation: the share of the GPU's peak FLOP/s that goes into useful model maths. |
| **Micro-batch** | The batch that fits in GPU memory at once. |
| **NVRTC** | NVIDIA's runtime compiler: it compiles CUDA C source into a GPU kernel while the program runs. |
| **Parameter** | A learned number (weight or bias). |
| **Perplexity** | $e^{\text{loss}}$: roughly, "how many tokens the model is choosing between". |
| **Pre-LN** | Applying LayerNorm *before* each sub-layer, inside the residual branch. This is the GPT-2 style. |
| **Residual stream** | The running vector $x$ that every block reads from and adds to. |
| **safetensors** | A simple, safe file format for tensors (a JSON header followed by raw bytes). |
| **Softmax** | It turns a vector of scores into probabilities: $e^{z_i}/\sum_j e^{z_j}$. |
| **Stride** | How many elements to skip in memory to move one step along a dimension. |
| **Tape** | The recorded list of operations from the forward pass, replayed in reverse for backward. (Ferrite has no separate tape: the graph is stored in the tensors themselves; ch. 2 §6.) |
| **Token** | A unit of text (often part of a word) with an integer id. |
| **Weight tying** | Using the same matrix for the input embedding and the output projection. |

## 6. Primary sources

These are the primary sources the guide relies on:

- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) — https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Ba, Kiros, Hinton, *Layer Normalization* (2016) — https://arxiv.org/abs/1607.06450
- Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)* (2016) — https://arxiv.org/abs/1606.08415
- Kingma & Ba, *Adam* (2014) — https://arxiv.org/abs/1412.6980
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW, 2017) — https://arxiv.org/abs/1711.05101
- Micikevicius et al., *Mixed Precision Training* (2017) — https://arxiv.org/abs/1710.03740
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020) — https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal LLMs* (Chinchilla, 2022) — https://arxiv.org/abs/2203.15556
- Zellers et al., *HellaSwag* (2019) — https://arxiv.org/abs/1905.07830
- Karpathy, llm.c — https://github.com/karpathy/llm.c (GPT-2 reproduction discussion: https://github.com/karpathy/llm.c/discussions/481)
- Karpathy, nanoGPT — https://github.com/karpathy/nanoGPT
