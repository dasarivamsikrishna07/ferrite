# Ferrite

**A GPT-style transformer, its autograd engine, and its tokenizer, written from scratch in Rust,
and checked number-for-number against PyTorch.**

Nothing here wraps an ML framework: tensors, reverse-mode autodiff, every backward pass, the
transformer layers, AdamW, checkpoints and the byte-level BPE tokenizer are all implemented in this
repository. PyTorch appears only in `reference/`, as the answer key. Ferrite is also the planned
engine for **Ember**, a GPT-2-small-sized language model to be trained on free Kaggle T4 GPUs
([plan](docs/ember/DESIGN.md)). Ember is at the planning stage, and Ferrite runs on the CPU only today.

```
  text ──► ferrite-tok ──► token ids ──► ferrite-nn (GPT) ──► logits ──► loss
            BPE, exact        │            built on                        │
            GPT-2 match       │            ferrite-core:                   │
                              │            tensors + autograd ◄──── backward
                              └──────────────────────────────────────────────┘
```

## What is verified today

| claim | evidence |
|---|---|
| Every op's forward **and** backward matches PyTorch | 134 op cases (`cargo test -p ferrite-core --test golden`), each within its own measured f32-vs-f64 tolerance; the test fails if any case listed in `reference/golden/MANIFEST.txt` did not run |
| The whole GPT matches PyTorch | `gpt_tiny`: loss 5.185013 vs 5.185013; worst parameter-gradient error 1.45e-6 (relative to tensor max) |
| The Llama-style variant matches PyTorch | `llama_tiny` (RMSNorm, RoPE, SwiGLU, grouped-query attention, no biases): loss 5.617758, equal to PyTorch; worst gradient error 1.13e-6 |
| The PyTorch reference itself is right | reference GPT matches Hugging Face `GPT2LMHeadModel` to < 1e-10 in f64 (`reference/verify_hf_gpt2.py`) |
| Gradients are correct independently of PyTorch | finite-difference gradchecks on every op (`ferrite-core/tests/gradcheck.rs`) |
| **Runs OpenAI's GPT-2 124M** | with the real weights, logits match Hugging Face `GPT2LMHeadModel` to **3.929e-4** (allowed: 10× PyTorch's own f32-vs-f64 error) through both the full forward and the KV cache; **16/16** greedy tokens identical (`tests/gpt2_weights.rs`) |
| GPT-2 small shape is exact | 124,439,808 parameters at vocab 50,257 (same as OpenAI's GPT-2) |
| The model can learn | every architecture variant overfits one batch (`tests/gpt.rs`) |
| Training resumes **bit-identically** after a crash | `tests/checkpoint.rs`: stop, reload into a fresh process, continue → identical losses and weights |
| KV-cache generation is exact | cached logits are bit-identical to the full forward at every position, and `generate` returns the same tokens as the uncached loop, greedy and sampled, including past the context window (`tests/kv_cache.rs`) |
| Bad states fail loudly instead of silently | modifying a tensor saved for backward is an error (version counters); NaN/Inf gradients skip the optimizer step; wrong-shaped weights are rejected before anything is written |
| The tokenizer is GPT-2's tokenizer | identical ids to `tiktoken` on 29 edge cases (in CI) and on 22.5 MB of TinyStories, 5,532,654 tokens (local run; the corpus is not in the repo) |

Numbers come from the test suite on an i5-1235U laptop (12 threads, no GPU). Nothing in this table is
an estimate. Current test count: **160 passed, 1 ignored** (`cargo test --workspace --release`; the
ignored test needs the 548 MB GPT-2 weights, see below). Status of every feature, with evidence:
[docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

## Experiment 01: which modern upgrades matter at small scale?

A controlled ablation run on Ferrite itself: 0.82M-parameter character-level models, 2,500 steps,
the GPT-2 baseline with 3 seeds and each variant with one.

| model | final val loss (nats/char) |
|---|---|
| GPT-2 baseline (mean of 3 seeds; spread 0.018) | 1.264 |
| Llama-style (RMSNorm + RoPE + SwiGLU + GQA, no biases) | **1.083** |

RoPE (−0.111) and SwiGLU (−0.097) account for most of the gain; RMSNorm and GQA are within the
baseline's seed noise. Full write-up, raw logs and the script that regenerates every number:
[docs/experiments/01-modern-upgrades.md](docs/experiments/01-modern-upgrades.md).

## Crates

| crate | what it is |
|---|---|
| [`ferrite-core`](ferrite-core) | `Tensor` (f32, row-major) with define-by-run reverse-mode autograd and version counters. Ops: add/sub/mul/div with NumPy broadcasting, matmul (batched) and `matmul_t`, permute/transpose/reshape/narrow/concat, sum/mean (whole tensor or one dim), max/argmax over a dim, exp/log/relu/sigmoid/tanh/neg/sqrt, softmax, causal softmax, GELU, SiLU, LayerNorm, RMSNorm, RoPE, repeat_interleave, embedding, index_select, gather, fused cross-entropy (plain and masked). Rayon CPU kernels; safetensors I/O. |
| [`ferrite-nn`](ferrite-nn) | A `Module` trait with dotted parameter names and freezing by prefix; layers (`Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, GELU and SwiGLU MLPs, causal self-attention with GQA and RoPE); a GPT built from them, GPT-2 by default with Llama-style switches (`Arch`). AdamW (decoupled weight decay, per-parameter steps, skips frozen parameters), warmup + cosine LR, global-norm clipping with non-finite detection, sampling (temperature, top-k), resumable checkpoints, KV-cache inference, a loader for Hugging Face GPT-2 `model.safetensors`. |
| [`ferrite-tok`](ferrite-tok) | Byte-level BPE: exact GPT-2 encoding (154 MB/s on 12 threads), a deterministic trainer, and a from-scratch pre-tokenizer validated against the GPT-2 regex. See its [README](ferrite-tok/README.md). |
| [`reference/`](reference) | PyTorch scripts that generate the golden test files and cross-check them against Hugging Face. |

## Quick start

```bash
cargo test --workspace --release          # all tests, including the PyTorch golden files
cargo test -p ferrite-core --test golden  # just the PyTorch golden cases

# train a small character-level GPT on any text file (CPU, resumable)
cargo run -p ferrite-nn --release --example train_char -- my_text.txt --steps 3000 --out runs/demo
# stop it any time; the same command continues from the last checkpoint
# add --llama for RMSNorm + RoPE + SwiGLU + no biases, or --kv-heads N for grouped-query attention

# generation speed with and without the KV cache (random weights; both must give the same tokens)
cargo run -p ferrite-nn --release --example bench_generate
```

To run OpenAI's GPT-2 124M, download Hugging Face's
[`model.safetensors`](https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors)
(548 MB) to `ferrite-nn/testdata/gpt2/model.safetensors` (or set `FERRITE_GPT2_WEIGHTS`), then:

```bash
cargo run -p ferrite-nn --release --example generate_gpt2 -- "The meaning of life is"
reference/.venv/Scripts/python.exe reference/make_gpt2_logits.py      # golden logits from Hugging Face
cargo test -p ferrite-nn --release --test gpt2_weights -- --ignored --nocapture  # ferrite vs those logits
```

**Example run** (0.82M-parameter character model on 1.7 MB of Django documentation, CPU only,
3,000 steps in 2.0 h, resumed once after the process was killed):

| step | 1 | 500 | 1,000 | 2,000 | 3,000 |
|---|---|---|---|---|---|
| val loss | 4.592 | 2.139 | 1.640 | 1.317 | **1.217** |

Sample at step 3,000 (it learned reStructuredText, `>>>` doctest blocks and Django class paths, not
yet meaning):

```
So class-based fields to this instances data values a could context:

.. code-block:: pycon

    >>> from django.forms import version
    >>> elset.create_exclude()
```

`train_char` writes `runs/<name>/log.csv` (loss curve), `samples.txt` (a generated sample every
checkpoint), `best.safetensors` and `ckpt.safetensors`.

Requires Rust 1.88+. `.cargo/config.toml` builds for the local CPU (`target-cpu=native`) for AVX2/FMA.

## How correctness is established

Writing backward passes by hand is where from-scratch frameworks quietly go wrong, so every layer is
checked by something that does not share its code:

1. **Finite differences** for each op (`ferrite-core/tests/gradcheck.rs`).
2. **Golden files from PyTorch**: inputs, outputs and gradients for 134 op cases, including the nasty
   ones (softmax at +1000 offsets, LayerNorm on near-constant rows, repeated embedding and gather
   indices, ties in `max`, fully masked cross-entropy rows). Tolerances are not guessed: each file
   stores PyTorch's own f32-vs-f64 error, and the test allows 10× that. A manifest makes a missing or
   skipped case a failure, not a silent pass.
3. **Whole-model golden files** (`gpt_tiny`, `llama_tiny`): loss and every parameter's gradient.
4. **The reference checked against Hugging Face**, so "matches the reference" means "matches GPT-2",
   and then the real GPT-2 124M weights checked end to end.
5. **Training checks**: overfit one batch; bit-identical resume; KV cache equal to the full forward.

Details in [docs/guide/06-verification.md](docs/guide/06-verification.md).

## Documentation

**[Architecture](docs/architecture/README.md)** is the map, with diagrams drawn from the code: the
system, the GPT model with exact GPT-2 parameter counts, a transformer block, attention shape by shape,
autograd on a worked example, the training step, checkpoints, the KV cache, the tokenizer and the
verification chain.

[![Ferrite system overview](docs/architecture/diagrams/system.svg)](docs/architecture/README.md)

[`docs/guide/`](docs/guide/00-README.md) is a 10-chapter guide written for someone new to the topic:
tensors and strides → autograd → **derivations of every backward pass** → the transformer →
training → verification → GPUs → evaluation → interview Q&A. [`docs/ember/`](docs/ember) holds the
plan for the language model: architecture, the compute budget on free GPUs, and milestones.

## Status and roadmap

Done (details and evidence in [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)):

- [x] Tensor engine and autograd: broadcasting, axis reductions, unary ops, concat, gather, verified against PyTorch
- [x] GPT-2 and Llama-style models built from a `Module` system with parameter freezing
- [x] AdamW, schedule, clipping, non-finite-gradient protection, bit-identical checkpoints, sampling
- [x] Exact GPT-2 BPE tokenizer and trainer
- [x] KV cache for generation (exact; `--example bench_generate` measures the speed-up)
- [x] Load OpenAI's GPT-2 124M weights and match Hugging Face logits
- [x] Experiment 01: modern-upgrade ablation on CPU
- [x] Data pipeline (`ferrite-data`: token shards, manifest, resumable sampler) and `ferrite-train` CLI with gradient accumulation; TinyStories V2 tokenized (552.5M train tokens, 26.6 s)

Next, in dependency order ([DEVELOPMENT_ROADMAP.md](docs/DEVELOPMENT_ROADMAP.md)):

- [ ] A first 5–10M-parameter model on TinyStories (training on CPU now), and a CPU benchmark harness
- [ ] A small Python-code model (data choice in [docs/ember/code-data.md](docs/ember/code-data.md))
- [ ] CUDA backend, tested for CPU/GPU parity on a real T4, then FP16 mixed precision
- [ ] LoRA and other parameter-efficient fine-tuning; inference features (top-p, EOS, batching)

## License

MIT, see [LICENSE](LICENSE).
