# Ferrite

**A GPT-style transformer, its autograd engine, and its tokenizer, written from scratch in Rust,
and checked number-for-number against PyTorch.**

Ferrite is the foundation for **Ember**, a ~96–124M-parameter language model to be trained on free
GPUs (Kaggle T4s). Nothing here wraps an ML framework: tensors, reverse-mode autodiff, every
backward pass, the GPT-2 architecture, AdamW, checkpoints and the byte-level BPE tokenizer are all
implemented in this repository. PyTorch appears only in `reference/`, as the answer key.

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
| Every op's forward **and** backward matches PyTorch | 45/45 golden cases (`cargo test -p ferrite-core --test golden`), each within its own measured f32-vs-f64 tolerance |
| The whole GPT matches PyTorch | `gpt_tiny`: loss 5.185013 vs 5.185013; worst parameter-gradient error 1.45e-6 (relative to tensor max) |
| The PyTorch reference itself is right | reference GPT matches Hugging Face `GPT2LMHeadModel` to < 1e-10 in f64 (`reference/verify_hf_gpt2.py`) |
| Gradients are correct independently of PyTorch | finite-difference gradchecks on every op; worst relative error 4.8e-5 |
| GPT-2 small shape is exact | 124,439,808 parameters at vocab 50,257 (same as OpenAI's GPT-2) |
| The model can learn | overfits one batch: loss 3.035 → 0.024 |
| Training resumes **bit-identically** after a crash | `tests/checkpoint.rs`: stop, reload into a fresh process, continue → identical losses and weights |
| The tokenizer is GPT-2's tokenizer | identical ids to `tiktoken` on 29 edge cases and on 22.5 MB of TinyStories (5,532,654 tokens) |
| **Runs OpenAI's GPT-2 124M** | with the real weights, logits match Hugging Face `GPT2LMHeadModel` to 3.9e-4 (allowed: 10× PyTorch's own f32-vs-f64 error, 1.2e-3) on a 17-token prompt, through both the full forward and the KV cache; the 16-token greedy continuation is identical (`tests/gpt2_weights.rs`) |
| KV-cache generation is exact | cached logits are bit-identical to the full forward at every position (prefill, one token at a time, and mixed), and `generate` returns the same tokens as the uncached loop, greedy and sampled, including past the context window (`tests/kv_cache.rs`) |

Numbers come from the test suite on an i5-1235U laptop (12 threads, no GPU). Nothing in this table is
an estimate.

## Crates

| crate | what it is |
|---|---|
| [`ferrite-core`](ferrite-core) | `Tensor` (f32, row-major) with define-by-run reverse-mode autograd. Ops: add, mul (broadcast), matmul (batched), permute/transpose/reshape/narrow, sum, mean, softmax, causal softmax, GELU, LayerNorm, embedding, fused cross-entropy. Rayon CPU kernels; safetensors I/O. |
| [`ferrite-nn`](ferrite-nn) | GPT-2 (pre-LayerNorm, tied embeddings, GPT-2 initialisation), AdamW with decoupled weight decay, warmup + cosine LR, global-norm clipping, sampling (temperature, top-k), resumable checkpoints, KV-cache inference, a loader for Hugging Face GPT-2 `model.safetensors`. |
| [`ferrite-tok`](ferrite-tok) | Byte-level BPE: exact GPT-2 encoding (154 MB/s on 12 threads), a deterministic trainer, and a from-scratch pre-tokenizer validated against the GPT-2 regex. See its [README](ferrite-tok/README.md). |
| [`reference/`](reference) | PyTorch scripts that generate the golden test files and cross-check them against Hugging Face. |

## Quick start

```bash
cargo test --workspace --release          # all tests, including the PyTorch golden files

# train a small character-level GPT on any text file (CPU, resumable)
cargo run -p ferrite-nn --release --example train_char -- my_text.txt --steps 3000 --out runs/demo
# stop it any time; the same command continues from the last checkpoint

# generation speed with and without the KV cache (random weights; both must give the same tokens)
cargo run -p ferrite-nn --release --example bench_generate
```

To run OpenAI's GPT-2 124M, download Hugging Face's
[`model.safetensors`](https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors)
(548 MB) to `ferrite-nn/testdata/gpt2/model.safetensors` (or set `FERRITE_GPT2_WEIGHTS`), then:

```bash
cargo run -p ferrite-nn --release --example generate_gpt2 -- "The meaning of life is"
reference/.venv/Scripts/python.exe reference/make_gpt2_logits.py      # golden logits from Hugging Face
cargo test -p ferrite-nn --release --test gpt2_weights -- --nocapture  # ferrite vs those logits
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
2. **Golden files from PyTorch**: inputs, outputs and gradients for 45 cases, including the nasty
   ones (softmax at +1000 offsets, LayerNorm on near-constant rows, repeated embedding ids).
   Tolerances are not guessed: each file stores PyTorch's own f32-vs-f64 error, and the test allows 10×
   that.
3. **A whole-model golden file** (`gpt_tiny`): loss and every parameter's gradient.
4. **The reference checked against Hugging Face**, so "matches the reference" means "matches GPT-2".
5. **Training checks**: overfit one batch; bit-identical resume.

Details in [docs/guide/06-verification.md](docs/guide/06-verification.md).

## Documentation

**[Architecture](docs/architecture/README.md)** is the map, with diagrams drawn from the code: the
system, the GPT model with exact GPT-2 parameter counts, a transformer block, attention shape by shape,
autograd on a worked example, the training step, checkpoints, the KV cache, the tokenizer and the
verification chain.

[![Ferrite system overview](docs/architecture/diagrams/system.svg)](docs/architecture/README.md)

[`docs/guide/`](docs/guide) is a 10-chapter guide written for someone new to the topic:
tensors and strides → autograd → **derivations of every backward pass** → the transformer →
training → verification → GPUs → evaluation → interview Q&A. [`docs/ember/`](docs/ember) holds the
plan for the language model: architecture, the compute budget on free GPUs, and milestones.

## Status and roadmap

- [x] Tensor + autograd, all ops needed for GPT-2, verified against PyTorch
- [x] GPT-2 model, AdamW, schedule, clipping, checkpoints, sampling
- [x] Exact GPT-2 BPE tokenizer and trainer
- [x] CPU training demo (char-level)
- [x] KV cache for generation (exact, see above; `--example bench_generate` measures the speed-up)
- [x] Load OpenAI's GPT-2 124M weights and match Hugging Face logits (see above)
- [ ] CUDA backend (cudarc + cuBLAS + fused kernels), mixed precision (fp16 + fp32 master weights)
- [ ] **Ember**: train on FineWeb-Edu on Kaggle T4s, evaluate on HellaSwag and val loss vs GPT-2

## License

MIT, see [LICENSE](LICENSE).
