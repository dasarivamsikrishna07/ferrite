# Projects 3 and 4: Ferrite (a transformer from scratch in Rust) and Ember (a ~100M SLM trained with it)

Written 2026-12-22. Compute facts and sources: docs/compute-research.md (every number there is cited or
marked ESTIMATE/UNVERIFIED).

## Why this is worth the time
RepoScope and IncidentLens show that you can *use* LLMs well. Ferrite and Ember show that you understand
what's inside one: tensors, backprop, attention, optimisers, numerics, GPU kernels, data pipelines and
evaluation. Very few candidates at 1–3 years have trained a language model end to end with their own engine.

| | Ferrite (project 3) | Ember (project 4) |
|---|---|---|
| What | A tensor library with reverse-mode autograd, GPT blocks, AdamW and a BPE tokenizer, written from scratch in Rust; CPU first, then a CUDA backend | A GPT-2-small-shaped model (124M params, or an 8-layer variant at 96.1M to stay ≤100M) trained with Ferrite on free Kaggle GPUs |
| Proof it works | Every op's forward output and gradient matches PyTorch to a tolerance; a tiny model trains on this laptop's CPU | Validation loss and HellaSwag vs the real GPT-2 124M on the same held-out data; published to the Hugging Face Hub |
| Free resources | This laptop (CPU) | Kaggle T4 x2 (~30 GPU-h/week), Modal $30/month and Lightning credits as top-ups, HF Hub for checkpoints and the model |

## Ferrite architecture
```
ferrite/ (cargo workspace)
├── ferrite-core   Tensor (f32, shape, contiguous storage), define-by-run autograd tape,
│                ops with hand-written backward passes, CPU kernels (rayon, cache-blocked matmul)
├── ferrite-nn     Linear, Embedding, LayerNorm, causal self-attention, MLP (GELU), GPT, AdamW,
│                cosine LR schedule, gradient clipping, checkpoint save/load (safetensors)
├── ferrite-tok    byte-level BPE: trainer + encoder/decoder; can also load the GPT-2 vocabulary
├── ferrite-cuda   (phase 2) cudarc: cuBLAS(Lt) matmuls in fp16 with fp32 accumulation, NVRTC kernels
│                ported from llm.c (layernorm, gelu, softmax, attention, cross-entropy, AdamW)
└── reference/   Python + PyTorch scripts that write golden tensors (inputs, outputs, gradients)
                 that the Rust tests must match
```

### Correctness strategy (the part interviewers probe)
1. **Golden tests vs PyTorch:** for every op and for one whole GPT block, PyTorch writes inputs, outputs and
   gradients to a safetensors file. Rust loads them and compares with max abs/rel error tolerances.
2. **Finite-difference gradient checks** on small random shapes (f64 path for the check).
3. **Overfit one batch** before every long run: loss must go to roughly 0.
4. **Same weights, same logits:** load GPT-2 124M's real weights into Ferrite and compare logits with Hugging Face's
   implementation. That proves the architecture is exactly GPT-2.
5. In phase 2, every CUDA kernel is tested against the CPU engine, which is the reference.

### Milestones (Ferrite, about 4 weeks part-time)
| Week | Deliverable | Done when |
|---|---|---|
| 1 | Tensor + autograd + elementwise, matmul, reductions, softmax, layernorm, GELU, embedding, cross-entropy | all golden + finite-difference tests pass |
| 2 | GPT model, AdamW, a training loop on TinyStories (character or BPE), a sampler with KV cache | a ~1–5M model writes coherent short stories on this laptop |
| 3 | BPE tokenizer trainer + GPT-2 vocab loader; load GPT-2 124M weights | logits match HF GPT-2 to ~1e-4 |
| 4 | ferrite-cuda: cuBLAS matmul + llm.c-style kernels, fp16 mixed precision, loss scaling | a GPU training step matches the CPU step; tokens/s measured on Kaggle T4 |

## Ember plan
- **Model:** 12 layers, width 768, 12 heads, context 1024, vocab 50304 (GPT-2 BPE padded), tied embeddings: 124M
  total, about 85M non-embedding. The ≤100M variant keeps width 768 and uses **8 layers = 96.1M** (9 layers is already 103.2M: each block adds 12·C² + 13·C = 7,087,872 params). Pick between them once the tokens/s are measured.
- **Data:** FineWeb-Edu `sample-10BT` (ODC-By), pre-tokenized into uint16 shards (about 6 GB for 3B tokens), stored as
  a Kaggle dataset / HF dataset repo.
- **Training:** fp16 + fp32 master weights + dynamic loss scaling; 256k–512k tokens per step; AdamW + cosine;
  2×T4 data parallel. Checkpoints every ~30 min (weights, optimiser state, data position, RNG) pushed to a private HF repo,
  so 12-hour Kaggle sessions chain into a multi-week run.
- **Milestones:** 100M-token smoke run → 1B → 2.5B (Chinchilla-ish for 124M).
- **Evaluation:** validation loss on a held-out FineWeb-Edu shard for our model *and* GPT-2 124M; HellaSwag
  (random 25%, GPT-2 124M 29.4%, llm.c's 10B-token reproduction 29.9%); a sample gallery. Honest expectations:
  at 1–3B tokens we are competing with GPT-2 124M, not SmolLM-135M (600B tokens, HellaSwag 41.2).
- **Ship:** model card + weights on the HF Hub, an int8-quantised CPU inference binary, a small demo Space.

## Risks and fallbacks
| Risk | Mitigation |
|---|---|
| Rust GPU throughput 3–5× below PyTorch, so 2.5B tokens takes too long | Profile first; ship at 1B tokens and the 8-layer model; Modal credits; publish the honest tokens/s |
| Kaggle has no Rust/nvcc | Build the binary locally or in CI for Linux; cudarc loads CUDA libs at runtime and NVRTC compiles kernels at runtime |
| fp16 instability on T4 (no bf16 hardware) | fp32 master weights, dynamic loss scaling, a first run in fp32 |
| Silent gradient bugs | golden tests, gradient checks, overfit-one-batch gate before every long run |
| Kaggle quota changes | checkpoints on the HF Hub make the run portable to any GPU |

Fallbacks for the GPU engine, in order: our own cudarc backend → Candle 0.11 tensors for the GPU path → Burn.
A PyTorch run may be used only as a labelled baseline, never presented as the Rust result.

## Schedule with the other projects
RepoScope (weeks 1–5, in progress) → Ferrite (weeks 6–9) → Ember training runs in the background on Kaggle
(weeks 10–13) while IncidentLens is built (weeks 10–15). DSA continues daily throughout.
