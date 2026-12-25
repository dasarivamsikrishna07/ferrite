# Architecture

**The detailed, diagrammed version is in [architecture/README.md](architecture/README.md).** It covers the
system, the model, a block, attention, autograd, training, checkpoints, the KV cache, the tokenizer and verification. This page is the short map and the
plan for growth.

## Crates today

```mermaid
flowchart LR
    core["ferrite-core<br/>Tensor, autograd, ops, CPU kernels, safetensors"]
    nn["ferrite-nn<br/>Module trait, layers, GPT / Llama-style model,<br/>AdamW, checkpoints, KV cache, HF loader"]
    tok["ferrite-tok<br/>byte-level BPE (GPT-2 exact), trainer"]
    cuda["ferrite-cuda (feature cuda)<br/>driver API, NVRTC kernels, cuBLAS SGEMM;<br/>not yet wired into autograd"]
    ref["reference/ (Python)<br/>PyTorch golden files"]
    nn --> core
    nn -. dev-dependency .-> tok
    ref -. golden files .-> core
    ref -. golden files .-> nn
    cuda -. dev-dependency: CPU reference .-> core
```

| Concern | Where it lives |
|---|---|
| tensor storage, autograd graph | `ferrite-core/src/tensor.rs` |
| differentiable ops and backward passes | `ferrite-core/src/ops.rs` (binary ops, matmul, norms, attention pieces, losses) and `ferrite-core/src/ops_ext.rs` (unary ops, axis reductions, concat, index_select, gather) |
| broadcasting rules and index arithmetic | `ferrite-core/src/broadcast.rs` |
| error types (`ShapeError`, `AutogradError`) | `ferrite-core/src/error.rs` |
| CPU kernels (matmul, softmax, norms) | `ferrite-core/src/kernels.rs` |
| `Module` trait: parameter names, counts, freezing | `ferrite-nn/src/module.rs` |
| layers (`Linear`, `Embedding`, norms, MLPs, attention) | `ferrite-nn/src/layers.rs` |
| model (`Config`, `Arch`, `Block`, `Gpt`, sampling) | `ferrite-nn/src/gpt.rs` |
| inference with a KV cache | `ferrite-nn/src/kv_cache.rs` |
| optimizer, LR schedule, clipping | `ferrite-nn/src/optim.rs` |
| checkpoints | `ferrite-nn/src/checkpoint.rs` |
| Hugging Face GPT-2 loading | `ferrite-nn/src/hf.rs` |
| tokenizer | `ferrite-tok/src/` |
| token shards, manifest, sampler | `ferrite-data/src/` |
| training CLI | `ferrite-train/src/` |
| CUDA: FFI, device memory/streams/events, NVRTC kernels, cuBLAS GEMM (behind the `cuda` feature) | `ferrite-cuda/src/` (design: [guide/07-gpu.md §7](guide/07-gpu.md)) |

## Growth rules
- **No empty crates:** a new crate is created only when there is working code for it.
  - `ferrite-cuda` arrived with M7 step 1 (2026-12-25), compiled and tested on a Kaggle T4. Its GPU code
    is behind the `cuda` feature, so the default build and CI need no CUDA toolkit.
- **Separate concerns:** model architecture, training infrastructure, data, hardware backends and inference stay apart.
- **Each architecture family gets its own module:** Mamba/SSM will not be squeezed into the attention abstractions.
- **The CPU backend stays the correctness reference** for any future device backend.
