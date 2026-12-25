# 07 — GPUs: how they execute, and how Ferrite plans to use one

Ferrite's CPU engine is the correct, readable reference. Training 124M parameters on billions of tokens
needs a GPU. This chapter explains what makes GPUs fast, which parts of a transformer are limited by
compute and which by memory, and the plan for `ferrite-cuda` (milestone M7 in the
[roadmap](../DEVELOPMENT_ROADMAP.md)).

> **Status (2026-12-25, M7 step 2):** the `ferrite-cuda` crate (device memory, streams, events,
> NVRTC-compiled kernels and cuBLAS SGEMM, §7.1) is connected to autograd behind ferrite-core's `cuda`
> feature: tensors and model parameters can live on a GPU, and every op the GPT-2 and Llama-style
> models use runs there forward and backward, checked against the CPU path and the PyTorch goldens on
> a Kaggle T4 (§7.2). The optimizer and gradient clipping still run on the host, so a full training
> step is ~10× faster than the CPU, not the ~65× of forward plus backward. Figures in §§1–6 and 8 that
> are not in §7.1 or §7.2 are estimates or vendor numbers.

### The measured target environment

A CPU-only smoke test of Ferrite on Kaggle's T4 accelerator (2026-12-24, recorded in
[IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md#kaggle-t4-environment-check-2026-12-24)) recorded the
environment M7 will target. The GPUs were present but unused, since there is no backend to use them:

| Item | Measured |
|---|---|
| GPU | 2 × Tesla T4, 15,360 MiB each, compute capability 7.5 (`sm_75`) |
| Driver | 580.178.04 |
| CUDA toolkit | `nvcc` 13.0; `libcublas`/`libcublasLt` 13.1, `libcudart` 13.0 and `libnvrtc` 13.0 present |
| CPU / RAM | 4 vCPU Intel Xeon @ 2.00 GHz, 31 GB |
| OS / Rust | Ubuntu 24.04.5; `rustc 1.101.0` (rustup stable) |
| Ferrite on that CPU | full test suite passed (at an earlier commit: 104 passed, 1 ignored); build plus tests 184 s |

GPU and internet access needed a phone-verified Kaggle account; an earlier run on an unverified account
got neither.

## 1. CPU vs GPU in one picture

A CPU has a few powerful cores, each with big caches and clever logic to run *one* thread fast. A GPU
has thousands of simple lanes that run the *same* instruction on different data and hide memory latency
by switching between many threads.

| | Laptop CPU (typical) | NVIDIA T4 |
|---|---|---|
| Parallel units | ~8–16 cores (with SIMD lanes) | 40 streaming multiprocessors (SMs), 2,560 CUDA cores, 320 tensor cores |
| Peak f32 | hundreds of GFLOP/s | 8.1 TFLOP/s |
| Peak fp16 (tensor cores) | — | 65 TFLOP/s |
| Memory bandwidth | ~50–100 GB/s | 320 GB/s (16 GB GDDR6) |
| Power | — | 70 W |

T4 numbers are from [NVIDIA's T4 page](https://www.nvidia.com/en-us/data-center/tesla-t4/). The SM count
(40) is from the [Turing architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)
(Table 5, which also gives the peak figures at the 1,590 MHz boost clock). The cache sizes below are from
the whitepaper, the CUDA Turing Tuning Guide and the T4 microbenchmark study by
[Jia et al., 2019](https://arxiv.org/abs/1903.07486).

## 2. How a GPU executes a kernel

A **kernel** is a function launched over a **grid** of **thread blocks**. Each block runs on one SM,
and an SM can host several blocks at once.

```
grid ──► block (0,0)  block (1,0)  …        (blocks are scheduled onto SMs)
            │
            └─► threads 0..255, executed in WARPS of 32
                 warp 0: threads 0–31 run the same instruction in lockstep (SIMT)
                 warp 1: threads 32–63 …
```

Key ideas:

- **Warps (32 threads)** are the unit of execution. If threads in a warp take different branches of an
  `if`, the warp runs both paths one after the other (**divergence**). Kernels avoid data-dependent
  branches inside a warp.
- **Latency hiding.** A memory read takes hundreds of cycles. Instead of waiting, the SM switches to
  another warp that is ready. Having many resident warps (**occupancy**) keeps the arithmetic units
  busy.
- **Warp-level reductions.** Threads in a warp can exchange registers directly (warp shuffles).
  Summing 32 values takes 5 shuffle steps ($\log_2 32$). Softmax, LayerNorm and cross-entropy kernels
  use this for their row reductions.

### The memory hierarchy

| Level | Size (T4, approx.) | Speed | Scope |
|---|---|---|---|
| Registers | 64K × 32-bit per SM | fastest | one thread |
| Shared memory / L1 | up to 64 KB shared (96 KB combined) per SM | ~very fast | one block |
| L2 cache | 4 MB | fast | whole GPU |
| Global memory (GDDR6) | 16 GB | 320 GB/s | whole GPU |
| Host RAM via PCIe | system | ~10–16 GB/s | CPU ↔ GPU |

Two rules follow:

1. **Coalesced access.** When the 32 threads of a warp read 32 consecutive floats, the hardware merges
   them into a few wide transactions. Scattered reads waste bandwidth. Contiguous tensors (chapter 1)
   make coalescing natural.
2. **Keep data on the GPU.** PCIe is ~20× slower than GPU memory. The training loop must upload the
   batch, run the whole forward/backward/optimiser on the device, and copy back only scalars such as the
   loss and grad-norm.

## 3. Compute-bound vs memory-bound: the roofline

Every kernel does some FLOPs and moves some bytes. Its **arithmetic intensity** is FLOPs per byte
moved. The T4 can do $65\times10^{12}$ fp16 FLOP/s but move only $320\times10^9$ bytes/s, so it needs
about **200 FLOPs per byte** to keep the tensor cores busy. Below that, a kernel is limited by memory
bandwidth, not by arithmetic.

**Worked example (estimates):** the MLP's first matmul, `[8192, 768] × [768, 3072]` (B·T = 8192 tokens),
in fp16:

- FLOPs: $2\cdot8192\cdot768\cdot3072 \approx 38.7$ GFLOP.
- Bytes: $2\cdot(8192\cdot768 + 768\cdot3072 + 8192\cdot3072)\approx 68$ MB.
- Intensity ≈ 570 FLOP/byte, so it is **compute-bound**. At a realistic 30 TFLOP/s it takes ≈ 1.3 ms.

The GELU that follows, on the `[8192, 3072]` output:

- ~25M elements, read and written once in fp16: ≈ 100 MB of traffic, only a few dozen FLOPs per element.
- Intensity ≈ 5 FLOP/byte, so it is **memory-bound**. At 320 GB/s it takes ≈ 0.3 ms.

So a "trivial" elementwise op costs **about a quarter of the big matmul next to it**. A transformer has
many such ops (bias adds, GELU, residual adds, LayerNorm, softmax, dropout if used, the AdamW update).
Together they can take a large share of the step time. That is the reason for fusing kernels.

## 4. Matmuls: cuBLAS with fp16 inputs and fp32 accumulation

Almost all of the FLOPs are matmuls: all of the $6N$ term, plus attention's $QK^\top$ and $PV$
(chapter 4 §11). So matmul speed sets the ceiling. Writing a
competitive GEMM kernel is a specialist project in its own right, involving tiling into shared memory,
register blocking, tensor-core `mma` instructions and double buffering. Ferrite doesn't try to beat
NVIDIA here. The plan is to call **cuBLAS / cuBLASLt**, NVIDIA's tuned libraries:

- **Inputs in fp16** halve memory traffic and enable the T4's tensor cores (Turing tensor cores
  support fp16, not bf16).
- **Accumulation in f32.** Each output is a dot product of length $K$ (up to 3072). Summing 3072
  products in fp16 (~3 significant digits, max 65,504) would be inaccurate and could overflow.
  cuBLAS's mixed-precision GEMM (fp16 in, compute type f32) multiplies in fp16 on tensor cores and
  adds in f32.
- **cuBLASLt epilogues** can fold a bias add (and GELU) into the matmul's output write, removing a
  separate memory-bound pass. compute-research lists this as an optimisation once the basic path works.
- **Batched GEMM** (strided batched) handles attention's per-head `QKᵀ` and `PV` over `[B·H]`
  independent `[T,D]` matrices in one call.

Writing *its own* kernels is where Ferrite's "from scratch" value lies (§5). Matmul is the one place where
a vendor library is the right engineering call. The same is true of llm.c and PyTorch.

## 5. Fused kernels

A **fused kernel** does in one pass what would otherwise take several, keeping the intermediates in
registers instead of writing them to global memory and reading them back.

| Fusion | Unfused traffic | Fused |
|---|---|---|
| Softmax + cross-entropy (+ its backward) | logits → probs (write) → loss (read) → grad (read/write) | read logits once, write loss and $\frac{1}{N}(P - \text{onehot})$ directly |
| Residual add + LayerNorm | write $x + f(x)$, read it back for LN | compute the sum and LN statistics in one pass |
| Bias + GELU | separate bias add and GELU passes | in the matmul epilogue or one elementwise kernel |
| AdamW | separate kernels for m, v, bias correction, update, decay | read $\theta, g, m, v$ once, write $\theta, m, v$ once |
| Gradient norm | per-tensor norms then a sum | one reduction over all gradients, then one scale |

The fused softmax + cross-entropy kernel matters most, because the logits `[B·T, 50304]` are the largest
tensor in the model (412M values at B=8, T=1024).

## 6. What llm.c does, and what Ferrite borrows

[llm.c](https://github.com/karpathy/llm.c) by Andrej Karpathy trains GPT-2 in plain C/CUDA, without
PyTorch. Its README reports it as "about 7% faster than PyTorch Nightly". It reproduced GPT-2 124M on
10B FineWeb tokens in about 90 minutes on one 8×A100 80GB node (up to ~60% MFU there). Its example log
from a single A100 40GB shows about **178k tokens/s at 49% MFU**
([discussion #481](https://github.com/karpathy/llm.c/discussions/481)).

Its structure is the template for `ferrite-cuda`:

- One hand-written kernel per non-matmul operation: encoder (embedding) forward/backward, LayerNorm
  forward/backward, GELU forward/backward, softmax / attention helpers, fused classifier
  (softmax + cross-entropy), AdamW, gradient-norm. Roughly 20 kernels in total.
- cuBLAS/cuBLASLt for matmuls.
- Mixed precision with f32 master weights.
- Deterministic kernels where possible (for example, the embedding backward avoids atomics).

The difference: llm.c's default build uses bf16 (`PRECISION=BF16`), which can fail to compile for
pre-Ampere GPUs such as the T4 (`sm_75`), at least with older CUDA toolkits; `PRECISION=FP16` avoids it
([issue #359](https://github.com/karpathy/llm.c/issues/359)). Ferrite targets fp16 + dynamic loss scaling
from the start.

Ferrite plans to put its kernels *behind the same autograd interface* as the CPU engine, so every GPU kernel can
be tested against its CPU twin (chapter 6 §5). llm.c, by contrast, writes forward and backward as one
hand-scheduled sequence with no autograd.

## 7. Raw FFI + NVRTC: CUDA from Rust with no CUDA crates

The original plan used [cudarc](https://github.com/chelsea0x3b/cudarc), a Rust crate wrapping the
driver API, NVRTC and cuBLAS with run-time loading. Ferrite instead declares the few dozen C functions it
needs itself (`extern "C"`, in `ferrite-cuda/src/ffi.rs`), for two reasons: the project takes no
ML/GPU crates, and the Kaggle image turned out to have everything needed to build there (CUDA 13.0
toolkit libraries, rustup's stable `rustc`), so build-anywhere-run-on-Kaggle was not needed.

- **Driver API (`libcuda`), not the runtime (`libcudart`).** The driver API is the lower layer: explicit
  contexts, modules and launches. Ferrite retains the device's *primary* context, the same one the
  runtime and cuBLAS use, so pointers from both are interchangeable.
- **NVRTC** (NVIDIA Runtime Compilation) compiles the kernels' CUDA C++ *source text*, which is embedded in
  the binary (`ferrite-cuda/src/kernels.cu`, `include_str!`), to PTX at start-up for the GPU it finds
  (`compute_75` on a T4: 43,002 bytes of PTX). The driver JIT-compiles the PTX to machine code when the
  module loads. No `nvcc` is involved.
- **cuBLAS** does the matmuls (§4). Only SGEMM (f32) for now; fp16 tensor-core GEMM is M8.
- **Linking is opt-in.** All of this sits behind the `cuda` cargo feature. Without it, the crate builds
  only its device-independent parts (error type, kernel source, the row-major→column-major GEMM mapping),
  so CI and machines without CUDA are unaffected. With it, `build.rs` links `libcublas`/`libnvrtc` from
  `$CUDA_PATH` or `/usr/local/cuda/lib64` (and puts that directory on the rpath) and finds `libcuda`,
  the driver's library, which is *not* in the toolkit. On Kaggle it is in `/usr/local/nvidia/lib64`,
  reached through `LD_LIBRARY_PATH`; the image has no `lib64/stubs` and `ldconfig` does not know it.

```
 Kaggle session (T4 x2): source from a private dataset
 ┌───────────────────────────────────────────────────────────────────────┐
 │ cargo test -p ferrite-cuda --features cuda --release                   │
 │   build.rs: link libcuda (driver), libcublas, libnvrtc                 │
 │   at run time: cuInit → primary context → NVRTC compiles kernels.cu    │
 │                for compute_75 → cuModuleLoadData → launches on a stream│
 └───────────────────────────────────────────────────────────────────────┘
```

### 7.1 What is built (M7 step 1) and what it measured

| Piece | Code |
|---|---|
| raw C declarations | `ferrite-cuda/src/ffi.rs` |
| `Context` (primary context, device info), `Stream`, `DeviceBuffer<T>` (RAII alloc/free, H2D/D2H), `Event` (GPU timing) | `ferrite-cuda/src/device.rs` |
| error type: every failing call becomes `CudaError` with the call and the library's error name | `ferrite-cuda/src/error.rs` |
| NVRTC compile (compiler log in the error) and module loading | `ferrite-cuda/src/nvrtc.rs` |
| kernel source; launch wrappers that check lengths and contexts | `ferrite-cuda/src/kernels.cu`, `ferrite-cuda/src/kernels.rs` |
| row-major GEMM → column-major cuBLAS mapping (tested on the CPU in CI) | `ferrite-cuda/src/gemm.rs` |
| `Blas::gemm`: `cublasSgemm_v2` / `cublasSgemmStridedBatched` | `ferrite-cuda/src/blas.rs` |
| parity tests / benchmark | `ferrite-cuda/tests/parity.rs`, `ferrite-cuda/examples/bench_cuda.rs` |

**Row-major GEMM on a column-major library.** A row-major `[r, c]` buffer read column-major is the
`c × r` transpose. So for `C = A·B` (`A` `[M,K]`, `B` `[K,N]`), cuBLAS is asked for
`Cᵀ = Bᵀ·Aᵀ`: `m = N, n = M, k = K`, first operand `B` (ld `N`), second `A` (ld `K`), `ldc = N`. The
operands swap and nothing moves in memory. `A·Bᵀ` (the tied LM head; attention's `Q·Kᵀ`) passes
`CUBLAS_OP_T` on `B` with ld `K`. Batches use strided-batched GEMM (`[B,M,K]·[B,K,N]`, strides `M·K`,
`K·N`, `M·N`); a shared `B` (a Linear layer over `[B,T,C]`) is folded into one `[B·M, K]·[K, N]` GEMM.

**Kernels.** Elementwise kernels are grid-stride loops with 64-bit indices. Softmax and LayerNorm use one
block per row and block reductions built from warp shuffles (§2). LayerNorm uses two passes (mean, then
the variance of `x − mean`), like the CPU kernel, and also writes the per-row mean and 1/std that its
backward pass will need. The embedding gather cannot report a bad id from inside a kernel without a
sync, so an id ≥ vocab gives a row of NaN. Ids uploaded through `token_ids` are range-checked on the host
and return an error.

**Parity on a Tesla T4** (Kaggle, 2026-12-25, run `ferrite-m7-cuda` version 2, commit `2114a6f`):
`cargo test -p ferrite-cuda --features cuda --release --locked -- --nocapture --test-threads=1` gave
15 passed, 0 failed (6 unit + 9 GPU tests). The largest errors per op over all tested shapes:

| Op | Shapes tested | Max abs error | Max rel error | Tolerance |
|---|---|---|---|---|
| add, mul, scale | n = 1, 7, 1000, 65,537, 1,048,579 | 0 | 0 | bit-exact |
| GELU (inputs σ = 3) | same | 4.8e-7 | 9.7e-5 (near-zero outputs) | 2e-6 + 1e-5·\|ref\| |
| SiLU (σ = 3) | same | 9.5e-7 | 2.7e-7 | 1e-6 + 1e-5·\|ref\| |
| softmax vs f64 | [1,1] … [4, 50304], scale 1 and 0.125 | 1.2e-7 | 2.9e-7 | 1e-8 + 1e-5·\|ref\| |
| softmax vs CPU kernel | same | 2.1e-5 | 8.4e-5 ([4, 50304]) | 1e-7 + (1e-5 + cols·2⁻²³)·\|ref\| |
| LayerNorm out / mean / 1/std | [1,1], [4,7], [17,768], [3,1025], [64,3072] | 7.4e-6 / 8.1e-6 / 6.6e-7 | — | 1e-5 + 1e-4·\|ref\| (mean: 1e-5 + 1e-5·\|ref\|) |
| embedding gather | V×C up to 50,257×13 and 1000×768 | 0 | 0 | bit-exact |
| SGEMM, 12 shapes (plain, Bᵀ, shared-B batched, batched, batched Bᵀ) | 1×1×1 … 255×511×129, 64×768×1000 | 1.4e-4 | — | \|d\| ≤ 1e-5·Σ\|a\|\|b\|; measured ≤ 2.9e-7 |

Two results are worth knowing:

- The first run failed softmax on `[4, 50304]` (the GPT-2 vocabulary width): GPU and CPU differed by
  8e-5 relative. An f64 reference showed the **CPU** kernel was the inaccurate one (8.4e-5 from f64; the
  GPU 2.1e-7). The CPU sums 50,304 exponentials in one serial f32 loop, and that rounding error grows
  with the row length; the GPU's tree reduction keeps it small. The test now uses the f64 reference as
  the strict check and bounds the GPU-vs-CPU difference by the serial-sum error bound.
- Relative GEMM error is large where outputs are near zero (up to 4.9e-3), which is why GEMM is
  judged against Σ|a||b|, the scale of a dot product's rounding error.

**Micro-benchmark** (same session; `cargo run -p ferrite-cuda --features cuda --release --example
bench_cuda`). GPU: CUDA events, 5 warm-up launches, then 5 rounds of 20, best per launch. CPU: Ferrite's
own kernels on the session's 4 vCPUs, median of 3. Every GPU result was checked against the CPU result.

| GEMM (f32) | GPU ms | GPU GFLOP/s | CPU ms | CPU GFLOP/s | Speed-up |
|---|---|---|---|---|---|
| 2048 × 2048 × 2048 | 4.05 | 4,241 | 773 | 22.2 | 191× |
| GPT-2 MLP up, [2048,768]·[768,3072] | 2.24 | 4,323 | 390 | 24.8 | 175× |
| GPT-2 MLP down, [2048,3072]·[3072,768] | 2.20 | 4,390 | 251 | 38.5 | 114× |
| attention Q·Kᵀ, 12 × [1024,64]·[64,1024]ᵀ | 0.32 | 4,976 | 119 | 13.5 | 368× |

| Kernel | GPU ms | GB/s (one read + one write) | CPU ms |
|---|---|---|---|
| GELU, [2048, 3072] | 0.355 | 142 | 74.7 |
| add, [2048, 3072] | 0.328 | 230 | 5.5 |
| softmax rows, [12288, 1024] | 1.196 | 84 | 77.9 |
| LayerNorm, [8192, 768] | 0.771 | 65 | 22.9 |
| embedding, 8192 ids from [50257, 768] | 0.447 | 113 | 5.3 |

Host↔device copies of 64 MiB from pageable memory ran at 4.8 GB/s each way.

What the numbers say:

- f32 SGEMM reaches ~4.2–5.0 TFLOP/s, 52–61% of the T4's 8.1 TFLOP/s f32 peak. The 65 TFLOP/s
  tensor-core figure needs fp16 (M8).
- `add` reaches 230 GB/s, 72% of the 320 GB/s peak, so the elementwise launch path is sound. GELU's
  `tanhf` makes it slower (142 GB/s). Softmax (three passes over the row) and LayerNorm (three reads) are
  well below bandwidth: they are first-cut kernels, and caching the row in shared memory or registers is
  the obvious next optimisation.
- The first run of the same benchmark (kernel version 1, same code) measured GEMM 3,937–5,366 GFLOP/s and
  softmax 1.712 ms best: expect roughly ±10% between sessions.

Raw logs: Kaggle notebook `vamsikrishna00007/ferrite-m7-cuda` (private), version 2; outputs
`test_cuda.log`, `bench_cuda.log`, `env.log`.

### 7.2 Device tensors in autograd (M7 step 2)

Built behind ferrite-core's optional **`cuda`** feature (ferrite-nn forwards it as its own `cuda`
feature). The default build is unchanged and CPU-only: `Device::Cuda` exists there, but `to` /
`move_to` onto it return `DeviceError::NotCompiled`.

| Piece | Code |
|---|---|
| `Device { Cpu, Cuda(i) }`; storage `enum Storage { Cpu(Vec<f32>), Cuda(CudaBuf) }` for data and gradient | `ferrite-core/src/device.rs`, `tensor.rs` |
| per-thread runtime per device: context, stream, cuBLAS handle, NVRTC module, caching allocator | `ferrite-core/src/cuda/mod.rs` |
| GPU forward of each op (returns `None` for CPU operands, so the CPU code path is untouched) | `ferrite-core/src/cuda/ops.rs` |
| GPU backward of each op, same formulas as the CPU backward | `ferrite-core/src/cuda/backward.rs` |
| autograd kernels (27, NVRTC) and their validated launch wrappers | `ferrite-cuda/src/ops.cu`, `ferrite-cuda/src/ops.rs` |
| broadcast / permute index geometry (CPU-tested in CI) | `ferrite-cuda/src/geom.rs` |
| `Aᵀ·B` GEMM for weight gradients | `RowMajorGemmAt` in `ferrite-cuda/src/gemm.rs`, `Blas::gemm_at` |
| `Module::move_to` (put a whole model on a device) | `ferrite-nn/src/module.rs` |

**API.** `t.to(Device::Cuda(0))` returns a copy on the GPU and is differentiable: its backward copies
the gradient back to `t`'s device. `t.move_to(device)` moves a leaf (a parameter) in place for every
handle to it, gradient included; `model.move_to(Device::Cuda(0))` does it for every parameter.
`to_vec()`, `item()` and `grad()` copy to the host (and so wait for the queued GPU work); `data()`
panics on a GPU tensor, since device memory cannot be borrowed as a slice. An op whose operands are on
different devices panics; there are no implicit copies.

**Ops with a GPU forward and backward:** `add`, `sub`, `mul`, `div` (general broadcasting, with the
gradient summed back to each operand's shape), `scale`, `exp`, `log`, `relu`, `sigmoid`, `tanh`,
`neg`, `sqrt`, `gelu`, `silu`, `sum`, `mean`, `sum_dim`, `mean_dim`, `matmul` (2-D, shared-weight and
batched; cuBLAS), `matmul_t`, `permute` / `transpose`, `reshape`, `narrow`, `concat`,
`repeat_interleave`, `softmax`, `causal_softmax`, `layernorm`, `rmsnorm`, `rope`, `embedding`,
`cross_entropy`, `cross_entropy_masked`, and `to` itself. That is every op the GPT-2 and Llama-style
models in ferrite-nn use for training.

**Not on the GPU (at step 2; §7.3 closes these gaps):** `max_dim`, `argmax_dim`, `index_select` and
`gather` panic on GPU tensors with a message naming the op. The optimizer and gradient clipping run on the host: `AdamW::step` and
`clip_grad_norm` read each gradient with `grad()` and write weights with `update_data`, which on a
GPU tensor is a device-to-host copy, the update on the CPU, and a host-to-device copy. It is correct
but slow (measured below). A fused AdamW kernel and an f64 sum of squares for the gradient norm exist
in ferrite-cuda and are tested against the CPU formulas, but they are not wired into ferrite-nn yet.
Generation with the KV cache (and the batched cache and sampling), checkpoint and adapter-file
save/load, and the training and fine-tuning CLIs are CPU-only (not ported or tested on the GPU). LoRA adapters (docs/guide/10-peft.md)
work on the GPU: `Module::move_to` moves them with the model, an adapter attached to a layer on a GPU
is moved to that GPU, and merging folds the adapter into the weight through a host round trip.

**Design points.**

- *Determinism.* No kernel uses atomics. Broadcast-gradient reductions and `sum_dim` give each output
  element to one thread, which sums in a fixed order; full sums are two-stage f64 reductions; the
  embedding backward groups positions by token id on the host (a stable sort) and gives each
  (id, channel) element to one thread that sums that id's positions in order, so no two threads write
  the same gradient element. The same inputs give the same gradients run to run.
- *Rounding.* The NVRTC module is compiled with `--fmad=false`, so `a*b + c` is not contracted into an
  FMA and elementwise results round like the CPU's. In the parity tests the arithmetic ops, the
  layout ops, `sum_dim` and RoPE stayed below 0.1% of their (already tight) tolerances, most of them
  exactly equal; transcendental functions (`expf`, `tanhf`) differ by a few ulp, and GEMMs and long
  reductions by summation order.
- *Memory.* Buffers are recycled through a free list keyed by element count. Everything runs on one
  stream, so a buffer freed while a kernel still reads it can only be reused by later work on the same
  stream, which runs after that kernel. Host-side index uploads (token ids, targets) are kept alive
  until the next synchronisation.
- *Saved values* live on the op's device: softmax keeps (a copy of) its output, LayerNorm its mean and
  1/std, RMSNorm its 1/rms, cross-entropy its probabilities. Version counters work unchanged, so an
  in-place update of a saved GPU tensor makes backward fail as it does on the CPU.

**Verification on a Tesla T4** (Kaggle, 2026-12-25, run `ferrite-m7b-cuda` version 5, commit `1a0b334`,
rustc 1.101.0). All of the following run with `--features cuda` on the GPU:

- every PyTorch golden op case (reference/golden) a second time with the inputs on the GPU, against the
  same PyTorch values and tolerances: 121 of the 134 op cases matched (`all_ops_match_pytorch_on_gpu`);
  the other 13 are the `max_dim`, `index_select` and `gather` cases, which have no GPU implementation;
- the tiny GPT-2 and Llama-style models (GQA, RoPE, RMSNorm, SwiGLU) against PyTorch with the whole
  model on the GPU: loss 5.185013 and 5.617758, equal to PyTorch to the printed digits, worst gradient
  error 9.1e-7 and 8.5e-7 relative to each tensor's largest value (the CPU tests hold 1e-4);
- `ferrite-core/tests/cuda.rs`: every GPU op's output, loss and input gradients against the CPU path on
  random inputs (odd and broadcast shapes, a [64,128,96] bias add, a 1M-element sum, [4, 50304] softmax
  (also against an f64 reference: as in §7.1, the CPU's serial sum is the less exact side at that width,
  and its gradient differed from the GPU's by up to 3.7e-4 relative),
  [4, 50257] cross-entropy, attention and GQA compositions, a tied embedding/head), plus transfers,
  mixed CPU/GPU graphs, accumulation over two backward passes, in-place detection, `no_grad`, empty
  tensors and the error paths;
- `ferrite-cuda/tests/ops.rs`: five fused AdamW steps (bit-identical to the CPU update), the f64 sum of
  squares, argument validation.

Test counts in that run: `cargo test --workspace --release --locked` (default features) 189 passed,
0 failed, 1 ignored; with `--features cuda` on the T4, ferrite-cuda 23 passed, ferrite-core 106 passed
(its whole suite, including the 22 GPU tests in `tests/cuda.rs` and the GPU golden run), ferrite-nn 54
passed and 1 ignored (including the two whole-model GPU tests); 0 failed. `cargo fmt --check`, clippy with
`-D warnings` (default features, and with the `cuda` features of ferrite-cuda, ferrite-core and
ferrite-nn), and `cargo doc` with `-D warnings` (both ways) passed.

**Training step, CPU vs GPU** (same session, `cargo run -p ferrite-nn --features cuda --release
--example bench_gpu_step`; wall clock, median of 3 CPU steps after 1 warm-up and of 10 GPU steps after
3; batch 4 × 256 tokens; f32 everywhere; CPU = the session's 4 vCPUs). Both models: vocabulary 50,304,
6 layers, C = 384, 6 heads (the Llama variant with 2 KV heads). The first-step loss was identical on
both devices (10.890648 and 10.907571).

| Model | CPU fwd+bwd | GPU fwd+bwd | Speed-up | CPU full step | GPU full step | Speed-up |
|---|---|---|---|---|---|---|
| GPT-2 arch, 30.1M params | 9,155 ms | 139 ms | 66× | 9,816 ms | 979 ms | 10.0× |
| Llama arch, 28.8M params | 8,553 ms | 141 ms | 61× | 9,184 ms | 949 ms | 9.7× |

"Full step" adds `clip_grad_norm` and `AdamW::step`, which run on the host. On the GPU they take
~840 ms of the 979 ms step: every 30M-value gradient is copied to the host for the norm and again for
AdamW (plus an upload when clipping rescales it), every weight goes down and back up, all through
pageable memory, and the update itself runs on the CPU. Moving the optimizer and the gradient norm onto the GPU is the next
step; until then GPU training is ~10× faster than this CPU, not ~65×. Throughput: ~1,050–1,080 tokens/s on
the GPU vs ~105 on the CPU for the full step. The same benchmark in the previous run (version 3, same
code) measured 140 / 142 ms GPU fwd+bwd and 966 / 956 ms GPU full steps.

Raw logs: Kaggle notebook `vamsikrishna00007/ferrite-m7b-cuda` (private); outputs `test.log` (default
build), `test_cuda_ferrite_{cuda,core,nn}.log`, `bench_gpu_step.log`, `clippy*.log`, `doc*.log`.

### 7.3 Training end to end on the GPU (M7 step 3)

**What changed.**

- *Optimizer on the device.* `AdamW` keeps each parameter's moments on the parameter's device. They are
  allocated lazily, at a parameter's first update with a gradient: a frozen parameter costs nothing, and
  one that skips a step keeps its own step count. If the parameter moves, the moments follow it, and
  `AdamW::moments()` downloads them for a checkpoint. The update is ferrite-cuda's fused AdamW kernel
  (`Tensor::adamw_update`), bit-identical to the CPU loop.
- *Clipping on the device.* `clip_grad_norm` and `AdamW::step_checked` handle GPU parameters this way:
  - each gradient's sum of squares (a two-stage f64 tree sum) goes into one slot of a single device
    buffer;
  - the buffer is read back once per step, and the host adds the slots in parameter order;
  - if clipping is needed, the gradients are rescaled in place (`Tensor::scale_grad`).

  Non-finite gradients are still refused: the step reports the parameters whose norm is NaN or infinite,
  or reports an overflow of the f32 total, and changes nothing. CPU parameters keep the CPU code path
  unchanged.
- *The last four ops.* These now run forward and backward on the GPU:
  - `max_dim` and `argmax_dim`: one kernel, with the first maximum and the first NaN winning as on the
    CPU; the indices are read back, one sync per call;
  - `index_select` and `gather`: they reuse the embedding row-gather kernel, and their backward reuses
    the deterministic embedding backward (rows grouped on the host, no atomics).

  `require_cpu` is gone: every op has a GPU implementation.
- *`ferrite-train train` / `finetune` with `--device cuda`* (config key `device`: `cpu`, `cuda`, `gpu`
  or `cuda:N`; build with `--features cuda`):
  - the model, its gradients and the AdamW state live on the GPU;
  - each micro-batch's token ids are uploaded by the embedding and cross-entropy ops;
  - the micro-batch losses are summed on the device and read back once per step;
  - evaluation runs on the GPU, also summed there.

  Checkpoints keep their format. They are written from host copies (`safetensors::save` downloads
  device tensors) and loaded with `update_data`. `device` is not a trajectory key, so a GPU run's
  checkpoint resumes on the CPU and the reverse. Resuming on the same device is bit-identical.
  Checkpoint samples, and `ferrite-train generate`, run on the CPU, because the KV cache is CPU-only:
  the trainer copies the model to the host for the sample and then back. A build without the feature
  refuses `device = cuda` with a message that names the build flag.
- *Syncs and copies per step.* In the GPU path, a step copies these to the host:
  - the loss, once;
  - the per-parameter gradient norms (one f32 buffer of 2 words per parameter);
  - nothing else.

  The token ids and targets go up through pageable `cuMemcpyHtoDAsync`, about 8 bytes per token. That
  copy does not wait for the device. Pinned host memory would save only a staging copy of a few tens of
  kilobytes, so it is not used.

**Verification on a Tesla T4** (Kaggle, 2026-12-25, run `ferrite-m7c-cuda` version 3, commit `b159cc3`,
rustc 1.101.0):

- `cargo test --workspace --release --locked` with default features: 231 passed, 0 failed, 1 ignored
  (version 2, CPU-only session).
- With `--features cuda` on the T4:
  - ferrite-cuda: 26 passed;
  - ferrite-core: 110 passed. The GPU golden run now matches **134 of 134** PyTorch op cases on
    `cuda:0`, as on the CPU.
  - ferrite-nn: 95 passed, 1 ignored;
  - ferrite-train: 14 passed;
  - 0 failed in every crate.
- `cargo fmt --check` passed. Clippy with `-D warnings` passed for the default build and for the `cuda`
  features of ferrite-cuda, ferrite-core, ferrite-nn and ferrite-train. `cargo doc` with `-D warnings`
  passed both ways.

The new GPU tests check the following:

- Device AdamW is bit-identical to the CPU optimizer over 7 steps, given the same gradients. The steps
  include a parameter frozen until step 3 and one with no gradient on odd steps, so the per-parameter
  step counts end at 7, 4, 4 and 7.
- Clipping and non-finite refusal (NaN, infinity, and an f32 overflow of the total) behave as on the CPU.
- A tiny Llama trains to the same losses on both devices, within 1e-6.
- A GPU checkpoint resumes bit-identically on the GPU and also resumes on the CPU, and the reverse.
- Moments follow a parameter that moves back to the CPU.
- In the CLI, a GPU run killed and then resumed writes the same checkpoint files, log and samples as an
  uninterrupted GPU run. A GPU run continued on the CPU, a CPU run continued on the GPU, and a
  CPU-only run all end within 0.02 of the GPU run's validation loss, and `generate` reads the GPU run's
  checkpoint.

**Training step on a T4** (`cargo run -p ferrite-train --release --features cuda --example
bench_train_step`):

- What one step is: `grad_accum` micro-batches through the trainer's `accumulate` (forward, loss and
  backward), then `clip_grad_norm`, `AdamW::step` and `zero_grad`.
- How it is timed: from the first launch to a stream synchronisation, median of 10 steps after 3 warm-up
  steps (CPU: 3 steps after 1).
- Setup: Llama-style models (RMSNorm, RoPE, SwiGLU, no biases), random tokens, f32 parameters and
  activations.
- Memory: "GPU memory" is the driver's used memory after the run. Ferrite caches freed buffers, so it
  is the high-water mark plus the CUDA context, about 0.3 GB.

| Model | Params | Batch × accum × ctx | Tokens/step | Step | Tokens/s | GPU memory |
|---|---|---|---|---|---|---|
| M5: 6 L, 256 wide, 8 h / 4 kv, vocab 4,096 | 5.36M | 8 × 4 × 256 | 8,192 | 147.8 ms | 55,432 | 1.0 GB |
| M5 (one micro-batch) | 5.36M | 32 × 1 × 256 | 8,192 | 142.4 ms | 57,521 | 3.5 GB |
| ~30M: 8 L, 512 wide, 8 h / 4 kv, ctx 512, vocab 16,384 | 31.5M | 8 × 1 × 512 | 4,096 | 292.5 ms | 14,003 | 5.3 GB |
| ~30M | 31.5M | 16 × 1 × 512 | 8,192 | 576.4 ms | 14,212 | 9.9 GB |
| ~100M: 12 L, 768 wide, 12 h / 4 kv, ctx 512, vocab 16,384 | 88.1M | 4 × 1 × 512 | 2,048 | 390.4 ms | 5,246 | 5.9 GB |
| ~100M | 88.1M | 8 × 1 × 512 | 4,096 | 753.3 ms | 5,437 | 10.4 GB |
| ~100M | 88.1M | 12 × 1 × 512 | 6,144 | 1,248.8 ms | 4,920 | 14.4 GB |
| ~100M | 88.1M | 16 × 1 × 512 | — | out of memory | — | — |
| ~100M, no GQA (12 kv heads) | 97.5M | 8 × 1 × 512 | 4,096 | 879.8 ms | 4,656 | 11.7 GB |

On the same session's CPU (4 vCPUs), the same step took 16,876 ms for M5 (485 tokens/s), so the T4 is
about 114× faster. The ~30M model at batch 8 took 47,088 ms (87 tokens/s), about 161× slower than the
T4. Throughput is flat in the batch size once a batch fills the GPU.

The largest ~100M configuration that fits in the T4's 15 GB is batch 12 × 512 tokens, but batch 8 is
faster per token. Gradient accumulation adds rows at no memory cost, so larger effective batches should
come from accumulation (the M5 rows show that accumulation costs about 4%). At 5.4k tokens/s, a ~100M
model processes about 19.6M tokens per GPU-hour.

`bench_gpu_step` from §7.2 now measures the GPU full step with the optimizer on the device:
- GPT-2 architecture, 30.1M parameters, batch 4 × 256: 68.1 ms, where it was 979 ms with the host
  optimizer;
- Llama architecture: 65.6 ms, where it was 949 ms;
- the forward and backward alone take 61.0 ms and 59.2 ms.

The first-step losses on CPU and GPU are identical (10.890648 and 10.907571). So clipping and AdamW now
cost about 7 ms of a step that is 160× faster than this CPU, instead of 840 ms.

**A real CLI run.** The corpus was the repository's own `.rs` and `.md` files: 1.6 MB, a 4,096-token
BPE vocabulary, 486,776 training tokens and 12,348 validation tokens. The run used the M5 shape, batch
8 × 4 accum × 256, and `--device cuda` for 200 steps:

- Validation loss fell from 8.356 (step 0) to 5.676 at step 50, 4.697 at step 100, 4.335 at step 150
  and 4.204 at step 200.
- The run took 31.8 s at 50,798 tokens/s, including evaluation and the CPU-side samples.
- The same first 20 steps on the CPU logged the same train losses to the printed digits: 7.97993 and
  6.99283, with gradient norms 1.3551 and 1.3552. That took 387 s (423 tokens/s).

**Limits.**

- Everything is f32, the GEMMs included: they call `cublasSgemm`, which does not use the T4's tensor
  cores. The ~100M model at batch 8 reaches about 6 × 88.1M × 5,437 ≈ 2.9 TFLOP/s of model FLOPs (the
  attention scores are not counted), about 35% of the T4's 8.1 TFLOP/s f32 peak. The fp16-input GEMMs
  of §4, plus loss scaling, are the next large speed-up, and f32 activations are what cap the batch.
- The pool allocator never returns memory to the driver. A run's footprint is its peak.
- The whole step runs on one stream and one GPU. Kaggle's second T4 is unused.
- Generation (the KV cache, batched sampling) is still CPU-only.

Raw logs: Kaggle notebook `vamsikrishna00007/ferrite-m7c-cuda` (private), version 3 (GPU) and version
2 (default-build tests).

### Other practical details

- **Streams and async execution.** Kernel launches return immediately and run in order on a stream. The
  CPU only waits (synchronises) when it needs a result, e.g. the loss value for logging. Synchronising
  after every op would kill throughput.
- **Launch overhead** is a few microseconds per kernel. With roughly 20–30 kernels per layer per step
  it is small next to millisecond-scale matmuls. This is another argument for fusion, though, at small
  batch sizes.
- **Memory allocation.** Allocating and freeing GPU memory every step is slow. A training loop with
  fixed shapes can allocate all activation buffers once and reuse them, as llm.c does. Candle's open
  issue #2913 about per-step allocations is a cautionary example (compute-research §2).

## 8. Throughput and MFU explained

**Tokens per second** is the practical metric: how fast the run gets through its token budget.

**Model FLOPs Utilisation (MFU)**, defined in the [PaLM paper](https://arxiv.org/abs/2204.02311), makes
throughput comparable across hardware:

$$\text{MFU} = \frac{\text{tokens/s}\times\text{model FLOPs per token}}{\text{peak FLOP/s of the hardware}}.$$

"Model FLOPs" counts only the FLOPs the model mathematically requires (≈ 0.86 GFLOP/token for Ember,
chapter 4 §11), not extra work such as activation recomputation. (Counting that too gives "hardware FLOPs
utilisation", HFU.)

Examples:

- llm.c on an A100: 178k tok/s × 0.86 GFLOP ≈ 153 TFLOP/s, against 312 TFLOP/s bf16 peak ≈ **49%** (it
  matches the reported figure).
- Ember at an estimated 10k tok/s on 2×T4: 8.6 TFLOP/s ÷ 130 TFLOP/s ≈ **6.6%**. At 16k tok/s, ≈ 10.6%.

Why a T4's MFU will look low even with good code:

1. The 65 TFLOP/s peak is a tensor-core figure for a 70 W card. Sustained GEMM throughput is expected
   to be much lower (compute-research estimates 25–40 TF, unverified).
2. Memory-bound kernels (§3) contribute almost no FLOPs but take real time.
3. Attention at $T = 1024$ is done as two GEMMs around a masked softmax, materialising the `[T,T]` matrix.
   FlashAttention would avoid that, but official FA2 doesn't support Turing (only a separate, partial
   community port, flash-attention-turing, does).

The plan is to **measure first**: time each kernel with CUDA events, find where the time goes, then
fuse or optimise the biggest items. Publish the honest tokens/s and MFU whatever they turn out to be.

> Measured so far: per-kernel and GEMM micro-benchmarks on a T4 (§7.1). Tokens/s and MFU for a full
> training step need the autograd integration (§7.2) and will be added when measured.

## Fallbacks

From `DESIGN.md`: if the hand-written backend is too slow or too late, the GPU path falls back to
**Candle 0.11** tensors, then **Burn**, keeping Ferrite's own CPU engine as the verified reference. A
PyTorch run may appear only as a labelled baseline.
