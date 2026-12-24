# 07 — GPUs: how they execute, and how Ferrite plans to use one

Ferrite's CPU engine is the correct, readable reference. Training 124M parameters on billions of tokens
needs a GPU. This chapter explains what makes GPUs fast, which parts of a transformer are limited by
compute and which by memory, and the plan for `ferrite-cuda` (milestone M7 in the
[roadmap](../DEVELOPMENT_ROADMAP.md)).

> **Status:** Ferrite has **no GPU backend**; `ferrite-cuda` is planned, not built, and everything Ferrite
> computes today runs on the CPU. The hardware facts below are about the NVIDIA T4 (Kaggle's free GPU).
> Performance numbers are estimates until measured.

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

## 7. cudarc + NVRTC: CUDA from Rust without nvcc on the target machine

The design was written when it was unconfirmed whether Kaggle's image has `nvcc` (the CUDA C compiler)
or Rust, so it avoids needing either on the target. The smoke test above has since found `nvcc` 13.0
and the NVRTC and cuBLAS libraries in the image, and the run built Ferrite with rustup's stable `rustc`, so
building on Kaggle is also an option. The run-time-loading design below still keeps the build
independent of the target:

- **[cudarc](https://github.com/coreylowman/cudarc)** is a Rust crate wrapping the CUDA driver API,
  NVRTC, cuBLAS, cuBLASLt, cuRAND and NCCL. With its default *dynamic loading*, it finds the CUDA shared
  libraries at **run time**. So the Ferrite binary can be built on any Linux machine (or in CI) without a
  CUDA toolkit, uploaded as a Kaggle dataset, and run. (Select a fixed `cuda-<version>` feature, e.g.
  `cuda-12040`, rather than `cuda-version-from-build-system`, which asks `nvcc` for the version at build
  time; the version should match the target's toolkit, measured as 13.0 on Kaggle, and whether the
  chosen cudarc release supports it must be checked at M7. NCCL is an opt-in `nccl` feature.) The repository now lives at
  [chelsea0x3b/cudarc](https://github.com/chelsea0x3b/cudarc); the old link redirects.
- **NVRTC** (NVIDIA Runtime Compilation) compiles CUDA C++ *source text* into PTX (GPU assembly) while
  the program runs. In this design the kernels live in the binary as strings, and at start-up Ferrite compiles them for the
  GPU it finds (`sm_75` on a T4), and the driver turns the PTX into machine code. No `nvcc` needed.
- The only thing the target machine must provide is the NVIDIA driver plus the CUDA runtime libraries,
  which every GPU notebook has.

```
 build machine (Linux, no GPU needed)          Kaggle session (T4 x2)
 ┌─────────────────────────────┐               ┌──────────────────────────────────┐
 │ cargo build --release        │  upload as    │ ./ferrite-train --config ember.toml │
 │  → static-ish Rust binary    │ ────────────► │  cudarc dlopen libcuda, libcublas │
 │    with kernel source strings│  Kaggle       │  NVRTC compiles kernels for sm_75 │
 └─────────────────────────────┘  dataset       │  NCCL all-reduce across 2 GPUs   │
                                                └──────────────────────────────────┘
```

(The command line above is illustrative. The actual binary name and flags will be documented when they
exist.)

> [code reference: filled in after implementation — ferrite-cuda device/stream setup, kernel sources, and the cuBLAS call wrappers]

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

> [code reference: filled in after implementation — measured per-kernel time breakdown and tokens/s on Kaggle T4]

## Fallbacks

From `DESIGN.md`: if the hand-written backend is too slow or too late, the GPU path falls back to
**Candle 0.11** tensors, then **Burn**, keeping Ferrite's own CPU engine as the verified reference. A
PyTorch run may appear only as a labelled baseline.
