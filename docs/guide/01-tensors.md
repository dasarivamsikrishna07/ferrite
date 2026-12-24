# 01 — Tensors: shapes, strides, memory and precision

A **tensor** is an n-dimensional array of numbers. A scalar is 0-D, a vector is 1-D (shape `[C]`), a
matrix is 2-D (`[M, K]`), and a batch of token embeddings is 3-D (`[B, T, C]`). Everything a
language model computes, from the input embeddings to the attention weights, the logits and the
gradients, is a tensor.

This chapter covers how Ferrite stores tensors and why it makes the choices it does.

## 1. Shape and the flat buffer

Computer memory is one long line of bytes, so an n-D tensor has to be laid out flat. Ferrite stores:

- a flat buffer of `f32` values (the **storage**), and
- a **shape**, e.g. `[2, 3]`.

In **row-major** (C-contiguous) order, used by NumPy, PyTorch and Ferrite, the last dimension changes
fastest:

```
logical [2,3]:      flat storage:
[[a, b, c],         [a, b, c, d, e, f]
 [d, e, f]]          0  1  2  3  4  5
```

## 2. Strides

A **stride** is how many elements you skip in storage to move one step along a dimension. For a
contiguous row-major tensor with shape $[s_0, s_1, \dots, s_{n-1}]$:

$$\text{stride}_{n-1} = 1,\qquad \text{stride}_i = \text{stride}_{i+1}\cdot s_{i+1}.$$

So element $(i_0, \dots, i_{n-1})$ sits at flat offset $\sum_k i_k\cdot \text{stride}_k$.

| Shape | Strides | Example |
|---|---|---|
| `[2, 3]` | `[3, 1]` | element (1,2) → 1·3 + 2·1 = 5 → `f` |
| `[B, T, C]` = `[4, 1024, 768]` | `[786432, 768, 1]` | token (b,t) starts at b·786432 + t·768 |
| `[B, H, T, D]` | `[H·T·D, T·D, D, 1]` | one head's `[T, D]` slice is a contiguous block |

### Views and copies

Some operations only reinterpret the same storage:

- **Reshape** of a contiguous tensor (e.g. `[B, T, C]` → `[B·T, C]`) changes only shape and strides.
  No data moves. This is a **view**.
- **Transpose** could also be a view: swap two shapes and two strides. The result is then
  *non-contiguous*, because walking it in logical order jumps around in memory.

General frameworks such as PyTorch support arbitrary strided views. That is flexible, but every kernel
then has to handle arbitrary strides, or call `.contiguous()` first. **Ferrite chooses simplicity:**
storage is always contiguous, `reshape` is a view, and `transpose` makes a **materialised copy**
(this is part of the op contract in `reference/GOLDEN_FORMAT.md`). The cost is an extra memory copy
when transposing. The benefit is that every kernel can assume a dense, contiguous layout. That makes
the kernels easier to write, test and make fast. The copy is negligible next to the matmuls that
dominate the run time.

**In Ferrite** ([`ferrite-core/src/tensor.rs`](../../ferrite-core/src/tensor.rs)), a `Tensor` is a
reference-counted handle (`Rc`) to one node holding the shape, the flat `Vec<f32>` data, the gradient
slot, a `requires_grad` flag, the op that produced it (if any) and a version counter. Cloning a
`Tensor` clones the handle, not the data. Strides are computed from the shape when a kernel needs them;
they are never stored, because every tensor is contiguous. Shapes whose element count would overflow
`usize` are rejected (`checked_numel`, `Tensor::try_from_vec`), and zero-size dimensions are allowed.

## 3. Contiguous memory and why it matters for speed

CPUs and GPUs read memory in chunks: 64-byte cache lines on a CPU, 32-byte sectors and 128-byte
transactions on NVIDIA GPUs. If consecutive operations touch consecutive addresses, each chunk fetched
is fully used. If they stride across memory, most of each chunk is wasted.

The classic example is a naive matrix multiply $C = AB$ with three loops `i, j, k`. In the inner loop over
`k`, `A[i,k]` walks along a row (contiguous, good) but `B[k,j]` walks down a column (a stride of N, bad).
The fix is to reorder the loops to `i, k, j` and to split the work into tiles that fit in cache
("cache blocking"). The design calls for a cache-blocked, `rayon`-parallel CPU matmul for exactly this
reason. Ferrite's matmul kernel uses the `i, k, j` order with register blocking (several output
rows computed together) and splits rows across threads with `rayon`.

## 4. Broadcasting

Adding a bias vector `[C]` to every position of an activation `[B, T, C]` is so common that we want to
write `x + b` without building a `[B, T, C]` copy of `b`. **Broadcasting** treats the smaller tensor as
if it were repeated along the missing dimensions.

NumPy's general rule: align the shapes from the right. Two dimensions are compatible if they are
equal or one of them is 1. Missing leading dimensions count as 1.

```
x:  [B, T, C]
b:        [C]   → treated as [1, 1, C] → repeated over B and T
out:[B, T, C]
```

**Ferrite follows the same rule** in `add`, `sub`, `mul` and `div`
([`ferrite-core/src/broadcast.rs`](../../ferrite-core/src/broadcast.rs)), on either operand: `[B,T,C] + [C]`,
`[N,C] + [N,1]`, `[4] + [2,3,4]` and `[B,1,C] · [1,T,1]` all work. The backward rule is always the
same: **the gradient of a broadcast input is the upstream gradient summed over the dimensions it was
broadcast along** (derived in [chapter 3](03-backward-derivations.md#1-add-sub-mul-and-div-with-broadcasting)).

The common GPT-2 case, where the smaller shape is a suffix of the larger one (biases, LayerNorm
scale and shift, `[B,T,C] + [T,C]` for position embeddings), keeps a dedicated fast path, so its
results are bit-identical to the earlier version of Ferrite that supported only that case. Other
shapes use a general index loop, which is single-threaded and whose speed has not been measured.

## 5. Why f32?

Ferrite's CPU engine stores everything as 32-bit IEEE-754 floating point (`f32`). Some background on
floating point helps explain why.

A float stores a sign, an exponent and a mantissa (fraction):

$$x = (-1)^{s}\times 1.m \times 2^{e - \text{bias}}.$$

The **exponent bits** set the range (how big or small a number can be). The **mantissa bits** set the
precision (how many significant digits).

| Format | Bits (sign/exp/mantissa) | Largest finite | Smallest normal | Machine epsilon $\varepsilon$ | ~Decimal digits |
|---|---|---|---|---|---|
| f64 | 1 / 11 / 52 | ~1.8e308 | ~2.2e-308 | 2.2e-16 | ~16 |
| **f32** | 1 / 8 / 23 | ~3.4e38 | ~1.2e-38 | 1.19e-7 ($2^{-23}$) | ~7 |
| **fp16** (IEEE half) | 1 / 5 / 10 | **65,504** | ~6.1e-5 (subnormals to ~6e-8) | 9.8e-4 ($2^{-10}$) | ~3 |
| **bf16** (brain float) | 1 / 8 / 7 | ~3.4e38 | ~1.2e-38 | 7.8e-3 ($2^{-7}$) | ~2–3 |

Machine epsilon is the gap between 1.0 and the next representable number. It is the relative rounding
error of a single operation.

Why f32 for the engine:

1. **It is the reference.** The CPU engine is the oracle that the GPU kernels are tested against
   ([chapter 6](06-verification.md)). The oracle should be as precise as practical, and f32 is what
   PyTorch uses by default, so the golden tests compare like with like.
2. **It is precise enough for training.** Gradients, optimiser moments and the loss are all computed
   accurately enough in f32. Mixed-precision training (below) keeps an f32 "master" copy of the weights
   for this reason.
3. **f64 is reserved for checking.** Finite-difference gradient checks subtract two nearly equal numbers,
   which destroys precision (see chapter 6). The design uses an f64 path just for those checks.

Integer inputs such as token ids are stored in the golden files as f32 values holding integers.
That is exact: f32 represents every integer up to $2^{24} = 16{,}777{,}216$, far above the vocabulary
size of 50,304.

## 6. fp16 vs bf16, and why the T4 forces fp16

On GPUs, 16-bit formats halve memory traffic and unlock **tensor cores**, special matrix-multiply units
that are many times faster than ordinary arithmetic. The NVIDIA T4 is rated at 8.1 TFLOP/s in FP32
but **65 TFLOP/s in FP16 on tensor cores**
([NVIDIA T4 page](https://www.nvidia.com/en-us/data-center/tesla-t4/)).

The two 16-bit formats make opposite trade-offs:

- **fp16** keeps 10 mantissa bits (better precision) but only 5 exponent bits, so its range stops at
  65,504 and normal numbers bottom out near 6e-5. Gradients in deep networks are often smaller
  than 1e-5. In fp16 they lose precision as subnormals and below ~6e-8 they **underflow to zero**. Large
  activations or sums can **overflow to infinity**.
- **bf16** keeps f32's 8 exponent bits (same range, so almost no overflow or underflow) but only
  7 mantissa bits. It is the modern default for training, because range matters more than precision for
  gradients.

**The T4 has no bf16 hardware path.** It is a Turing GPU (compute capability `sm_75`). Its tensor
cores support FP16, INT8 and INT4. bf16 tensor-core support arrived with Ampere (`sm_80`, e.g. the A100).
On a T4, bf16 is emulated. One measurement on a Kaggle T4 found it about **4.3× slower than fp16**
([source](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html)). llm.c's default
bf16 build can fail to compile for pre-Ampere GPUs such as `sm_75`, at least with older CUDA toolkits
([llm.c issue #359](https://github.com/karpathy/llm.c/issues/359)).

So Ember uses **fp16 mixed precision** ([Micikevicius et al., 2017](https://arxiv.org/abs/1710.03740)),
with three safeguards that are explained fully in [chapter 5](05-training.md#6-mixed-precision-fp16-on-a-t4):

1. **fp32 master weights.** The optimiser updates an f32 copy, because an update like $10^{-4}\times$
   a weight of 1.0 is below fp16's epsilon (~1e-3) and would round to *no change*.
2. **fp32 accumulation.** Matrix multiplies take fp16 inputs but sum in f32. Precision-sensitive
   reductions (LayerNorm statistics, softmax, the loss) stay in f32.
3. **Dynamic loss scaling.** The loss is multiplied by a large factor $S$ before backward, which shifts
   small gradients up into fp16's representable range. The gradients are divided by $S$ again (in f32)
   before the optimiser step.

### A worked precision example

Add 1.0 and 0.0001 in each format:

- f32: $1.0001$ (exact to ~7 digits). ✔
- fp16: the spacing of fp16 numbers near 1.0 is $2^{-10} \approx 0.000977$. 0.0001 is less than half of
  that, so $1.0 + 0.0001 = 1.0$. ✘ The update is lost.
- bf16: the spacing near 1.0 is $2^{-7} \approx 0.0078$, so the update is also lost. ✘

This is why **no** 16-bit format is used to *store* the weights that the optimiser updates.

## 7. Floating point is not associative

$(a+b)+c$ does not always equal $a+(b+c)$ in floating point. Example in f32:
$(10^8 + 1) - 10^8 = 0$ (the 1 is absorbed), but $10^8 - 10^8 + 1 = 1$.

Consequences that come up repeatedly in this guide:

- Two correct implementations that sum in a different order (blocked vs naive matmul, CPU vs GPU,
  Ferrite vs PyTorch) give **slightly different** results. Tests must use tolerances, not equality
  ([chapter 6](06-verification.md#6-tolerances-and-why-floats-differ)).
- GPU reductions that use atomic additions run in a non-deterministic order, so the same program can
  give bit-different results from run to run.
- Rounding error grows with the number of terms. A dot product of length $K$ in f32 has a typical error
  around $\sqrt{K}\,\varepsilon$ times the magnitude of the terms, and $K\varepsilon$ in the worst case.
  For $K = 3072$ (the MLP's hidden width) that is a few times 1e-6 relative error, not 1e-7.

## 8. Memory arithmetic for Ember

Knowing tensor sizes lets you predict memory use. For the 124M-parameter model:

| Item | Size | f32 bytes |
|---|---|---|
| Parameters | 124M | ~0.50 GB |
| Gradients | 124M | ~0.50 GB |
| AdamW first moment $m$ | 124M | ~0.50 GB |
| AdamW second moment $v$ | 124M | ~0.50 GB |
| fp16 working copy of weights | 124M | ~0.25 GB (2 bytes each) |
| One activation `[B,T,C]` at B=8, T=1024, C=768 | 6.3M values | 25 MB f32 / 12.6 MB fp16 |
| One attention matrix `[B,H,T,T]` at B=8 | 100.7M values | 403 MB f32 / 201 MB fp16 |

The attention matrix is the dominant term because it grows with $T^2$. If both the pre-softmax scores
and the post-softmax probabilities are kept for backward (as llm.c does), that is $2BHT^2$ values per
layer. Over 12 layers this alone is several GB at B=8, which is why the micro-batch is 8–16 sequences
per 16 GB T4 rather than 64. The weights, gradients and optimiser state together (~2.25 GB) are small
by comparison *(estimate; the measured peak will be recorded here after the CUDA backend exists)*.

On the CPU, M2 measured allocations (not peak memory) at GPT-2 sizes (V = 50,257, C = 768, 256 rows):
computing the tied head with `matmul_t` instead of materialising `wteᵀ` cut the head's forward
allocations from 205.9 MB to 53.6 MB and its backward from 825.8 MB to 206.6 MB
([IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md), M2).

> [code reference: filled in after implementation — measured peak memory per micro-batch size on T4]

## Further reading

- PyTorch internals (strides and views): http://blog.ezyang.com/2019/05/pytorch-internals/
- Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (1991):
  https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html
- Micikevicius et al., *Mixed Precision Training*: https://arxiv.org/abs/1710.03740
