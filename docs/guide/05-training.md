# 05 — Training: objective, optimiser, numerics, and a weeks-long run on free GPUs

This chapter covers everything between "we have a model" and "we have a trained model": the
objective, the optimiser, the learning-rate schedule, the fp16 numerics forced by the T4, using two
GPUs, surviving 12-hour session limits, and the compute budget.

All hyper-parameters below are the **planned** recipe from
[`compute-research.md`](../ember/compute-research.md), which closely follows GPT-3 / nanoGPT / llm.c.
Actual values used in each run will be logged with the run.

**What exists today:** the optimiser, schedule, clipping and checkpoints are implemented in
[`ferrite-nn/src/optim.rs`](../../ferrite-nn/src/optim.rs) and
[`ferrite-nn/src/checkpoint.rs`](../../ferrite-nn/src/checkpoint.rs), and
[`ferrite-nn/examples/train_char.rs`](../../ferrite-nn/examples/train_char.rs) is a complete, resumable
CPU training loop for character-level models. For token-level training, [`ferrite-data`](../../ferrite-data/src/lib.rs)
writes token shards with a hashed manifest and provides a deterministic, resumable sampler, and
[`ferrite-train`](../../ferrite-train/src/main.rs) is the CLI (`train-tokenizer`, `tokenize`, `inspect`, `train`, `generate`)
with `key = value` config files and gradient accumulation. GPU training (`--device cuda`, M7) and
fp16 mixed precision (`--precision fp16`, M8, §6) are implemented; multi-GPU training is planned.

## 1. The objective: next-token prediction

Take a stream of tokens $u_1, u_2, \dots$. Cut it into windows of $T+1 = 1025$ tokens. The **input** is
the first 1024 tokens and the **target** is the same window shifted left by one:

```
window:  [The][ cat][ sat][ on][ the][ mat][.]
x (in):  [The][ cat][ sat][ on][ the][ mat]
y (tgt): [ cat][ sat][ on][ the][ mat][.]
```

The causal mask (chapter 4 §4) means position $t$ sees only $x_{\le t}$, so one forward pass yields
$T$ separate training examples: "given the first $t$ tokens, predict token $t+1$".

The model defines $p_\theta(y_t \mid x_{\le t}) = \text{softmax}(\text{logits}_t)$. Maximising the
likelihood of the data is the same as minimising the **cross-entropy**:

$$\mathcal L(\theta) = -\frac{1}{BT}\sum_{b,t}\log p_\theta\big(y_{b,t}\mid x_{b,\le t}\big).$$

Interpretations:

- It is measured in **nats** (natural log). Divide by $\ln 2$ for bits per token.
- A model that guesses uniformly scores $\ln V = \ln 50257\approx 10.82$. That is the loss you should see at
  step 0, and the first sanity check.
- $e^{\mathcal L}$ is the **perplexity**: a loss of 3.3 means perplexity ≈ 27, as if the model were choosing
  uniformly among about 27 tokens.

**Data.** FineWeb-Edu `sample-10BT` (≈10B GPT-2 tokens of educational web text, ODC-By licence,
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). It is pre-tokenised once (on Kaggle CPU
sessions, which don't spend GPU quota) into llm.c-style shards of 100M `uint16` tokens (2 bytes each:
1B tokens = 2 GB). Documents are joined with `<|endoftext|>`, and windows may cross document boundaries,
as in llm.c. One fixed shard (~10M tokens) is held out for validation and never trained on.

## 2. Stochastic gradient descent, briefly

Training repeats: sample a batch, compute $\mathcal L$, backpropagate to get $g = \nabla_\theta\mathcal L$,
update $\theta$. Plain SGD does $\theta\leftarrow\theta - \eta g$. For transformers that works poorly,
because different parameters have gradients of very different sizes (embeddings for rare tokens vs
LayerNorm gains, for example). One global step size is either too big for some or too small for others.

## 3. AdamW

Adam ([Kingma & Ba, 2014](https://arxiv.org/abs/1412.6980)) keeps two running averages **per
parameter** and uses them to normalise the step. At step $t$ (starting at 1), with gradient $g_t$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t \qquad\text{(1st moment: average gradient, i.e. momentum)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2 \qquad\text{(2nd moment: average squared gradient)}$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad \hat v_t = \frac{v_t}{1-\beta_2^t}\qquad\text{(bias correction)}$$
$$\theta_t = \theta_{t-1} - \eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)\qquad\text{(AdamW update)}$$

**Why bias correction?** $m_0 = v_0 = 0$, so early averages are biased toward zero. After one step,
$m_1 = (1-\beta_1)g_1 = 0.1\,g_1$. Dividing by $1-\beta_1^1 = 0.1$ recovers $g_1$. With $\beta_2 = 0.95$, the
correction on $v$ at $t=1$ is a factor of 20. Both corrections decay toward 1 as $t$ grows.

**Why it works.** $\hat m/\sqrt{\hat v}$ is roughly "gradient divided by its typical size", so every
parameter moves by about $\eta$ per step whatever its gradient scale. $\epsilon$ (1e-8) prevents division
by zero.

**Decoupled weight decay** ([Loshchilov & Hutter, 2017](https://arxiv.org/abs/1711.05101)). The usual
way to add L2 regularisation is to add $\lambda\theta$ to the gradient. In Adam, that term is then
*divided by* $\sqrt{\hat v}$, so parameters with large gradients get almost no decay. AdamW instead
subtracts $\eta\lambda\theta$ **directly**, outside the adaptive normalisation. Every weight then shrinks
by the same fraction per step, which the authors showed generalises better. Following nanoGPT/llm.c,
Ferrite's AdamW applies decay only to tensors with ≥2 dimensions (matmul weights and embeddings), not to
biases or norm gains.

**Planned values:** $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, $\lambda = 0.1$, peak
$\eta \in [6\times10^{-4}, 1.5\times10^{-3}]$. These are the GPT-3 settings ([Brown et al., 2020](https://arxiv.org/abs/2005.14165)),
except that small models tolerate a higher peak LR. $\beta_2 = 0.95$ instead of Adam's default 0.999 makes
$v$ react faster to sudden gradient spikes, which is commonly used for stability in LLM training.

**Memory cost:** two extra f32 tensors the size of the model ($m$ and $v$), so 1 GB for 124M parameters.

**Frozen parameters and per-parameter steps.** Ferrite's `AdamW` keeps an update count $t$ for each
parameter (PyTorch's `state["step"]`) and uses it in the bias correction. A parameter that is frozen
(chapter 2 §9) or has no gradient on a step is skipped entirely: weights, $m$, $v$ and its $t$ stay as they
were, so a parameter unfrozen later starts with the bias correction of its first update. Moments are
allocated on a parameter's first update, so parameters frozen from the start (the base model in LoRA
fine-tuning) cost no optimiser memory. In ordinary training every $t$ equals the global step and the
arithmetic is unchanged. Ferrite uses $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$ by default.

## 4. Learning-rate schedule: warmup + cosine

$$\eta_t = \begin{cases}\eta_{\max}\cdot\dfrac{t}{W} & t \le W\quad\text{(linear warmup)}\\[2mm]
\eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\big(\pi\,\tfrac{t-W}{S-W}\big)\Big) & W < t \le S\quad\text{(cosine decay)}\end{cases}$$

with $W$ ≈ 700 warmup steps (llm.c's GPT-2 setting), $S$ the total number of steps, and
$\eta_{\min} = 0.1\,\eta_{\max}$ (the nanoGPT convention).

- **Warmup:** at step 0 the weights are random and Adam's $v$ estimates are based on one or two samples.
  Large steps then can push the model into a bad region it never recovers from (loss spikes). Ramping the
  LR up gives the statistics time to settle.
- **Cosine decay** ([Loshchilov & Hutter, SGDR](https://arxiv.org/abs/1608.03983)): high LR early to make
  fast progress, low LR late to settle into a minimum. Most of the final loss improvement happens in the
  low-LR tail.
- A practical consequence for a chained run: **the schedule length $S$ must be fixed at the start**. If
  the token budget changes mid-run (e.g. stopping at 1B instead of 2.5B), the 1B checkpoint was taken at
  a high LR and looks worse than a run *planned* for 1B. Honest reporting says which it was.

## 5. Gradient clipping

Compute the **global norm** across all parameters,
$\|g\| = \sqrt{\sum_{\text{all params } i} g_i^2}$. If $\|g\| > c$ (with $c = 1.0$), rescale every gradient by
$c/\|g\|$. The direction is preserved and only the step length is capped. Rare bad batches produce huge
gradients that would otherwise wreck the weights in one step
([Pascanu et al., 2013](https://arxiv.org/abs/1211.5063)). Logging $\|g\|$ every step is also one of the
best early-warning signals of trouble.

**Non-finite gradients.** If any gradient is NaN or infinite, the norm is too, and scaling by it would
write NaN into every weight and both Adam moments, permanently. Ferrite's `clip_grad_norm` returns
`Result<f32, NonFiniteGrad>`: on a non-finite norm it leaves the gradients untouched and returns an
error naming the offending parameters, and the caller skips the optimiser step. (`AdamW::step_checked`
does the same check when there is no clipping.) `train_char` logs each skipped step, stores the list in
the checkpoint, and aborts after `--max-skips` consecutive skips (default 10). This is also the hook
that dynamic loss scaling (§6) needs.

## 6. Mixed precision (fp16) on a T4

Chapter 1 explained why the T4 means fp16 (no bf16 hardware) and what fp16 can't represent. The
recipe, from [Micikevicius et al., 2017](https://arxiv.org/abs/1710.03740):

```
master weights θ (f32) ──cast──► θ16 (fp16) ──► forward (fp16 matmuls, f32 accumulate)
                                                     │  LN stats, softmax, loss in f32
                                                     ▼
                                    loss (f32) × S  (loss scale, e.g. 65536)
                                                     │
                                                     ▼  backward in fp16/f32
                                    grads (scaled)  ──► unscale: g = g / S   (in f32)
                                                     │
                                  any inf/NaN? ──yes──► skip this step, S ← S/2
                                                     │ no
                                     clip ‖g‖ ≤ 1 → AdamW update on f32 master θ
                                     after 2000 clean steps in a row: S ← 2S
```

The three rules, and what breaks without each:

1. **fp32 master weights.** An update of $\eta\cdot\hat m/\sqrt{\hat v}\approx 10^{-4}$ to a weight near 1.0 is
   smaller than half the fp16 spacing near 1.0 ($2^{-10}\approx 9.8\times10^{-4}$), so it rounds to no
   change. Training silently stalls.
2. **fp32 accumulation and fp32 reductions.** A dot product over $K = 3072$ terms summed in fp16 loses
   most of its precision, and sums of squares (LayerNorm variance, gradient norms) can overflow 65,504.
   cuBLAS supports fp16 inputs with f32 accumulation on tensor cores (chapter 7). Softmax and
   cross-entropy run in f32 because $e^x$ overflows fp16 at $x\approx 11$.
3. **Dynamic loss scaling.** Many gradient values are smaller than fp16's smallest normal number
   (~6e-5). Below ~6e-8 they become zero. Multiplying the loss by $S$ multiplies every gradient by $S$
   (the chain rule is linear), which lifts them into range. If $S$ is too big, something overflows to
   `inf`: the step is skipped and $S$ is halved. If nothing has overflowed for a while, $S$ is doubled
   again. The planned constants mirror PyTorch's `GradScaler` defaults (initial $2^{16}$, growth ×2 every
   2000 steps, back-off ×0.5).

Per `DESIGN.md`, **the first GPU run is in pure fp32**, to separate "the kernels are wrong" from "fp16 is
unstable".

### How Ferrite implements it (M8)

`ferrite-train train --precision fp16` (GPU; `--device cuda`) follows the recipe with one
simplification: **nothing is stored in fp16**. Weights, activations, gradients and AdamW moments
are all f32 tensors. The fp16 step happens inside each GPU matmul:

- `ferrite_core::precision` holds a per-thread switch, `MatmulPrecision::{F32, F16}`. With `F16`,
  every GPU `matmul` / `matmul_t` (the Linear layers, `Q·Kᵀ`, `P·V`, the LM head; forward and both
  backward GEMMs) converts its two f32 operands to fp16 with a small kernel (`cvt.rn.f16.f32`,
  round to nearest even, overflow to ±inf) and calls `cublasGemmEx` with fp16 inputs,
  `CUBLAS_COMPUTE_32F` and an f32 output. That is rule 2: tensor-core products, f32 sums.
- Softmax, the norms, RoPE, the activations, cross-entropy and every reduction never see fp16.
- The master weights are simply the f32 parameters (rule 1). There is no separate fp16 copy; the
  conversion is redone per GEMM, which costs a memory-bound pass per operand (measured in chapter 7
  §7.4) but no persistent memory.
- Rule 3 is `ferrite_nn::LossScaler` (initial 2¹⁶, ×0.5 and skip on overflow, ×2 after 2000 clean
  steps; kept between 1 and 2²⁴, always a power of two so scaling is exact) plus
  `ferrite_nn::clip_grad_norm_scaled`, which reuses the non-finite protection of §5: the norm of the
  scaled gradients decides "finite or skip", then one pass multiplies every gradient by
  `(1/S)·clip`. The scaler state is in the checkpoint, so an fp16 run resumes bit-identically.

The cost of the simplification: activations stay f32, so fp16 does not shrink activation memory
(the largest batch is about the same as in f32; chapter 7 §7.4 has the measurement). Storing
activations in fp16 is the next step if memory becomes the limit.

## 7. Batch size and gradient accumulation

Planned: **~256k–512k tokens per optimiser step** (GPT-3 small used 0.5M). Each T4 fits a micro-batch of
roughly 8–16 sequences × 1024 tokens (chapter 1 §8), so:

| Setting | Tokens |
|---|---|
| micro-batch per GPU | 16 × 1024 = 16,384 |
| × 2 GPUs | 32,768 per micro-step |
| × 16 accumulation steps | **524,288 = 2¹⁹ per optimiser step** |

Each micro-batch loss is scaled by $1/16$ so that the accumulated gradient equals the gradient of the mean
loss over the big batch (chapter 2 §8). At 2.5B tokens that is about **4,770 optimiser steps** at 512k, or
about 9,540 at 256k.

## 8. Data parallelism on 2 GPUs

Kaggle's "GPU T4 x2" gives two separate 16 GB cards. **Data parallelism** is the simplest way to use
both:

```
           same initial weights on both GPUs (broadcast from GPU 0)
   GPU 0: micro-batches from shard positions 0,2,4…  →  local grads g⁰
   GPU 1: micro-batches from shard positions 1,3,5…  →  local grads g¹
                         │                 │
                         └──── all-reduce (average) ────┘
                g = (g⁰ + g¹)/2 now present on both GPUs
   both GPUs apply the identical AdamW step → weights stay identical
```

- **All-reduce:** every participant ends up with the elementwise sum (or mean) of everyone's tensors.
  The standard *ring* algorithm has each GPU send and receive $2\frac{n-1}{n}$ times the gradient size.
  For $n = 2$ that is 1× (≈0.5 GB of f32 gradients, or 0.25 GB in fp16).
- **When:** only once per *optimiser* step, after all accumulation micro-steps. Gradient accumulation
  makes communication cheap. At an estimated ~50 s per 512k-token step, even a slow PCIe transfer of
  0.5 GB is a fraction of a second *(estimate; Kaggle's GPU interconnect is not documented and is
  assumed to be PCIe without NVLink)*.
- **Implementation (planned):** NCCL through `cudarc` once single-GPU training is correct. Each GPU
  also needs a different slice of the data and identical optimiser hyper-parameters.
- **Scaling:** ~1.8× from 2 GPUs is the planning assumption *(estimate)*, not 2×, to allow for
  communication and synchronisation.

Bigger models need more than data parallelism: sharding optimiser state ([ZeRO](https://arxiv.org/abs/1910.02054)),
tensor parallelism ([Megatron-LM](https://arxiv.org/abs/1909.08053)), pipeline parallelism. Ember doesn't
need any of these, because 124M parameters plus optimiser state (~2.25 GB) fits easily on one T4.

## 9. Checkpoint and resume across 12-hour sessions

Kaggle sessions end after **12 hours**, and the weekly GPU quota is **~30 hours** (unpublished and
variable; see compute-research). A 2.5B-token run is therefore many sessions chained together. Every
session must resume **exactly** where the last one stopped.

What a checkpoint must contain, and why:

| Item | Size | Why it is needed |
|---|---|---|
| f32 master weights | ~0.5 GB | the model |
| AdamW $m$, $v$ | ~1.0 GB | without them, resuming resets momentum and causes a loss spike |
| step number | bytes | positions the LR schedule and Adam bias correction |
| loss scale $S$ + good-step counter | bytes | otherwise fp16 restarts at $2^{16}$ and may skip steps |
| RNG state(s) | bytes | reproducible shard shuffling and sampling after a resume |
| data cursor (shard id + offset per GPU) | bytes | so no tokens are skipped or seen twice |
| config + tokenizer hash + code version | bytes | guards against resuming with a mismatched setup |

About **1.5 GB** per checkpoint, written about every **30 minutes** (about 35 optimiser steps at an
estimated 10k tok/s). Write it to a temporary file and then rename, so a session killed mid-write can't
leave a corrupt "latest" checkpoint. Keep the last two. Format: safetensors for tensors (the same format
as the golden files), plus a small JSON for the scalars.

**Chaining sessions.** Each session pushes checkpoints to a private Hugging Face Hub repo (and to
`/kaggle/working`). The next session downloads the latest one and continues. Because the checkpoint is
on the Hub, the run is portable: it can resume on Modal, Lightning or Colab if Kaggle's quota changes.

**Resume test:** train $2k$ steps straight, and separately $k$ steps → save → reload → $k$ steps.
The loss curves should match, bit-for-bit on CPU and within float tolerance on GPU (atomic additions make
GPU summation order non-deterministic). On the CPU this is done:
[`ferrite-nn/tests/checkpoint.rs`](../../ferrite-nn/tests/checkpoint.rs) gets identical losses and weights,
and a second test shows the comparison fails if the optimiser moments are left out.

**Ferrite's checkpoint today** ([`checkpoint.rs`](../../ferrite-nn/src/checkpoint.rs)) is one safetensors
file: the weights under their parameter names, `opt.m.<name>` and `opt.v.<name>`, and metadata for the
step, the sampler RNG, the Adam step, the model configuration (loading into a different architecture
is refused) and, only when freezing made them differ, the per-parameter Adam steps. It is written to a
temporary file and renamed. Loading checks every tensor's name and shape before writing anything.
The fp16 loss scale, multi-GPU data cursors and Hub upload belong to the planned GPU run.

> [code reference: filled in after implementation — Kaggle session notebook]

## 10. The compute budget

**FLOPs.** The standard approximation for training compute is

$$C \approx 6ND$$

where $N$ is the parameter count and $D$ the number of training tokens: 2 FLOPs per parameter per token
forward, 4 backward ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). Including attention
(chapter 4 §11) gives ≈ 0.86 GFLOP per token for Ember.

**How many tokens?** [Chinchilla](https://arxiv.org/abs/2203.15556) found that for a fixed compute budget,
parameters and tokens should grow together, at roughly **20 tokens per parameter**. For 124M that is
≈ **2.5B tokens**: the target. 1B is the minimum credible run, and 3–4B is the stretch goal. (Chinchilla
is about compute-*optimal* training. Modern small models deliberately train far beyond it, e.g.
SmolLM2-135M on 2T tokens, because a smaller model that has seen more data is cheaper to *serve*. For
our budget, 2.5B is what we can afford.)

| Quantity | Value |
|---|---|
| $6ND$ at $N$ = 124.4M, $D$ = 2.5B | $1.87\times10^{18}$ FLOPs |
| including attention (0.86 GFLOP/token) | $2.15\times10^{18}$ FLOPs |

**Throughput assumptions** (all from compute-research; **[ESTIMATE]** unless noted):

| Reference | tokens/s |
|---|---|
| llm.c on one A100 40GB (measured, 49% MFU) | 177,968 |
| T4 FP32, PyTorch-style (reported, single/dual unstated) | ~7,400 |
| T4 fp16 PyTorch at 20–30% MFU | ~15–23k per GPU (estimate) |
| first Rust engine at 30–60% of PyTorch | ~5–12k per T4; ×~1.8 for 2×T4 (estimate) |

**Time to target:**

| Effective tok/s (2×T4) | Tokens per Kaggle week (30 h, 90% training) | Weeks to 2.5B | GPU-hours |
|---|---|---|---|
| 5k | ~0.49B | ~5 | ~139 |
| 10k | ~0.97B | ~2.6 | ~69 |
| 16k | ~1.56B | ~1.6 | ~43 |
| 30k (≈ PyTorch level) | ~2.9B | <1 | ~23 |

(Weekly tokens = tok/s × 108,000 s × 0.9. GPU-hours = 2.5B / tok/s / 3600, as wall-clock session hours
with both GPUs.) Modal's $30/month and Lightning's free credits could add roughly 0.5–1B tokens per month
*(estimate)*.

**What these numbers mean for MFU.** At 10k tok/s, the useful compute is
$10^4\times0.86\times10^9 = 8.6$ TFLOP/s across two T4s, about **6.6%** of their combined 130 TFLOP/s fp16
peak. At 16k it is about 10.6%. That sounds low, but the T4's 65 TF is a peak tensor-core figure on a 70 W
card. Sustained GEMM throughput is expected to be well below it (25–40 TF, unverified), and non-matmul
kernels are memory-bound (chapter 7). The real number will be measured and reported as is.

## 11. What a healthy run looks like

- Step 0 loss ≈ 10.8–11 (≈ $\ln V$).
- The loss drops quickly as the model learns token frequencies, then common word pairs, then slowly over
  the long tail.
- $\|g\|$ is fairly stable after warmup. Rising spikes usually come before loss spikes.
- In fp16: occasional skipped steps (loss-scale back-off) are normal. Frequent skips mean something
  overflows systematically. Check the logits, attention scores and LayerNorm variance.
- Validation loss tracks training loss. With less than one epoch of data there should be essentially no
  over-fitting gap.
- Before every long run, the **overfit-one-batch gate** (chapter 6): train repeatedly on one batch, and
  the loss must fall to nearly 0. If it doesn't, there is a bug and the run must not start.
