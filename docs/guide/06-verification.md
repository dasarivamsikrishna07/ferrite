# 06 — Verification: how we know it is right

A deep-learning engine can be wrong without crashing. A gradient with the wrong sign in one channel,
a missing `+=`, or a mask that is off by one position will still produce a loss that goes *down*,
just not as far as it should. You may not notice until weeks of GPU time have been spent. So
correctness is designed in from the start, with five independent layers of evidence (from
`DESIGN.md`):

| # | Check | Catches | When |
|---|---|---|---|
| 1 | Golden tests vs PyTorch | wrong forward maths, wrong gradient formulas, wrong conventions | every op, every commit |
| 2 | Finite-difference gradient checks | backward rules that disagree with their own forward | every op, on small shapes |
| 3 | Overfit one batch | wiring bugs in the full training loop | before every long run |
| 4 | Load real GPT-2 weights, match logits | architecture differences from GPT-2 | once the model exists |
| 5 | CUDA vs CPU kernel checks | GPU kernel bugs, precision problems | every CUDA kernel |

The checks are independent. Golden tests compare against someone else's implementation (PyTorch).
Finite differences compare against *mathematics*, with no other implementation involved. Logit matching
compares against a *trained* model, which exercises realistic value ranges that random test inputs
never reach.

## 1. Golden tests vs PyTorch

**Idea.** For every op, a Python script in `ferrite/reference/` uses PyTorch to generate random inputs
(fixed seed), runs the op forward, feeds a random upstream gradient `grad_out` backward, and saves
everything to a safetensors file. The Rust test loads the file, runs Ferrite's forward and backward on
the same inputs and `grad_out`, and compares.

**File contract** (`reference/GOLDEN_FORMAT.md`, summarised):

| Tensor name | Meaning |
|---|---|
| `in0`, `in1`, … | op inputs in argument order |
| `out` | forward output |
| `grad_out` | upstream gradient fed into backward (random, same shape as `out`) |
| `grad_in0`, … | gradient for each input that requires grad (absent for integer inputs) |

Metadata holds `op`, `params` (e.g. `{"eps": 1e-5}`), suggested `atol`/`rtol`, the torch version and
the seed. All tensors are F32 and C-contiguous. Scalars are stored with shape `[1]`. Token ids are F32
values holding integers (exact up to $2^{24}$).

Ops covered: `add`, `mul`, `matmul`, `transpose`, `reshape`, `sum`, `mean`, `softmax`, `gelu`,
`layernorm`, `embedding`, `cross_entropy`, `causal_attention`, plus two composition tests,
`gpt_block` (one full pre-LN block) and `gpt_tiny` (a whole tiny GPT from ids to the mean loss, with
gradients for every parameter).

**Why a random `grad_out`, not ones?** With $G = \mathbf 1$, many wrong backward rules happen to give
the right answer. Softmax's backward with $G = \mathbf 1$ is exactly zero (chapter 3 §5), so a softmax
backward that always returns zeros would pass. A random $G$ exercises the full vector-Jacobian product.

**Why these semantics must match exactly.** Small convention differences look like bugs or hide them:
biased vs unbiased variance in LayerNorm, the tanh vs exact GELU, mean vs sum reduction in the loss,
$-\infty$ vs a large negative number in the mask. The contract fixes each convention so that PyTorch's
choice and Ferrite's choice are the same by construction.

> [code reference: filled in after implementation — the reference/ generator script and the Rust golden-test harness]

## 2. Finite-difference gradient checks

**Idea.** The derivative is the limit of a difference quotient. For each input element $x_i$:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + h e_i) - f(x - h e_i)}{2h}.$$

To check a full backward pass with a scalar output, use $f(x) = \sum(\text{op}(x)\odot G)$ for a fixed
random $G$. Its gradient is exactly the vector-Jacobian product the backward rule computes.

**Why central differences?** By Taylor expansion, the one-sided difference $\frac{f(x+h)-f(x)}{h}$ has
error $O(h)$. The central difference cancels the $f''$ term and has error $O(h^2)$.

**Why f64?** There are two competing errors:

- *Truncation error* $\approx \frac{h^2}{6}|f'''|$, which shrinks as $h$ shrinks.
- *Rounding error* $\approx \frac{\varepsilon\,|f|}{h}$, which **grows** as $h$ shrinks, because
  $f(x+h)$ and $f(x-h)$ are nearly equal and subtracting them cancels most of their significant digits.

The total is smallest near $h\approx\varepsilon^{1/3}$. In f32 ($\varepsilon\approx 10^{-7}$) that is
$h\approx 5\times10^{-3}$, giving a best-case relative error around $10^{-4}$ to $10^{-5}$. That is too
loose to tell a subtle bug from noise. In f64 ($\varepsilon\approx 2\times10^{-16}$), $h\approx 10^{-5}$
gives errors around $10^{-10}$, a sharp test. So `DESIGN.md` specifies an **f64 path for gradient
checks**.

**Comparison metric.** Use relative error, so large and small gradients are judged fairly:

$$\text{rel} = \frac{|a - n|}{\max(|a|, |n|, \tau)},$$

where $a$ is the analytic gradient, $n$ the numeric one, and $\tau$ a small floor (e.g. $10^{-8}$) for
gradients that are truly zero.

**Caveats.**

- Use small shapes. Each element needs two forward passes.
- Avoid non-differentiable points (e.g. two equal maxima). Random continuous inputs make this unlikely.
- Integer inputs (ids, targets) are not perturbed.
- Gradient checks verify that backward is consistent with forward. They do **not** verify that forward
  is the *right* function. That is the golden tests' job.

## 3. Overfit one batch

**Idea.** Take one small batch (say 4 sequences × 64 tokens), and train on it repeatedly. A model with
millions of parameters can memorise a few hundred tokens, so the **loss must approach 0**.

What a failure tells you:

| Symptom | Likely cause |
|---|---|
| Loss never moves from ≈ $\ln V$ | gradients not reaching parameters; optimiser not applied; LR 0 |
| Loss falls, then plateaus well above 0 | a broken branch (e.g. attention output not added to the residual); causal mask leaking or over-masking |
| Loss becomes NaN | unstable softmax/logsumexp (missing max-subtraction); LR far too high |
| Loss goes to 0 *too easily* on fresh data too | the causal mask lets the model see the future: a leak |

This gate runs **before every long training run** (`DESIGN.md`). It costs seconds and protects days
of GPU quota.

A related check: at initialisation, the loss must be ≈ $\ln V\approx 10.82$ (chapter 5 §1). A much higher
starting loss means the logits are too large: wrong init scale, or a missing final LayerNorm.

## 4. Same weights, same logits: loading GPT-2

**Idea.** OpenAI's GPT-2 124M weights are public (on the Hugging Face Hub as `gpt2`). If Ferrite loads
those exact weights and produces the same logits as Hugging Face's `transformers` implementation on the
same input tokens, then Ferrite **is** GPT-2: every layer, every convention, and the order of operations.
The target is agreement to about $10^{-4}$ (`DESIGN.md`, week 3).

This is the strongest single test, because it uses trained weights. Random-weight tests keep values
small. Trained weights produce large activations, sharp softmaxes and outlier channels that expose
precision problems.

Known pitfalls the loader has to handle (these are facts about the published checkpoint):

- **`Conv1D` weight layout.** Hugging Face's GPT-2 stores its linear layers as `Conv1D` with weight
  shape `[in, out]`, the transpose of PyTorch's `nn.Linear` `[out, in]`. Depending on Ferrite's
  convention, these must be transposed on load. nanoGPT's `from_pretrained` does this for the
  `c_attn`, `c_proj`, `c_fc` weights.
- **Fused QKV.** `c_attn` produces Q, K and V concatenated along the output dimension, in that order.
- **Tied head.** There is no separate `lm_head` weight to load. The head is `wte`.
- **Vocab padding.** GPT-2 has 50,257 rows. If Ferrite pads to 50,304, the extra rows are zero-filled and
  only the first 50,257 logits are compared.
- **Attention mask buffers.** The checkpoint contains non-parameter buffers (e.g. `attn.bias`, the
  causal mask). Skip them.
- **GELU variant.** It must be the tanh approximation (`gelu_new` in HF's GPT-2 config).

The test also checks a full tokenizer round trip: `ferrite-tok` loading GPT-2's vocabulary must produce
the same ids as the reference tokenizer on a set of test strings (including Unicode, whitespace runs
and `<|endoftext|>`).

> [code reference: filled in after implementation — GPT-2 weight loader and the logit-comparison test, with the measured max error]

## 5. CUDA vs CPU kernel checks

In phase 2, every CUDA kernel has a CPU twin, and the CPU engine is the **reference oracle**. Each GPU
kernel is tested by running both on the same inputs and comparing forward outputs and gradients. Then
a whole training step is compared: the same batch, the same weights, one step on each backend, and the
resulting weights compared.

Because the CPU engine is itself verified against PyTorch (§1) and against mathematics (§2), these checks
form a chain: **math ⇄ CPU ⇄ PyTorch**, **CPU ⇄ GPU**.

fp16 kernels need looser tolerances than f32 kernels (§6), and they are also tested on *adversarial*
inputs: large logits (softmax overflow), long rows (accumulation error), and values near fp16's limits.

## 6. Tolerances, and why floats differ

Two correct implementations rarely produce bit-identical floats. The reasons:

1. **Summation order.** Floating-point addition is not associative (chapter 1 §7). A blocked CPU matmul,
   PyTorch's BLAS and cuBLAS all add the $K$ products of a dot product in different orders.
2. **Fused multiply-add (FMA).** $a\cdot b + c$ computed with one rounding (FMA) or two (separate
   multiply and add) gives different last bits. Compilers and BLAS libraries choose differently.
3. **Different maths functions.** `exp`, `tanh` and `sqrt` may be implemented differently (to within an
   ulp or two) across libraries and hardware. GPUs also have fast approximate intrinsics.
4. **Atomic additions on GPU.** The order of concurrent atomic adds varies from run to run, so results
   are not even deterministic between runs.
5. **Precision.** fp16 has ~3 significant digits, so fp16 kernels can't match f32 references beyond
   that.

**So tests compare with a tolerance** in the style of NumPy/PyTorch `allclose`:

$$|a_i - b_i| \le \text{atol} + \text{rtol}\cdot|b_i| \quad\text{for every element } i.$$

`atol` handles values near zero (where relative error is meaningless), and `rtol` scales with the
magnitude. Typical guidance (the actual per-op values are stored in each golden file's metadata):

| Comparison | Typical tolerance | Reasoning |
|---|---|---|
| f32 elementwise op vs PyTorch | ~1e-6 | one or two roundings |
| f32 reductions/matmul vs PyTorch | ~1e-5 – 1e-4 | error grows like $\sqrt{K}\,\varepsilon$ with reduction length |
| finite differences in f64 | rel ~1e-6 or tighter | §2 |
| GPT-2 logits vs HF | ~1e-4 | 12 layers of accumulated f32 rounding on values of magnitude ~10–100 |
| fp16 kernel vs f32 CPU | ~1e-2 – 1e-3 relative | fp16 epsilon ≈ 1e-3 |

**Report the maximum error, not just pass/fail.** A test that passes at 9e-5 against a 1e-4 threshold
should be looked at more closely than one at 1e-7.

**A sign that a tolerance is hiding a bug:** an error that grows with the size of the input in a way the
$\sqrt K$ argument doesn't explain, or that is concentrated in one position, one row or one channel.
Real rounding error is spread out. Bugs are usually structured.

## 7. Evidence that will be recorded

When the implementation lands, this section will hold the actual numbers:

> [code reference: filled in after implementation — table of every golden test with max abs/rel error; finite-difference results; overfit-one-batch loss curve; GPT-2 logit max error; CPU-vs-CUDA error per kernel]
