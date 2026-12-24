# 06 — Verification: how we know it is right

A deep-learning engine can be wrong without crashing. A gradient with the wrong sign in one channel,
a missing `+=`, or a mask that is off by one position will still produce a loss that goes *down*,
just not as far as it should. You may not notice until weeks of GPU time have been spent. So
correctness is designed in from the start, with five independent layers of evidence (from
[`DESIGN.md`](../ember/DESIGN.md)). The first four are in place; the fifth waits for the CUDA backend:

| # | Check | Catches | When |
|---|---|---|---|
| 1 | Golden tests vs PyTorch | wrong forward maths, wrong gradient formulas, wrong conventions | every op, every commit |
| 2 | Finite-difference gradient checks | backward rules that disagree with their own forward | every op, on small shapes |
| 3 | Overfit one batch | wiring bugs in the full training loop | before every long run |
| 4 | Load real GPT-2 weights, match logits | architecture differences from GPT-2 | once the model exists |
| 5 | CUDA vs CPU kernel checks (planned, M7) | GPU kernel bugs, precision problems | every CUDA kernel |

The checks are independent. Golden tests compare against someone else's implementation (PyTorch).
Finite differences compare against *mathematics*, with no other implementation involved. Logit matching
compares against a *trained* model, which exercises realistic value ranges that random test inputs
never reach.

## 1. Golden tests vs PyTorch

**Idea.** For every op, a Python script in `reference/` uses PyTorch to generate random inputs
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

Ops covered (134 op cases, listed in `reference/golden/MANIFEST.txt`): `add`, `sub`, `mul`, `div`
(each with several broadcast patterns), `matmul`, `matmul_t`, `transpose`, `reshape`, `concat`,
`index_select`, `gather`, `embedding`, `repeat_interleave`, `sum`, `mean`, `sum_dim`, `mean_dim`,
`max_dim` (including deliberate ties), `exp`, `log`, `relu`, `sigmoid`, `tanh`, `neg`, `sqrt`, `gelu`,
`silu`, `softmax`, `layernorm`, `rmsnorm`, `rope`, `cross_entropy`, `cross_entropy_masked`,
`causal_attention` and `gqa_attention`. Three composition tests come on top: `gpt_block` (one full
pre-LN block), `gpt_tiny` (a whole tiny GPT from ids to the mean loss, with gradients for every
parameter) and `llama_tiny` (the same for the Llama-style model).

**Nothing can be skipped silently.** The generator writes the manifest, and the Rust golden test fails
if a listed case did not run, if a golden file is not listed, if an expected input gradient is missing,
or if the golden directory or manifest is absent.

**Why a random `grad_out`, not ones?** With $G = \mathbf 1$, many wrong backward rules happen to give
the right answer. Softmax's backward with $G = \mathbf 1$ is exactly zero (chapter 3 §5), so a softmax
backward that always returns zeros would pass. A random $G$ exercises the full vector-Jacobian product.

**Why these semantics must match exactly.** Small convention differences look like bugs or hide them:
biased vs unbiased variance in LayerNorm, the tanh vs exact GELU, mean vs sum reduction in the loss,
$-\infty$ vs a large negative number in the mask. The contract fixes each convention so that PyTorch's
choice and Ferrite's choice are the same by construction.

**In the code:** the generator is [`reference/make_golden.py`](../../reference/make_golden.py), with the
explicit formulas in [`reference/ferrite_ref.py`](../../reference/ferrite_ref.py) (each cross-checked against
the PyTorch built-in to < 1e-10 in float64) and the re-validator `reference/check_golden.py`. The Rust
harness is [`ferrite-core/tests/golden.rs`](../../ferrite-core/tests/golden.rs) for op cases and
[`ferrite-nn/tests/gpt.rs`](../../ferrite-nn/tests/gpt.rs) for the model cases.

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

**What Ferrite does today** ([`ferrite-core/tests/gradcheck.rs`](../../ferrite-core/tests/gradcheck.rs)): the
gradchecks run in **f32**, because the engine has no f64 path, with $h = 10^{-2}$ and a pass threshold of
$2\times10^{-2}$ on $|a - n| / (1 + |n|)$. That threshold is loose (an open audit item); the observed worst
errors are far below it (4.84e-5 for the original ops, per the audit), and the golden tests supply the tight
comparison. An f64 gradcheck path is still the plan.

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
The target was agreement to about $10^{-4}$ (`DESIGN.md`). **Result:** the max absolute logit error is
**3.929e-4** on a 17-token prompt, through both the full forward and the KV cache, against an allowed
10× PyTorch's own f32-vs-f64 error; the 16-token greedy continuation is identical (16/16).

This is the strongest single test, because it uses trained weights. Random-weight tests keep values
small. Trained weights produce large activations, sharp softmaxes and outlier channels that expose
precision problems.

Known pitfalls the loader has to handle (these are facts about the published checkpoint):

- **`Conv1D` weight layout.** Hugging Face's GPT-2 stores its linear layers as `Conv1D` with weight
  shape `[in, out]`, the transpose of PyTorch's `nn.Linear` `[out, in]`. nanoGPT's `from_pretrained`
  transposes the `c_attn`, `c_proj`, `c_fc` weights for this reason. Ferrite stores every linear
  weight `[in, out]`, so they load without a transpose.
- **Fused QKV.** `c_attn` produces Q, K and V concatenated along the output dimension, in that order.
- **Tied head.** There is no separate `lm_head` weight to load. The head is `wte`.
- **Vocab padding.** GPT-2 has 50,257 rows. The loader uses them as they are (no padding); a padded
  vocabulary would need zero-filled extra rows and a comparison of only the first 50,257 logits.
- **Attention mask buffers.** The checkpoint contains non-parameter buffers (e.g. `attn.bias`, the
  causal mask). Skip them.
- **GELU variant.** It must be the tanh approximation (`gelu_new` in HF's GPT-2 config).

The test also checks a full tokenizer round trip: `ferrite-tok` loading GPT-2's vocabulary must produce
the same ids as the reference tokenizer on a set of test strings (including Unicode, whitespace runs
and `<|endoftext|>`).

**In the code:** the loader is `Gpt::from_hf_gpt2` in [`ferrite-nn/src/hf.rs`](../../ferrite-nn/src/hf.rs);
reference logits come from `reference/make_gpt2_logits.py`, and
[`ferrite-nn/tests/gpt2_weights.rs`](../../ferrite-nn/tests/gpt2_weights.rs) compares them. The 548 MB weights
file is not in the repository, so that test is `#[ignore]`d in a plain `cargo test` (it shows as
"ignored", never as a silent pass); CI runs it in a separate job that downloads the pinned weights and
verifies their SHA-256. The tokenizer round trip is checked separately: `ferrite-tok` matches `tiktoken`
on 29 edge cases in CI and on 5,532,654 TinyStories tokens locally.

## 5. CUDA vs CPU kernel checks

*Planned (M7); no CUDA code exists yet.* Every CUDA kernel will have a CPU twin, and the CPU engine is the **reference oracle**. Each GPU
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

## 7. Evidence recorded so far

| Check | Result | Where |
|---|---|---|
| Golden op cases | 134/134 pass, each within its own tolerance | `cargo test -p ferrite-core --test golden` |
| Whole-model goldens | `gpt_tiny` loss 5.185013 and `llama_tiny` loss 5.617758, both equal to PyTorch; worst gradient errors 1.45e-6 and 1.13e-6 | `ferrite-nn/tests/gpt.rs` |
| Finite differences | every op checked; worst 4.84e-5 on the original ops (audit) | `ferrite-core/tests/gradcheck.rs` |
| Overfit one batch | every architecture variant overfits | `ferrite-nn/tests/gpt.rs` |
| GPT-2 124M logits vs Hugging Face | max abs error 3.929e-4; 16/16 greedy tokens | `ferrite-nn/tests/gpt2_weights.rs` |
| Resume | bit-identical losses and weights | `ferrite-nn/tests/checkpoint.rs` |
| KV cache vs full forward | bit-identical logits at every position | `ferrite-nn/tests/kv_cache.rs` |
| CPU vs CUDA | not yet (no CUDA backend) | |

Per-file errors are printed by the tests (`--nocapture`). The full, dated record is
[IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md).

> [code reference: filled in after implementation — CPU-vs-CUDA error per kernel]
