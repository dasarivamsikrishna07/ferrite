# 09 — Interview questions and model answers

Thirty questions an interviewer at an AI company is likely to ask about Ferrite and Ember, with short
answers. Each points to the chapter with the full explanation. Practise saying the answers out loud.
Then practise the follow-up, which is usually "show me the derivation" or "how did you test that?".

> Where an answer depends on measured results (throughput, final loss, HellaSwag), it currently gives
> the **plan or estimate**. Replace it with the real number once measured. Never quote an estimate as
> a result in an interview.

---

### Project overview

**1. Walk me through the project in two minutes.**
I wrote a deep-learning engine from scratch in Rust, called Ferrite. It has tensors with NumPy
broadcasting, define-by-run reverse-mode autograd with hand-derived backward passes, a module system
with parameter freezing, GPT-2 and Llama-style transformer layers, AdamW and a byte-level BPE tokenizer.
Every op's output and gradient is checked against PyTorch golden files (134 op cases) and finite
differences, and I verified the full architecture by loading OpenAI's GPT-2 124M weights: the logits match
Hugging Face's to 3.929e-4 and the 16-token greedy continuation is identical. I also used it for a
controlled ablation of modern upgrades (Experiment 01). The next step is Ember, a GPT-2-small-shaped model
trained on free Kaggle T4s, which first needs the data pipeline and the CUDA backend. (Ch. 0)

**2. Why build your own engine instead of using PyTorch?**
To show I understand what PyTorch does, not to replace it. Writing the backward passes, the
numerics and the kernels forces you to understand gradient flow, numerical stability and memory/compute
trade-offs, the things that matter when debugging real training runs. On the GPU, matmuls will still use cuBLAS,
because that is the right engineering choice. (Ch. 0, 7)

### Autograd

**3. How does your autograd work, and how is it different from PyTorch's?**
Define-by-run, with no separate tape: each op's output tensor records the op, its input tensors and
whatever its backward needs, so the graph is the tensors themselves. Backward sorts that graph
topologically with an explicit stack (no recursion, so very deep graphs work), walks it in reverse and
*accumulates* gradients into the inputs. Compared with PyTorch: a fixed set of a few dozen ops, each with a
hand-written backward; first-order only; no in-place ops in the graph, but in-place writes to parameters
bump a version counter, and backward refuses to run if a saved tensor changed; contiguous tensors only
(transpose copies); and a CPU engine meant to be the reference oracle for future GPU kernels. (Ch. 2 §6, §9, §10)

**4. Why reverse mode and not forward mode?**
The loss is one scalar and there are ~124M parameters. Reverse mode gets all 124M partial derivatives in
one backward pass, costing about 2× a forward pass. Forward mode gives the derivative along one input
direction per pass, so it would need 124M passes. (Ch. 2 §5)

**5. Why must gradients be accumulated with `+=`?**
If a tensor is used in more than one place, the multivariable chain rule *sums* the contributions. In GPT-2
that happens on every residual connection and in the tied embedding, which is used for both the input lookup
and the output head. Overwriting would silently drop gradient paths, and the loss would still go down, just
worse. (Ch. 2 §3, §8)

### Backward maths

**6. Derive the softmax backward.**
$\partial s_i/\partial z_j = s_i(\delta_{ij} - s_j)$. Contracting with upstream $g$ gives
$\bar z = s\odot(g - g\cdot s)$, with $g\cdot s$ one scalar per row. You never build the $V\times V$ Jacobian, and
you only need the saved output $s$. Check: a constant $g$ gives $\bar z = 0$, because shifting all the logits
doesn't change softmax. (Ch. 3 §5)

**7. What is the LayerNorm backward?**
With $g = G\odot\gamma$ and $\hat x = (x-\mu)r$: $\bar x = r\big(g - \text{mean}(g) - \hat x\odot\text{mean}(g\odot\hat x)\big)$,
$\bar\gamma = \sum G\odot\hat x$, $\bar\beta = \sum G$. The two subtracted terms come from $\mu$ and $\sigma$
depending on every input. A good check: each row of $\bar x$ sums to zero, because LayerNorm is invariant to
adding a constant to its input. (Ch. 3 §7)

**8. What is the matmul backward, and what changes when the weight is shared across the batch?**
$\bar A = GB^\top$, $\bar B = A^\top G$. If $B$ is a shared `[K,N]` weight applied to `[B,T,K]`, it is broadcast
over the batch, so its gradient is summed over the batch. In practice you flatten to `[(B·T),K]` and do one
big matmul. Backward is two matmuls, which is why it costs about 2× forward. (Ch. 3 §2)

**9. Why fuse softmax with cross-entropy?**
The fused gradient is simply $(P - \text{onehot})/N$: bounded, cheap and stable. Chaining a separate
$-\log$ and softmax backward involves $1/p$, which blows up for tiny probabilities. It also touches the
logits tensor (`[B·T, 50304]`, the largest activation) once instead of several times. (Ch. 3 §9)

**10. Why does softmax need max subtraction?**
$e^{z}$ overflows f32 at $z\approx 88$ and fp16 at $z\approx 11$, giving `inf/inf = NaN`. Subtracting the row max
leaves the result mathematically unchanged, because the factor cancels, and makes the largest exponent
exactly $e^0 = 1$. The same trick gives the stable logsumexp used in the loss. (Ch. 3 §5, §9)

### Architecture

**11. Why pre-LN instead of post-LN?**
Pre-LN normalises the input to each sub-layer and leaves the residual stream as an untouched identity path,
so gradients reach early layers without passing through a LayerNorm at every step. Xiong et al. (2020)
showed that post-LN has large gradients near the output at initialisation and depends on careful warmup,
while pre-LN trains stably. GPT-2 uses pre-LN plus a final LayerNorm. (Ch. 4 §3)

**12. Why scale attention scores by $1/\sqrt{d}$?**
With unit-variance $q$ and $k$, $q\cdot k$ has variance $d$ (std 8 for $d = 64$). Softmax then saturates to nearly
one-hot, and its gradient vanishes. Dividing by $\sqrt d$ restores unit variance. (Ch. 4 §4)

**13. What does the causal mask do, and why is training parallel while generation is sequential?**
It sets scores for future positions to $-\infty$, so position $t$ only sees tokens $\le t$. This lets one forward
pass train all $T$ next-token predictions at once without leaking the answers. At generation time the
future doesn't exist, so tokens come out one at a time, made cheap by the KV cache. (Ch. 4 §4, §12)

**14. Where do the 124M parameters come from?**
Per block, $12C^2 + 13C$ = 7.09M (attention $4C^2$, MLP $8C^2$, plus biases and LayerNorms). Twelve blocks
give 85.05M. Token embeddings $VC$ add 38.6M and positions $TC$ add 0.79M, so the total is 124.4M. The
non-embedding count (Kaplan's convention) is ≈85M, and Kaplan's $12LC^2$ shortcut gives 84.9M. (Ch. 4 §8)

**15. What is weight tying, and what does it do to the gradient?**
The output head uses $\text{wte}^\top$ instead of a separate `[C,V]` matrix. That saves 38.6M parameters
(almost a third of the model), and Press & Wolf found it helps perplexity. In autograd, `wte`'s gradient is
the sum of the embedding scatter-add and the head matmul gradient, which my `gpt_tiny` golden test
covers. (Ch. 4 §6)

**16. Explain the KV cache and its memory cost.**
Keys and values of past positions never change under causal attention, so you cache them per layer and
compute $q,k,v$ only for the new token. That makes each decode step $O(T)$ instead of recomputing everything.
Memory is $2\cdot L\cdot T\cdot C$ values per sequence: 18.9M values ≈ 75 MB in f32 at $T = 1024$.
Grouped-query attention divides that by $H/KV$, which is the main reason it exists. My cached logits are
bit-identical to the full forward. (Ch. 4 §12)

**17. How do temperature and top-k work?**
Temperature divides the logits by $\tau$ before softmax. $\tau<1$ sharpens (safer, more repetitive), $\tau>1$
flattens (more diverse, more errors). Top-k keeps the $k$ most likely tokens and renormalises, which cuts the
long tail of unlikely tokens that produces incoherent text. Greedy decoding tends to loop. In Ferrite,
`top_k = 0` means no filter, as in Hugging Face. (Ch. 4 §13)

### Training and numerics

**18. Adam vs AdamW, and why bias correction?**
Adam normalises each parameter's step by a running RMS of its gradient. With L2 added to the gradient, the
decay term is also divided by $\sqrt{\hat v}$, so parameters with large gradients barely decay. AdamW subtracts
$\eta\lambda\theta$ directly, decoupled from the adaptive scaling. Bias correction divides $m$ and $v$ by
$1-\beta^t$, because they start at zero and would be biased low early on. With $\beta_2 = 0.95$ the
correction on $v$ at step 1 is ×20. (Ch. 5 §3)

**19. Why warmup, and why cosine decay?**
At the start the weights are random and Adam's second-moment estimates rest on one or two samples, so
full-size steps can cause loss spikes the run never recovers from. Linear warmup (~700 steps) avoids that.
Cosine decay makes fast progress at high LR, then settles at low LR, and much of the final loss gain comes
from the low-LR tail. The total schedule length has to be fixed up front. (Ch. 5 §4)

**20. What is gradient clipping, and why use it?**
Compute the global L2 norm over all gradients. If it is above 1.0, scale every gradient down to norm 1.0.
The direction is preserved and only the step length is capped. It protects against rare huge-gradient
batches, and the logged norm is an early-warning signal of instability. If the norm is NaN or infinite,
my `clip_grad_norm` returns an error instead of scaling, and the step is skipped, so one bad batch can't
write NaN into the weights and Adam moments. (Ch. 5 §5)

**21. What breaks in fp16, and how do you fix it?**
Three things. (a) *Underflow:* gradients below ~6e-8 become zero, and below ~6e-5 lose precision. Fix with
dynamic loss scaling: multiply the loss by $S$ (e.g. $2^{16}$), unscale before the step, halve $S$ and skip the
step on inf/NaN, double it after 2000 clean steps. (b) *Overflow:* the maximum is 65,504, so $e^x$ overflows at
$x\approx11$ and sums of squares can overflow. Fix by keeping softmax, LayerNorm statistics, the loss and
grad-norm in f32, and accumulating matmuls in f32. (c) *Lost updates:* fp16's spacing near 1.0 is ~1e-3, so a
1e-4 update to a weight rounds to nothing. Fix with f32 master weights. (Ch. 1 §6, Ch. 5 §6)

**22. Why not just use bf16?**
bf16 has f32's exponent range, so it needs no loss scaling, and it is the modern default. But the T4 is
Turing (`sm_75`), whose tensor cores support fp16 and not bf16. bf16 is emulated there, measured about 4.3×
slower than fp16 on a Kaggle T4, and llm.c's default bf16 build can fail to compile for `sm_75`. On an A100 or H100 I
would use bf16. (Ch. 1 §6)

**23. How did you choose the number of training tokens?**
Chinchilla's compute-optimal ratio is ~20 tokens per parameter, so ≈2.5B tokens for 124M. Training
compute is $6ND\approx1.9\times10^{18}$ FLOPs. That is the target, with 1B as the minimum credible checkpoint.
Chinchilla optimises training compute only. Models meant for deployment are trained far longer
(SmolLM2-135M saw 2T tokens) because a small, over-trained model is cheaper to serve. (Ch. 5 §10)

### Verification

**24. How do you know your gradients are correct?**
Independent layers. (1) Golden tests: PyTorch writes inputs, outputs, a *random* upstream gradient and
the input gradients for 134 op cases, and Ferrite must match within a tolerance derived from PyTorch's own
f32-vs-f64 error; a manifest makes a skipped case a failure. (2) Central finite differences on every op.
(3) Overfit one batch. (4) Load real GPT-2 weights and match Hugging Face logits: 3.929e-4 max error,
16/16 greedy tokens. (5) Planned: every CUDA kernel tested against the CPU engine. Golden tests check
against another implementation, finite differences check against mathematics, and the GPT-2 test checks
against a trained model's realistic value ranges. (Ch. 6)

**25. Why f64 for gradient checks, and why not a `grad_out` of all ones?**
A finite difference subtracts two nearly equal numbers, so rounding error ≈ $\varepsilon/h$ grows as $h$
shrinks, while truncation error ≈ $h^2$ shrinks. In f32 the best you can get is ~1e-4 to 1e-5 relative error,
which is too loose to separate bugs from noise. In f64 it is ~1e-10. (Honest caveat: Ferrite's gradchecks
currently run in f32 with a loose 2e-2 threshold, and the golden tests provide the tight check; an f64 path
is planned.) A random upstream gradient matters because many wrong backward rules happen to be correct for
all-ones. Softmax's backward is identically zero for constant $g$. (Ch. 6 §1–2)

**26. Why don't your outputs match PyTorch bit for bit?**
Floating-point addition isn't associative, so different summation orders (blocked vs BLAS vs cuBLAS),
FMA vs separate multiply-add, different `exp`/`tanh` implementations and GPU atomics all change the last
bits. Tests use $|a-b|\le \text{atol} + \text{rtol}\,|b|$, with tolerances that grow with reduction length
(≈$\sqrt K\varepsilon$). I report the max error, not just pass/fail, and treat *structured* error (one row,
one channel) as a bug signal. (Ch. 6 §6)

### GPU and systems

**27. What is MFU, and what is yours?**
Model FLOPs Utilisation = tokens/s × model FLOPs per token ÷ peak hardware FLOP/s. For Ember that is
≈0.86 GFLOP/token. llm.c gets ~49% on an A100. *Planned/estimated* for Ember: at 10k tok/s on 2×T4 it would
be ~6.6% of the 130 TF fp16 peak. That is low partly because the T4's 65 TF is a tensor-core peak that a 70 W
card can't sustain, and partly because of memory-bound kernels. [Replace with the measured number.]
(Ch. 7 §8)

**28. What does "memory-bound" mean, and what does kernel fusion buy you?**
The T4 needs ~200 FLOPs per byte to be compute-bound. A large matmul has ~570 FLOP/byte, but GELU has
about 5, so its run time is set purely by memory traffic. In my estimate the GELU after the MLP's first
matmul costs about a quarter of that matmul's time. Fusion (bias+GELU, residual+LayerNorm,
softmax+cross-entropy, a single-pass AdamW) keeps intermediates in registers and removes those
round trips. I use cuBLAS for the matmuls themselves, with fp16 inputs and f32 accumulation on tensor
cores, rather than trying to out-tune NVIDIA. (Ch. 7 §3–5)

**29. How does training survive 12-hour Kaggle sessions, and how does 2-GPU data parallelism work?**
A checkpoint about every 30 minutes holds f32 weights, Adam $m$ and $v$ (~1.5 GB), the step, the loss scale,
the RNG and the data cursor. It is written atomically and pushed to a private Hugging Face repo, and the
next session resumes from it exactly. On the CPU I already test that $k$ steps + resume + $k$ steps matches
$2k$ straight steps bit for bit.
For data parallelism, each GPU holds a full replica, processes different micro-batches and accumulates
gradients. Once per optimiser step they all-reduce (average) gradients, about 0.5 GB, and apply identical
AdamW steps, so the replicas stay in sync. (Ch. 5 §8–9)

**30. How would you scale this to 1B parameters?**
For example, $L = 24$, $C = 2048$ gives $12LC^2\approx1.2$B. *Memory:* f32 weights + gradients + Adam = 16
bytes/param ≈ 19 GB for 1.2B before activations, which no longer fits on a T4. So: shard the optimiser state and
gradients (ZeRO / FSDP), use activation checkpointing (recompute in backward), and probably tensor
parallelism on bigger hardware. *Precision:* bf16 on A100/H100, with no loss scaling. *Attention:*
FlashAttention to avoid materialising `[T,T]`. *Compute:* Chinchilla suggests ~24B tokens for 1.2B parameters, so
$6ND\approx1.7\times10^{20}$ FLOPs, about 15 hours on 8×H100 SXM at 40% MFU (989 TF dense bf16 each). That is out of
reach of free T4s, and I would say so. *Architecture:* adopt the modern upgrades (RoPE, GQA, SwiGLU,
RMSNorm, possibly the Muon optimiser), each as a controlled ablation; Ferrite already has the first four
and my small-scale Experiment 01 measured them. The verification stack
(golden tests, gradient checks, CPU oracle) carries over unchanged, and at that scale it matters even more.
(Ch. 5 §8, Ch. 4 end)

---

## Bonus: questions to expect about results (fill in after training)

- "What val loss and HellaSwag did you get, at how many tokens, and how does that compare with GPT-2
  124M on the same data?" → see chapter 8 §3–4. Remember that ~0.45 points is one standard error.
- "What was the hardest bug?" → keep a bug log during implementation. Real stories beat rehearsed
  ones.
- "What were your tokens/s and where did the time go?" → the per-kernel time breakdown from chapter 7.

> [code reference: filled in after implementation — bug log and measured results summary]
