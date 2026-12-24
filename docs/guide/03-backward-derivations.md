# 03 — Backward-pass derivations for every Ferrite op

This chapter derives the gradient rule for every operation in Ferrite's golden-test contract
(`reference/GOLDEN_FORMAT.md`). Each section gives:

- **Forward:** what the op computes, with shapes.
- **Backward:** given the upstream gradient $G = \partial L/\partial(\text{out})$ (same shape as the
  output), the gradient with respect to each input.
- **Check:** a property you can verify by hand or in a test.

Conventions: $G$ is the upstream gradient, $\bar X$ means $\partial L/\partial X$, $\odot$ is
elementwise product, and $\mathbf{1}[\cdot]$ is 1 if the condition is true and 0 otherwise. Every
gradient has exactly the shape of the tensor it belongs to. Checking shapes is the fastest way to catch
a wrong formula.

**In the code:** every op's forward and backward live in
[`ferrite-core/src/ops.rs`](../../ferrite-core/src/ops.rs) (binary ops, matmul, shape ops, norms, softmax,
RoPE, losses) and [`ferrite-core/src/ops_ext.rs`](../../ferrite-core/src/ops_ext.rs) (unary ops, axis
reductions, concat, index_select, gather). Each backward is one arm of `Op::backward`, and its comment
states the formula derived here. Sections 1–11 cover the GPT-2 ops, 12–15 the Llama-style ops, and
16–22 the general tensor ops.

---

## 1. `add`, `sub`, `mul` and `div`, with broadcasting

**Forward.** $a$ and $b$ are broadcast to a common output shape by the NumPy rule (chapter 1 §4):
align the shapes at the last dimension; each pair of sizes must be equal or contain a 1. Either
operand may be the broadcast one, e.g. `[B,T,C] + [C]` or `[N,C] / [N,1]`.

$$\text{add: } y = a + b,\quad \text{sub: } y = a - b,\quad \text{mul: } y = a\odot b,\quad \text{div: } y = a \oslash b.$$

**Backward, same shapes** (elementwise local derivatives):

| op | $\partial y/\partial a$ | $\partial y/\partial b$ | so $\bar a$, $\bar b$ |
|---|---|---|---|
| add | 1 | 1 | $G$, $G$ |
| sub | 1 | −1 | $G$, $-G$ |
| mul | $b$ | $a$ | $G\odot b$, $G\odot a$ (the product rule) |
| div | $1/b$ | $-a/b^2$ | $G\oslash b$, $-G\odot (a\oslash b)\oslash b$ |

For div, Ferrite computes $\bar b$ as $-G\cdot((a/b)/b)$, the order of operations PyTorch's derivative
formula uses, rather than $-Ga/b^2$; it has the same singularity as the forward pass at $b = 0$.

**Backward, broadcast.** When an operand is broadcast, each of its elements is *used* at many output
positions. By the multivariable chain rule (chapter 2, §3), its gradient is the sum over all those
uses: compute the full-size gradient from the table above, then **sum it over every dimension the
operand was broadcast along** (dimensions where it had size 1, or that it lacked), and reshape to the
operand's shape. For a bias $b$: `[C]` broadcast to `[B,T,C]`,

$$\bar b_c = \sum_{b,t} G_{b,t,c} \quad\text{(add)},\qquad
\bar b_c = \sum_{b,t} (G\odot a)_{b,t,c}\quad\text{(mul)}.$$

The same reduction applies to $a$ when it is the smaller operand.

**Rule of thumb:** *broadcast in the forward pass ⇔ sum in the backward pass.* This is how the
gradient of a bias is the sum of the upstream gradient over the batch and time dimensions.

**Check.** For `[B,T,C] + [C]` with $G$ all ones, $\bar b_c = B\cdot T$ for every $c$. For `[N,C] + [N,1]`,
$\bar b_n = \sum_c G_{n,c}$: the reduction runs over the dimension that was size 1.

## 2. `matmul` (batched)

**Forward.** $A$: `[..., M, K]`. $B$: `[K, N]` (shared across the batch) or `[..., K, N]` (one per
batch element). $C = AB$: `[..., M, N]`, with

$$C_{mn} = \sum_k A_{mk} B_{kn}.$$

**Derivation.** $\bar A_{mk} = \sum_n \frac{\partial L}{\partial C_{mn}}\frac{\partial C_{mn}}{\partial A_{mk}} = \sum_n G_{mn} B_{kn} = (G B^\top)_{mk}$.
In the same way, $\bar B_{kn} = \sum_m A_{mk} G_{mn} = (A^\top G)_{kn}$.

$$\boxed{\bar A = G\,B^\top,\qquad \bar B = A^\top G}$$

**Shapes.** $G B^\top$: `[M,N]·[N,K] = [M,K]` ✔. $A^\top G$: `[K,M]·[M,N] = [K,N]` ✔.

**Batched.** If $B$ has its own batch dims, apply the formulas per batch element. If $B$ is a shared
`[K, N]` weight (the usual case for a Linear layer applied to `[B,T,C]`), it is *broadcast* over the
batch, so by §1 its gradient is **summed** over the batch:

$$\bar B = \sum_{\text{batch}} A_b^\top G_b = A_{\text{flat}}^\top G_{\text{flat}},$$

where $A_{\text{flat}}$ is $A$ reshaped to `[(batch·M), K]`. A single large matmul is both correct and
fast.

**Cost.** Forward is $2MNK$ FLOPs, and backward is two matmuls of the same size ($4MNK$). This is the
origin of "backward ≈ 2× forward".

**Check.** With $A=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $B=I$ and $G$ all ones: $\bar A = G I = $ all ones,
and $\bar B = A^\top G = \begin{pmatrix}4&4\\6&6\end{pmatrix}$ (the column sums of $A$, repeated).

## 3. `transpose` and `reshape`

**Transpose** swaps two dims (`dim0`, `dim1`). Ferrite makes a materialised copy. Each output element is
exactly one input element moved somewhere else, so the gradient moves back the same way:

$$\bar a = \text{transpose}(G,\ \text{dim0},\ \text{dim1}).$$

**Reshape** keeps the elements in the same order and changes only the shape:

$$\bar a = \text{reshape}(G,\ \text{shape of } a).$$

**Check.** Both are permutations of elements, so $\sum \bar a = \sum G$, and applying the op twice
gives back the identity.

## 4. `sum` and `mean` (all elements → `[1]`)

**Forward.** $s = \sum_i a_i$, or $m = \frac{1}{n}\sum_i a_i$, where $n$ is the number of elements.
$G$ is a single number $g$.

**Backward.** $\partial s/\partial a_i = 1$ and $\partial m/\partial a_i = 1/n$, so

$$\bar a = g\cdot\mathbf{1}\quad(\text{sum}),\qquad \bar a = \frac{g}{n}\cdot\mathbf{1}\quad(\text{mean}).$$

**Check.** For mean, $\sum_i \bar a_i = g$.

## 5. `softmax` (over the last dim)

**Forward** (per row $z\in\mathbb{R}^V$):

$$s_i = \frac{e^{z_i}}{\sum_j e^{z_j}}.$$

**Numerical stability.** Compute $e^{z_i - \max_j z_j}$ instead. The result is mathematically identical
(the factor $e^{-\max}$ cancels between numerator and denominator), but the largest exponent becomes
$e^0 = 1$. Without it, a logit of 100 gives $e^{100}\approx 2.7\times10^{43}$, which overflows f32 to
`inf`, and `inf/inf = NaN`. In fp16, overflow already happens at $e^{11.1}$ (65,504).

**Jacobian.** Using the quotient rule:

$$\frac{\partial s_i}{\partial z_j} = s_i(\mathbf{1}[i=j] - s_j).$$

**Vector-Jacobian product.** You never build the $V\times V$ Jacobian. Contract it with $g$ directly:

$$\bar z_j = \sum_i g_i\, s_i(\mathbf{1}[i=j]-s_j) = s_j g_j - s_j\sum_i g_i s_i.$$

$$\boxed{\bar z = s\odot\big(g - (g\cdot s)\big)}$$

where $g\cdot s$ is one scalar per row. Backward needs only the saved **output** $s$, not the input $z$.

**Check.** If $g$ is constant across a row ($g = c\mathbf{1}$), then $g\cdot s = c$ and $\bar z = 0$. This
makes sense: adding a constant to all the logits does not change the softmax. Also, $\sum_j \bar z_j = 0$
for every row.

## 6. `gelu` (tanh approximation)

**Forward** (GPT-2's approximation, from [Hendrycks & Gimpel](https://arxiv.org/abs/1606.08415)):

$$y = \tfrac12 x\,(1 + \tanh u),\qquad u = \sqrt{2/\pi}\,\big(x + 0.044715\,x^3\big).$$

**Derivative.** Apply the product rule, using $\frac{d}{du}\tanh u = 1 - \tanh^2 u$:

$$\frac{dy}{dx} = \tfrac12(1+\tanh u) \;+\; \tfrac12 x\,(1-\tanh^2 u)\,\sqrt{2/\pi}\,\big(1 + 3\cdot0.044715\,x^2\big).$$

$$\bar x = G\odot\frac{dy}{dx}.$$

Backward needs the input $x$ (to recompute $u$ and $\tanh u$). This rule is elementwise, so it has no
cross-element terms.

**Check.** At $x=0$: $\tanh 0 = 0$, so $dy/dx = 0.5$. For large positive $x$, $dy/dx\to 1$, and for large
negative $x$, $dy/dx \to 0$. GPT-2 uses the tanh form, which differs from the exact
$x\Phi(x)$ GELU by a small amount (below $10^{-3}$). That is still far larger than f32 test tolerances, so the golden files must use `approximate='tanh'` in PyTorch.

## 7. `layernorm` (full derivation)

**Forward** (per row $x\in\mathbb{R}^C$, with learned $\gamma,\beta\in\mathbb{R}^C$ and biased variance,
[Ba et al., 2016](https://arxiv.org/abs/1607.06450)):

$$\mu = \tfrac1C\sum_i x_i,\quad \sigma^2 = \tfrac1C\sum_i (x_i-\mu)^2,\quad r = (\sigma^2+\epsilon)^{-1/2},$$
$$\hat x_i = (x_i-\mu)\,r,\qquad y_i = \gamma_i\hat x_i + \beta_i.$$

Ember uses $\epsilon = 10^{-5}$. Saved for backward: $\hat x$ (or $\mu$) and $r$ for each row.

**Parameter gradients.** $\gamma$ and $\beta$ are broadcast over every row (all $B\cdot T$ positions), so
by §1:

$$\bar\beta = \sum_{\text{rows}} G,\qquad \bar\gamma = \sum_{\text{rows}} G\odot\hat x.$$

**Input gradient.** Let $g_i = G_i\gamma_i$ (the gradient arriving at $\hat x_i$). We need
$\partial\hat x_i/\partial x_j$. Both $\mu$ and $r$ depend on every $x_j$.

1. $\partial\mu/\partial x_j = 1/C$.
2. $\partial\sigma^2/\partial x_j = \frac{2}{C}(x_j-\mu) - \frac{2}{C}\sum_i(x_i-\mu)\cdot\frac1C = \frac{2}{C}(x_j-\mu)$.
   The second term vanishes because $\sum_i (x_i-\mu) = 0$.
3. $\partial r/\partial x_j = -\tfrac12(\sigma^2+\epsilon)^{-3/2}\cdot\frac{2}{C}(x_j-\mu) = -\frac{r^3 (x_j-\mu)}{C}$.
4. Therefore
   $$\frac{\partial \hat x_i}{\partial x_j} = r\Big(\mathbf 1[i=j] - \tfrac1C\Big) + (x_i-\mu)\frac{\partial r}{\partial x_j}
   = r\Big(\mathbf 1[i=j] - \tfrac1C - \tfrac{\hat x_i\hat x_j}{C}\Big).$$
5. Contract this with $g$:
   $$\bar x_j = \sum_i g_i\,\frac{\partial\hat x_i}{\partial x_j} = r\Big(g_j - \tfrac1C\sum_i g_i - \hat x_j\cdot\tfrac1C\sum_i g_i\hat x_i\Big).$$

**Final compact formula** (per row):

$$\boxed{\bar x = r\Big(g - \operatorname{mean}(g) - \hat x\odot\operatorname{mean}(g\odot\hat x)\Big),\qquad g = G\odot\gamma}$$

This is the same formula llm.c's `layernorm_backward` uses. Its two means are per row, so the backward
pass costs two reductions per row, the same as the forward pass.

**Check.** For each row, $\sum_j\bar x_j = r\big(C\,\text{mean}(g) - C\,\text{mean}(g) - \text{mean}(g\hat x)\sum_j\hat x_j\big) = 0$,
because $\sum_j\hat x_j = 0$. LayerNorm's output doesn't change if you add a constant to $x$, so its
gradient has no component in that direction. A second check: $\sum_j \bar x_j\hat x_j \approx 0$, which is
exact when $\epsilon=0$, because the output also doesn't change when $x$ is scaled.

## 8. `embedding` (gather → scatter-add)

**Forward.** ids: `[B,T]` (integers), table: `[V,C]`. Output: `[B,T,C]`, with

$$y_{b,t,:} = \text{table}_{\text{ids}_{b,t},:}.$$

**Backward.** Row $v$ of the table is used at every position where $\text{ids}_{b,t}=v$. Following §1
(sum over uses):

$$\boxed{\overline{\text{table}}_{v,:} = \sum_{(b,t):\ \text{ids}_{b,t}=v} G_{b,t,:}}$$

This is a **scatter-add**. Rows whose token never appears in the batch get zero gradient. The ids
themselves get no gradient (they are integers).

**GPU note.** Many threads may add to the same row at once (common tokens such as "the" appear hundreds
of times in a batch), so a naive parallel version races. The options are atomic adds, which are fast
but make the floating-point summation order non-deterministic, or sorting/bucketing positions by id
first. llm.c takes the second approach to keep the result deterministic.

**Check.** If the same id appears at two positions, its row gradient is the *sum* of the two upstream
rows. A test with repeated ids catches the `=` instead of `+=` bug.

## 9. `cross_entropy`, fused with log-softmax

**Forward.** logits $Z$: `[N,V]` (N = B·T positions), targets $t$: `[N]` (integers). Output: a mean
scalar.

$$L = \frac1N\sum_{n=1}^N -\log p_{n,t_n},\qquad p_{n,:} = \operatorname{softmax}(Z_{n,:}).$$

Computed stably as $-\log p_{n,t} = \operatorname{logsumexp}(Z_{n,:}) - Z_{n,t}$, with
$\operatorname{logsumexp}(z) = m + \log\sum_j e^{z_j - m}$ and $m = \max_j z_j$. The probabilities are never
formed and then logged, which avoids $\log 0 = -\infty$.

**Derivation.** $\partial\,\operatorname{logsumexp}(z)/\partial z_j = p_j$, and $\partial z_t/\partial z_j = \mathbf 1[j=t]$. Therefore:

$$\boxed{\bar Z_{n,j} = \frac{g}{N}\big(p_{n,j} - \mathbf 1[j = t_n]\big)}\qquad\text{i.e. } \bar Z = \frac{g}{N}(P - \text{onehot}(t)).$$

Here $g$ is the upstream gradient of the scalar loss (1.0 in training; a random value in the golden
files).

**Why fuse?** Chaining the generic softmax backward (§5) with the backward of $-\log$ involves
$1/p_{n,t}$, which blows up when $p$ is tiny. The fused form is a subtraction of two bounded numbers.
It is simpler, faster (one pass over the `[N,V]` logits, which is the largest activation in the model:
`B·T·50304` values) and numerically safe.

**Check.** Each row of $\bar Z$ sums to 0 (probabilities sum to 1, the one-hot sums to 1). At
initialisation, when the predictions are roughly uniform, $L\approx\ln V = \ln 50257 \approx 10.82$. That is
the first sanity check of any training run.

## 10. `causal_attention` (composed)

**Forward.** $Q, K, V$: `[B,H,T,D]`. For each batch element and head:

$$S = \frac{QK^\top}{\sqrt D}\ \ [T,T],\qquad S_{ij} \leftarrow -\infty\ \text{ if } j > i\ \ (\text{causal mask}),$$
$$P = \operatorname{softmax}_{\text{row}}(S),\qquad O = PV\ \ [T,D].$$

**Backward.** Apply the rules above in reverse order. Upstream $\bar O$ = G: `[B,H,T,D]`.

| Step | Formula | Shape check |
|---|---|---|
| $O = PV$ (matmul, §2) | $\bar V = P^\top \bar O$, $\ \bar P = \bar O V^\top$ | `[T,T]·[T,D]`, `[T,D]·[D,T]` ✔ |
| $P = \text{softmax}(S)$ (§5) | $\bar S = P\odot(\bar P - \text{rowsum}(\bar P\odot P))$ | `[T,T]` ✔ |
| mask | masked entries have $P_{ij}=0$, so $\bar S_{ij} = 0$ automatically | — |
| $S = QK^\top/\sqrt D$ (§2) | $\bar Q = \bar S K/\sqrt D$, $\ \bar K = \bar S^\top Q/\sqrt D$ | `[T,T]·[T,D]` ✔ |

Saved for backward: $Q, K, V$ and $P$ (the probabilities). $P$ is the $O(T^2)$ memory cost discussed
in chapter 1. FlashAttention ([Dao et al., 2022](https://arxiv.org/abs/2205.14135)) avoids storing $P$ by
recomputing it block by block in backward. Ferrite does not implement FlashAttention, and official FA2
does not support the T4's Turing architecture anyway (only a separate, partial community port does).

**Check.** Query position 0 can only attend to key 0, so $P_{00}=1$ and
$\bar S_{0,0} = 1\cdot(\bar P_{00} - \bar P_{00}) = 0$. Therefore **$\bar Q_0 = 0$ exactly**. Likewise the last
key $K_{T-1}$ is seen only by the last query, so $\bar V_{T-1} = P_{T-1,T-1}\,\bar O_{T-1}$. Both make good
unit tests of the mask.

## 11. Composed tests: `gpt_block`, `gpt_tiny` and `llama_tiny`

No new rules appear here. A GPT block is
$x_1 = x + \text{Attn}(\text{LN}_1(x))$, $x_2 = x_1 + \text{MLP}(\text{LN}_2(x_1))$, built entirely from the ops
above (chapter 4). These golden cases, plus `llama_tiny` (the same test for the Llama-style model,
built from §12–15), test the *composition*: that backward visits the graph in the right order, that residual branches accumulate gradients (§2 of chapter 2), and that the tied embedding receives
the sum of its input-lookup gradient (§8) and its output-projection gradient (§2). A bug that cancels
out in single-op tests, such as a missing `+=`, shows up here.

**In the code:** the op golden harness is
[`ferrite-core/tests/golden.rs`](../../ferrite-core/tests/golden.rs) and the whole-model cases (`gpt_block`,
`gpt_tiny`, `llama_tiny`) run in [`ferrite-nn/tests/gpt.rs`](../../ferrite-nn/tests/gpt.rs). Each golden file
carries its own tolerances, derived from PyTorch's measured f32-vs-f64 error
([`reference/GOLDEN_FORMAT.md`](../../reference/GOLDEN_FORMAT.md), Appendix B).

## 12. `rmsnorm`

**Forward** (per row, learned gain $w$, no mean subtraction and no bias):

$$r = \Big(\tfrac1C\sum_i x_i^2 + \epsilon\Big)^{-1/2},\qquad \hat x = x\,r,\qquad y = w\odot\hat x.$$

**Backward.** $\bar w = \sum_{\text{rows}} G\odot\hat x$. For the input, let $g = G\odot w$. Since
$\partial r/\partial x_j = -r^3 x_j / C$, the LayerNorm derivation (§7) goes through with $\mu = 0$ and loses its
$\operatorname{mean}(g)$ term:

$$\boxed{\bar x = r\big(g - \hat x\odot\operatorname{mean}(g\odot\hat x)\big)}$$

**Check.** RMSNorm's output does not change when $x$ is scaled, so $\sum_j \bar x_j \hat x_j \approx 0$ (exact when
$\epsilon = 0$). Unlike LayerNorm, the row sum of $\bar x$ is *not* zero, because adding a constant does change the
output.

## 13. `silu` (used by SwiGLU)

**Forward.** $y = x\,\sigma(x)$, with $\sigma(x) = 1/(1+e^{-x})$.

**Backward.** $\sigma'(x) = \sigma(1-\sigma)$, so by the product rule

$$\bar x = G\odot\sigma(x)\big(1 + x(1-\sigma(x))\big).$$

SwiGLU is then $h = \operatorname{silu}(xW_g)\odot(xW_u)$, a composition of matmul, silu and mul; it needs no rule of its
own. **Check.** At $x = 0$ the derivative is $\tfrac12$.

## 14. `rope` (rotary position embedding)

**Forward.** For each position $p$ and each pair $(x_i, x_{i+D/2})$ of a head's vector, rotate by the angle
$\theta_{p,i} = p\cdot\text{base}^{-2i/D}$:

$$\begin{pmatrix}y_i\\ y_{i+D/2}\end{pmatrix} = R(\theta)\begin{pmatrix}x_i\\ x_{i+D/2}\end{pmatrix},\qquad R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}.$$

**Backward.** The map is linear with matrix $R(\theta)$, so the gradient is multiplied by its transpose, and
$R(\theta)^\top = R(-\theta)$:

$$\boxed{\bar x = R(-\theta)\,G}\quad\text{(per pair): rotate the gradient back by the same angle.}$$

Only the cos/sin tables are needed, not the input values. **Check.** A rotation preserves length, so
$\lVert\bar x\rVert = \lVert G\rVert$ for every pair.

## 15. `repeat_interleave` (grouped-query attention)

**Forward.** Each slice along `dim` is copied `reps` times in place: `[B, KV, T, D]` → `[B, KV·reps, T, D]`,
so query head $h$ reads key/value head $\lfloor h/\text{reps}\rfloor$.

**Backward.** Each input slice was used `reps` times, so (§1, sum over uses) its gradient is the sum of the
gradients of its copies:

$$\bar a_{g} = \sum_{r=0}^{\text{reps}-1} G_{g\cdot\text{reps}+r}.$$

## 16. `matmul_t` (the tied LM head without a transpose)

**Forward.** $Y = A B^\top$ with $A$: `[..., K]` (flattened to `[R, K]`) and $B$: `[N, K]`. This is the head
$x\cdot\text{wte}^\top$ computed straight from `wte` `[V, C]`, without materialising a `[C, V]` copy.

**Backward.** Apply §2 to $B' = B^\top$: $\bar A = G B'^\top = G B$ and $\bar B' = A^\top G$, so

$$\boxed{\bar A = G\,B,\qquad \bar B = G^\top A.}$$

Both are ordinary matmuls on the stored layouts, so no transposed copy is needed in backward either.

## 17. Axis reductions: `sum_dim` and `mean_dim`

**Forward.** Reduce one dimension of size $n$: $y = \sum_j a_{\dots,j,\dots}$ (or $\tfrac1n\sum_j$), with
`keepdim` deciding whether the reduced dimension stays as size 1.

**Backward.** Every element of the slice contributed with derivative 1 (or $1/n$), so the output gradient is
**broadcast back** along the reduced dimension:

$$\bar a_{\dots,j,\dots} = G_{\dots} \quad(\text{sum}),\qquad \bar a_{\dots,j,\dots} = G_{\dots}/n \quad(\text{mean}).$$

This is the mirror image of §1: *broadcast in forward ⇔ sum in backward*, and *sum in forward ⇔ broadcast in
backward*. **Check.** For mean, the gradients along each reduced slice sum to that slice's $G$.

## 18. `max_dim` (and the tie rule)

**Forward.** $y = \max_j a_{\dots,j,\dots}$ over one dimension. The index $j^*$ of the chosen element is saved.

**Backward.** Locally, $y = a_{j^*}$: a copy of one element. So only that element gets the gradient:

$$\bar a_{\dots,j,\dots} = G_{\dots}\cdot\mathbf 1[j = j^*].$$

**Ties.** With several equal maxima, $\max$ is not differentiable, and a rule must be chosen. Ferrite follows
PyTorch's CPU `torch.max(dim)`: $j^*$ is the **first** position holding the maximum (lowest index), and the
whole gradient goes there. If the slice contains NaN, the result is NaN and the gradient goes to the first
NaN. (`torch.amax` differs: it splits the gradient evenly among ties.) The `max_dim_ties_*` golden cases
contain deliberate ties. `argmax_dim` returns the same $j^*$ indices and is not differentiable.

## 19. Elementwise unary ops

Each is $y_i = f(a_i)$, so $\bar a = G\odot f'(a)$. Ferrite recomputes $f'$ from the saved input.

| op | $f(a)$ | $f'(a)$, as computed | domain notes |
|---|---|---|---|
| `exp` | $e^a$ | $e^a$ | |
| `log` | $\ln a$ | $1/a$ | $a > 0$; $\bar a = G/a$ |
| `sqrt` | $\sqrt a$ | $1/(2\sqrt a)$ | $a > 0$; infinite at 0 |
| `relu` | $\max(a, 0)$ | $\mathbf 1[a > 0]$ | the kink at 0 gets gradient 0 (PyTorch's `threshold_backward`) |
| `sigmoid` | $\sigma(a)$ | $\sigma(a)(1-\sigma(a))$ | |
| `tanh` | $\tanh a$ | $1-\tanh^2 a$ | |
| `neg` | $-a$ | $-1$ | needs nothing saved |

**Check.** At $a = 0$: sigmoid' $= \tfrac14$, tanh' $= 1$. The gradchecks place inputs away from the kink of
relu and inside the domain of log and sqrt, because a finite difference across those points is meaningless.

## 20. `concat`

**Forward.** Join tensors along one dimension; each input occupies a contiguous range of that dimension.

**Backward.** Each output element is a copy of exactly one input element, so the gradient is **sliced** back:
input $k$ receives the block of $G$ in its range. **Check.** The slices partition $G$, so the input gradients
together contain every element of $G$ exactly once.

## 21. `index_select` and `gather` (scatter-add)

**Forward.** `index_select(dim, idx)` picks whole slices: $y_{\dots,j,\dots} = a_{\dots,\text{idx}_j,\dots}$.
`gather(dim, idx)` picks one element per output position, with an index tensor of the output's shape:
$y_{\dots,j,\dots} = a_{\dots,\text{idx}_{\dots,j,\dots},\dots}$. `embedding` (§8) is `index_select` on dimension 0.

**Backward.** Each output element copies one input element, and an index may appear many times. Summing over
uses (§1) gives a **scatter-add**:

$$\bar a_{\dots,i,\dots} = \sum_{j:\ \text{idx}_j = i} G_{\dots,j,\dots}\quad(\text{index\_select; PyTorch's } \texttt{index\_add}),$$

and likewise per element for `gather` (PyTorch's `scatter_add`). Input elements never selected get 0; the
indices get no gradient. **Check.** A repeated index must receive the *sum* of its gradients; the golden cases
include repeated indices.

## 22. `cross_entropy_masked` (`ignore_index`)

**Forward.** As §9, but rows whose target equals `ignore_index` are left out, and the mean is over the
$N_{\text{valid}}$ rows that are kept:

$$L = \frac{1}{N_{\text{valid}}}\sum_{n:\ t_n\neq \text{ignore}} -\log p_{n,t_n}.$$

**Backward.** The same fused rule as §9 for kept rows, with $N_{\text{valid}}$ in place of $N$; ignored rows did not
enter the loss, so their gradient is exactly 0:

$$\bar Z_{n,:} = \frac{g}{N_{\text{valid}}}\big(P_{n,:} - \text{onehot}(t_n)\big)\ \text{if } t_n\neq\text{ignore},\qquad \bar Z_{n,:} = 0\ \text{otherwise}.$$

If every row is ignored, $N_{\text{valid}} = 0$ and the loss is NaN, as in PyTorch. One documented difference: a NaN
logit in an *ignored* row gives gradient 0 in Ferrite but NaN in PyTorch. With nothing ignored, the result is
bit-identical to `cross_entropy`.

## Summary table

| Op | Backward rule | Saved for backward |
|---|---|---|
| add / sub | $\bar a = \sum_{\text{bcast}} G$, $\bar b = \pm\sum_{\text{bcast}} G$ | nothing |
| mul | $\bar a = \sum_{\text{bcast}} G\odot b$, $\bar b = \sum_{\text{bcast}} G\odot a$ | $a, b$ |
| div | $\bar a = \sum_{\text{bcast}} G\oslash b$, $\bar b = -\sum_{\text{bcast}} G\odot(a\oslash b)\oslash b$ | $a, b$ |
| matmul | $\bar A = GB^\top$, $\bar B = A^\top G$ (summed if $B$ shared) | $A, B$ |
| matmul_t | $\bar A = GB$, $\bar B = G^\top A$ | $A, B$ |
| transpose / reshape | inverse permutation / reshape of $G$ | shape info |
| sum / mean | $g\mathbf 1$ / $\frac gn\mathbf 1$ | count |
| softmax | $s\odot(g - g\cdot s)$ | output $s$ |
| gelu | $G\odot\text{gelu}'(x)$ | input $x$ |
| layernorm | $r(g - \bar g - \hat x\,\overline{g\hat x})$; $\bar\gamma = \sum G\hat x$; $\bar\beta=\sum G$ | $\hat x$ (or $\mu$), $r$ |
| embedding | scatter-add rows of $G$ into table | ids |
| cross_entropy | $\frac gN(P - \text{onehot})$ | $P$ or logits + logsumexp |
| causal_attention | composed: §10 | $Q, K, V, P$ |
| rmsnorm | $r(g - \hat x\,\overline{g\hat x})$; $\bar w = \sum G\hat x$ | $x$, $r$ |
| silu | $G\odot\sigma(1 + x(1-\sigma))$ | input $x$ |
| rope | rotate $G$ by $-\theta$ | cos/sin tables |
| repeat_interleave | sum the gradients of the copies | shape info |
| sum_dim / mean_dim | broadcast $G$ (÷ $n$ for mean) back along the dim | shape info |
| max_dim | $G$ to the first maximum only | its index |
| exp / log / sqrt / relu / sigmoid / tanh / neg | $G\odot f'(a)$ (§19) | input $a$ (none for neg) |
| concat | slice $G$ back to each input | shapes |
| index_select / gather | scatter-add $G$ into the selected positions | indices |
| cross_entropy_masked | $\frac{g}{N_\text{valid}}(P - \text{onehot})$ on kept rows, 0 on ignored | $P$, targets |
