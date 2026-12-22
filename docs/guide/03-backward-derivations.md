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

> [code reference: filled in after implementation — where each op's forward and backward live in ferrite-core]

---

## 1. `add` and `mul`, with broadcasting

**Forward.** $a$ has shape `[..., *S]` and $b$ has shape `S` (b broadcast from the trailing
dimensions, e.g. `[B,T,C] + [C]`).

$$\text{add: } y = a + b,\qquad \text{mul: } y = a\odot b.$$

**Backward, same shapes.** $\bar a = G$ and $\bar b = G$ for add. $\bar a = G\odot b$ and $\bar b = G\odot a$ for mul
(the product rule).

**Backward, broadcast.** When $b$ is broadcast, each element $b_c$ is *used* at every position
$(i, t, c)$. By the multivariable chain rule (chapter 2, §3), its gradient is the sum over all those
uses:

$$\bar b_c = \sum_{\text{broadcast dims}} G_{\dots,c} \quad\text{(add)},\qquad
\bar b_c = \sum_{\text{broadcast dims}} (G\odot a)_{\dots,c}\quad\text{(mul)}.$$

$\bar a$ is unchanged: $G$ for add, and $G\odot b$ (with $b$ broadcast) for mul.

**Rule of thumb:** *broadcast in the forward pass ⇔ sum in the backward pass.* This is how the
gradient of a bias is the sum of the upstream gradient over the batch and time dimensions.

**Check.** For `[B,T,C] + [C]` with $G$ all ones, $\bar b_c = B\cdot T$ for every $c$.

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

## 11. Composed tests: `gpt_block` and `gpt_tiny`

No new rules appear here. A GPT block is
$x_1 = x + \text{Attn}(\text{LN}_1(x))$, $x_2 = x_1 + \text{MLP}(\text{LN}_2(x_1))$, built entirely from the ops
above (chapter 4). These two golden cases test the *composition*: that the tape replays in the right
order, that residual branches accumulate gradients (§2 of chapter 2), and that the tied embedding receives
the sum of its input-lookup gradient (§8) and its output-projection gradient (§2). A bug that cancels
out in single-op tests, such as a missing `+=`, shows up here.

> [code reference: filled in after implementation — golden test harness and per-op tolerance table]

## Summary table

| Op | Backward rule | Saved for backward |
|---|---|---|
| add | $\bar a = G$, $\bar b = \sum_{\text{bcast}} G$ | nothing |
| mul | $\bar a = G\odot b$, $\bar b = \sum_{\text{bcast}} G\odot a$ | $a, b$ |
| matmul | $\bar A = GB^\top$, $\bar B = A^\top G$ (summed if $B$ shared) | $A, B$ |
| transpose / reshape | inverse permutation / reshape of $G$ | shape info |
| sum / mean | $g\mathbf 1$ / $\frac gn\mathbf 1$ | count |
| softmax | $s\odot(g - g\cdot s)$ | output $s$ |
| gelu | $G\odot\text{gelu}'(x)$ | input $x$ |
| layernorm | $r(g - \bar g - \hat x\,\overline{g\hat x})$; $\bar\gamma = \sum G\hat x$; $\bar\beta=\sum G$ | $\hat x$ (or $\mu$), $r$ |
| embedding | scatter-add rows of $G$ into table | ids |
| cross_entropy | $\frac gN(P - \text{onehot})$ | $P$ or logits + logsumexp |
| causal_attention | composed: §10 | $Q, K, V, P$ |
