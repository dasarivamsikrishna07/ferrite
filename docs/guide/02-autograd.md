# 02 — Autograd: computing gradients automatically

Training a neural network means repeatedly asking: *if I nudge each of my 124 million parameters
slightly, how does the loss change?* The answer is the **gradient**, $\nabla_\theta L$: one number per
parameter. Writing those derivatives out by hand for a whole model is not practical. **Automatic
differentiation** (autograd) computes them mechanically and exactly, up to floating-point rounding,
by applying the chain rule to the sequence of operations the program actually ran.

This chapter explains the idea. [Chapter 3](03-backward-derivations.md) derives the rule for each
individual operation.

## 1. Three ways to get derivatives

| Method | How | Problem |
|---|---|---|
| Symbolic | Manipulate formulas (as in a computer-algebra system) | Expressions blow up in size; no loops or branches |
| Numerical (finite differences) | $\frac{f(x+h)-f(x-h)}{2h}$ for each input | Needs 2 forward passes *per parameter* (impractical at 124M) and is inexact |
| **Automatic** | Record the elementary operations and apply the chain rule to them | Exact to rounding. Reverse mode costs a small constant times one forward pass |

Ferrite uses automatic differentiation for training, and finite differences only as a *test*
(chapter 6). See the survey by [Baydin et al. (2018)](https://arxiv.org/abs/1502.05767).

## 2. Computational graphs

Any computation can be drawn as a directed acyclic graph (DAG). Nodes are values and edges show which
values were used to compute which. Take

$$L = (a\cdot b + a)^2, \qquad a = 2,\; b = 3.$$

Broken into elementary steps:

```
 a=2 ──┬──────────►(×)── c=6 ──►(+)── d=8 ──►(square)── L=64
       │            ▲             ▲
 b=3 ──┼────────────┘             │
       └──────────────────────────┘   (a is used twice)
```

```mermaid
flowchart LR
  a((a=2)) --> mul["c = a·b = 6"]
  b((b=3)) --> mul
  mul --> add["d = c + a = 8"]
  a --> add
  add --> sq["L = d² = 64"]
```

## 3. The chain rule, locally

Each node only needs to know its **local derivative**: how its output changes with each of its
inputs. The chain rule combines them. If $L$ depends on $u$, and $u$ depends on $x$, then

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial u}\cdot\frac{\partial u}{\partial x}.$$

If $x$ affects $L$ through **several paths**, the contributions **add up** (the multivariable chain rule):

$$\frac{\partial L}{\partial x} = \sum_{\text{paths } u} \frac{\partial L}{\partial u}\cdot\frac{\partial u}{\partial x}.$$

That summation is the most important detail in any autograd engine. It is why gradients are
*accumulated* (`+=`), not assigned (`=`).

## 4. Worked example by hand (reverse mode)

**Forward pass** (compute values and remember them):

| Step | Value |
|---|---|
| $c = a\cdot b$ | $2\cdot 3 = 6$ |
| $d = c + a$ | $6 + 2 = 8$ |
| $L = d^2$ | $64$ |

**Backward pass.** Start from $\frac{\partial L}{\partial L} = 1$ and walk the steps in reverse.
Write $\bar x$ for $\frac{\partial L}{\partial x}$. Every $\bar x$ starts at 0.

| Step (reversed) | Local derivatives | Update |
|---|---|---|
| $L = d^2$ | $\partial L/\partial d = 2d = 16$ | $\bar d \mathrel{+}= 1\cdot 16 = 16$ |
| $d = c + a$ | $\partial d/\partial c = 1$, $\partial d/\partial a = 1$ | $\bar c \mathrel{+}= 16$; $\bar a \mathrel{+}= 16$ → $\bar a = 16$ |
| $c = a\cdot b$ | $\partial c/\partial a = b = 3$, $\partial c/\partial b = a = 2$ | $\bar a \mathrel{+}= 16\cdot 3 = 48$ → $\bar a = 64$; $\bar b \mathrel{+}= 16\cdot 2 = 32$ |

Result: $\bar a = 64$, $\bar b = 32$.

**Check with algebra.** $L = a^2(b+1)^2$, so $\partial L/\partial a = 2a(b+1)^2 = 2\cdot2\cdot16 = 64$ ✔ and
$\partial L/\partial b = 2a^2(b+1) = 2\cdot4\cdot4 = 32$ ✔.

**Check numerically** (what the finite-difference tests do): with $h = 10^{-3}$,
$\frac{L(2.001,3) - L(1.999,3)}{0.002} = \frac{16\cdot(4.004001 - 3.996001)}{0.002} = \frac{16\cdot 0.008}{0.002} = 64$ ✔.

Notice two things:

1. The backward step for `mul` needed the **forward values** $a$ and $b$. An autograd engine must
   *save* whatever each op's backward rule needs. For a transformer these saved activations are most of
   the memory use (chapter 1, §8).
2. $\bar a$ received contributions from two places and they were **summed**. If the engine overwrote
   instead of adding, $\bar a$ would come out as 48 or 16. That is a classic silent bug, and the golden
   tests are designed to catch it (a tied embedding matrix, used twice in GPT-2, exercises exactly
   this path; see chapter 4).

## 5. Reverse mode vs forward mode

Think of the whole network as a function $f: \mathbb{R}^n \to \mathbb{R}^m$ with Jacobian $J$ (an
$m\times n$ matrix of partial derivatives). There are two ways to push the chain rule through it:

- **Forward mode** carries a *tangent* $\dot x$ forward alongside the values and computes a
  Jacobian-vector product $J\dot x$. One pass gives the derivative of **all outputs with respect to one
  input direction**. Getting the full gradient needs $n$ passes.
- **Reverse mode** runs forward once, then carries an *adjoint* $\bar y$ backward and computes a
  vector-Jacobian product $\bar y^\top J$. One backward pass gives the derivative of **one output with
  respect to all inputs**.

Training has $n \approx 1.24\times10^8$ inputs (parameters) and $m = 1$ output (the scalar loss).
Reverse mode gets the whole gradient in **one** backward pass. Forward mode would need 124 million.
The backward pass costs roughly **2×** the forward pass in FLOPs. Each matmul $C = AB$ needs two
matmuls in backward ($\bar A = \bar C B^\top$, $\bar B = A^\top \bar C$). This is where the
"6N FLOPs per token" rule in chapter 5 comes from: 2N forward + 4N backward.

Machine-learning "backpropagation" is reverse-mode autodiff
([Rumelhart, Hinton & Williams, 1986](https://www.nature.com/articles/323533a0)).

## 6. The tape: define-by-run

There are two styles of building the graph:

- **Define-and-run** (static graph; the old TensorFlow 1 style): declare the whole graph first, then
  feed data in.
- **Define-by-run** (dynamic graph; the PyTorch style): ordinary code runs the forward pass, and
  each operation **records itself** on a *tape* as it executes. Loops, `if`s and varying shapes just work.

Ferrite uses **define-by-run**. Conceptually, each tape entry holds:

```
TapeEntry {
    op:        which operation (matmul, softmax, layernorm, ...)
    inputs:    references to the input tensors' nodes
    output:    reference to the output node
    saved:     whatever the backward rule needs (e.g. softmax output, LayerNorm mean & 1/σ)
    backward:  the rule: given grad_out, return grad for each input
}
```

During the forward pass, entries are appended in execution order. During `backward(loss)`:

1. Set the loss's gradient to 1.
2. Visit entries **in reverse order**. For each one, read its output's accumulated gradient, apply the
   backward rule, and **add** the results into its inputs' gradients.
3. Parameters (leaf tensors that require grad) end up holding $\partial L/\partial\theta$.

A common way to build this in Rust is to keep nodes in an arena (a `Vec`) and refer to them by
integer index. **Ferrite does something simpler** ([`ferrite-core/src/tensor.rs`](../../ferrite-core/src/tensor.rs)):
there is no separate tape object, the graph *is* the tensors.

- A `Tensor` is an `Rc` handle to a node with its data, a gradient slot and, if an op produced it,
  an `Op` value (an enum in [`ops.rs`](../../ferrite-core/src/ops.rs)) that holds the input tensors
  and whatever the backward rule saved. A graph cannot contain a cycle, because a node can only point
  at tensors that existed before it, so reference counting frees it correctly.
- An op records its `Op` only when gradients are enabled and at least one input is tracked;
  otherwise the output is a plain leaf. `no_grad(|| …)` switches recording off.
- Each node has a unique id, used to mark nodes visited during the topological sort (§7).
- Leaves keep their gradient after backward; an intermediate's gradient is freed as soon as its op
  has consumed it.
- Dropping the last handle to a very deep graph would recurse once per node and overflow the stack,
  so the drop is written as a loop.

## 7. Topological order

Reverse execution order is valid because the forward order is already a **topological order**:
every value is computed after its inputs. Reversing it guarantees that when a node's backward rule
runs, every node that *consumed* its output has already contributed its gradient. The node's gradient
is therefore complete before it is propagated further.

An engine that builds the graph without a linear tape (for example, nodes pointing to their parents, as
in Karpathy's [micrograd](https://github.com/karpathy/micrograd)) has to recover this order with a
depth-first search from the loss:

```
def topo(node, visited, order):
    if node in visited: return
    visited.add(node)
    for parent in node.inputs:
        topo(parent, visited, order)
    order.append(node)          # appended only after all of its inputs
# backward visits reversed(order)
```

With a tape, the order comes for free. Ferrite has no tape, so `backward()` runs this depth-first
search with an explicit stack instead of recursion (a GPT graph is deep enough to overflow the call
stack; a test builds a 20,000-op chain).

## 8. Two meanings of "gradient accumulation"

1. **Within one backward pass.** A tensor used more than once (the residual stream $x$ is read by
   both the attention branch and the skip connection; the tied embedding matrix is used for input lookup
   and for output logits) gets the **sum** of the gradients from every use. That is §3's rule in action.
2. **Across micro-batches.** A full GPU cannot hold Ember's target batch of ~256k–512k tokens. So the
   engine runs several micro-batches (e.g. 16 × 1024 tokens each), calls backward on each, and lets the
   parameter gradients **keep adding up** before one optimiser step. Scale each micro-batch loss by
   $1/k$ (for $k$ micro-batches) so that the sum equals the gradient of the *mean* loss over the big
   batch. The gradients must then be **zeroed** after each optimiser step. Forgetting to zero is a
   classic bug: the effective learning rate grows every step.

## 9. Practical details an engine needs

- **No-grad mode.** Evaluation and text generation do not need a tape. Recording one wastes memory, so
  the engine needs a way to switch recording off.
- **Leaves vs intermediates.** Only parameters keep their `.grad` after backward. Intermediate gradients
  can be freed as soon as they have been propagated.
- **Freeing the tape.** After backward, saved activations are released. The next forward pass builds a
  new tape.
- **Integer inputs.** Token ids and targets get no gradient. In the golden files these gradients are
  simply absent.
- **Fused ops.** Some pairs of ops have a much simpler or more stable *combined* backward rule than the
  two rules chained together. The key case is softmax followed by cross-entropy (chapter 3, §9). Ferrite
  implements `cross_entropy` as one op with its own backward rule rather than composing it from
  primitives.

- **In-place writes and version counters.** The optimiser and the weight loader write into
  parameters in place (`update_data`). If that happened between a forward pass and its backward, the
  backward rules would read the *new* values and compute wrong gradients without any error. So every
  write bumps the tensor's **version**, each op records the versions of the tensors it saved, and
  `backward` checks them all before running anything. A mismatch is an
  `AutogradError::ModifiedInPlace` from `try_backward()` (and a panic with the same message from
  `backward()`), and no gradient is written.
- **Freezing.** `Tensor::set_requires_grad(false)` on a parameter turns tracking off for every clone
  of its handle: graphs built afterwards have no path to it, so it gets no gradient and its
  weight-gradient matmul is skipped.

## 10. How Ferrite's autograd differs from PyTorch's

| Feature | PyTorch | Ferrite |
|---|---|---|
| Graph style | define-by-run | define-by-run |
| Granularity | hundreds of primitive ops, many fused | a fixed set of a few dozen ops, each with a hand-written backward (listed in [the architecture overview](../architecture/README.md#5-autograd)), including fused ones such as `cross_entropy` and `causal_softmax` |
| Higher-order gradients | yes (gradients of gradients) | no, first order only (all training needs) |
| In-place ops | allowed on tensors, with version counters to detect misuse | no in-place ops in the graph; in-place writes to parameters are checked with version counters |
| Strided views | general | contiguous only; transpose copies |
| Backends | many devices, dispatched per op | CPU only today; a CUDA backend tested against it is planned |

A small op set is a deliberate engineering choice. Every op has a hand-derived backward rule
(chapter 3), and every rule is checked against PyTorch and against finite differences (chapter 6).

## Further reading

- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*: https://arxiv.org/abs/1502.05767
- Karpathy, micrograd (a ~100-line scalar autograd engine): https://github.com/karpathy/micrograd
- PyTorch autograd mechanics: https://pytorch.org/docs/stable/notes/autograd.html
