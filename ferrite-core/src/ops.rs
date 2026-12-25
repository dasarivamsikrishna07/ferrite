//! Differentiable operations: forward kernels plus hand-derived backward passes.
//!
//! Every op follows the same pattern: compute the output eagerly, then `Tensor::from_op` records an
//! [`Op`] holding the inputs and any values the backward pass needs. `Op::backward` receives the
//! gradient of the loss w.r.t. this op's output and accumulates gradients into its inputs.
//! Derivations: docs/guide/03-backward-derivations.md.

use crate::broadcast::{broadcast_shape, reduce_to, zip_broadcast};
use crate::device::Storage;
use crate::kernels::{self, GELU_A, GELU_C, gelu};
use crate::ops_ext::{self, UnaryKind};
use crate::tensor::{Tensor, checked_numel, numel};

pub(crate) enum Op {
    Add {
        a: Tensor,
        b: Tensor,
    },
    Mul {
        a: Tensor,
        b: Tensor,
    },
    Sub {
        a: Tensor,
        b: Tensor,
    },
    Div {
        a: Tensor,
        b: Tensor,
    },
    Scale {
        a: Tensor,
        s: f32,
    },
    MatMul {
        a: Tensor,
        b: Tensor,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        b_batched: bool,
    },
    Permute {
        a: Tensor,
        perm: Vec<usize>,
    },
    Reshape {
        a: Tensor,
    },
    Narrow {
        a: Tensor,
        dim: usize,
        start: usize,
    },
    Sum {
        a: Tensor,
    },
    Mean {
        a: Tensor,
    },
    /// `out` is the softmax output (on the op's device), which the backward reads.
    Softmax {
        a: Tensor,
        out: Storage,
        scale: f32,
    },
    Gelu {
        a: Tensor,
    },
    LayerNorm {
        x: Tensor,
        w: Tensor,
        b: Tensor,
        mean: Storage,
        rstd: Storage,
    },
    RmsNorm {
        x: Tensor,
        w: Tensor,
        rstd: Storage,
    },
    Silu {
        a: Tensor,
    },
    Rope {
        a: Tensor,
        cos: Vec<f32>,
        sin: Vec<f32>,
        t: usize,
    },
    RepeatInterleave {
        a: Tensor,
        dim: usize,
        reps: usize,
    },
    Embedding {
        table: Tensor,
        ids: Vec<usize>,
    },
    CrossEntropy {
        logits: Tensor,
        targets: Vec<usize>,
        probs: Storage,
    },
    /// `probs` holds softmax rows for the counted rows only (ignored rows are all zero);
    /// `n_valid` is the number of targets that are not `ignore_index`.
    CrossEntropyMasked {
        logits: Tensor,
        targets: Vec<usize>,
        ignore_index: usize,
        probs: Storage,
        n_valid: usize,
    },
    /// `a @ bᵀ` with `a` flattened to `[rows, k]` and `b` `[n, k]`.
    MatMulT {
        a: Tensor,
        b: Tensor,
        rows: usize,
        k: usize,
        n: usize,
    },
    SumDim {
        a: Tensor,
        dim: usize,
    },
    MeanDim {
        a: Tensor,
        dim: usize,
    },
    /// `idx[o·inner + i]` is the position along `dim` of the maximum that output element came from.
    MaxDim {
        a: Tensor,
        dim: usize,
        idx: Vec<usize>,
    },
    Unary {
        a: Tensor,
        kind: UnaryKind,
    },
    Concat {
        parts: Vec<Tensor>,
        dim: usize,
    },
    IndexSelect {
        a: Tensor,
        dim: usize,
        index: Vec<usize>,
    },
    Gather {
        a: Tensor,
        dim: usize,
        index: Vec<usize>,
        index_shape: Vec<usize>,
    },
    /// `Tensor::to`: a copy to another device; the gradient is copied back to `a`'s device.
    #[cfg(feature = "cuda")]
    ToDevice {
        a: Tensor,
    },
}

impl Op {
    /// The user-facing name of the op, for error messages.
    pub(crate) fn name(&self) -> &'static str {
        use Op::*;
        match self {
            Add { .. } => "add",
            Mul { .. } => "mul",
            Scale { .. } => "scale",
            MatMul { .. } => "matmul",
            Permute { .. } => "permute",
            Reshape { .. } => "reshape",
            Narrow { .. } => "narrow",
            Sum { .. } => "sum",
            Mean { .. } => "mean",
            Softmax { .. } => "softmax",
            Gelu { .. } => "gelu",
            LayerNorm { .. } => "layernorm",
            RmsNorm { .. } => "rmsnorm",
            Silu { .. } => "silu",
            Rope { .. } => "rope",
            RepeatInterleave { .. } => "repeat_interleave",
            Embedding { .. } => "embedding",
            CrossEntropy { .. } => "cross_entropy",
            CrossEntropyMasked { .. } => "cross_entropy_masked",
            Sub { .. } => "sub",
            Div { .. } => "div",
            MatMulT { .. } => "matmul_t",
            SumDim { .. } => "sum_dim",
            MeanDim { .. } => "mean_dim",
            MaxDim { .. } => "max_dim",
            Unary { kind, .. } => kind.name(),
            Concat { .. } => "concat",
            IndexSelect { .. } => "index_select",
            Gather { .. } => "gather",
            #[cfg(feature = "cuda")]
            ToDevice { .. } => "to",
        }
    }

    /// The inputs whose *values* this op's backward reads, with their argument index. Their
    /// versions are recorded when the op runs and checked before backward (in-place safety).
    /// Inputs whose values backward never reads (add, the layout ops, embedding's table, ...) are
    /// not listed, so updating them in place between forward and backward is harmless and allowed.
    /// Softmax and cross-entropy keep their own copy of what they need.
    pub(crate) fn saved(&self) -> Vec<(usize, &Tensor)> {
        use Op::*;
        match self {
            // d(a*b)/da needs b, d(a*b)/db needs a; same for matmul and a @ bᵀ
            Mul { a, b } | MatMul { a, b, .. } | MatMulT { a, b, .. } => {
                let mut v = Vec::with_capacity(2);
                if b.is_tracked() {
                    v.push((0, a));
                }
                if a.is_tracked() {
                    v.push((1, b));
                }
                v
            }
            // d(a/b)/da = 1/b needs b; d(a/b)/db = -a/b² needs both
            Div { a, b } => {
                if b.is_tracked() {
                    vec![(0, a), (1, b)]
                } else {
                    vec![(1, b)]
                }
            }
            Gelu { a } | Silu { a } => vec![(0, a)],
            // exp, log, relu, sigmoid, tanh, sqrt recompute from (or test) their input; neg does not
            Unary { a, kind } if kind.reads_input() => vec![(0, a)],
            LayerNorm { x, w, .. } | RmsNorm { x, w, .. } => vec![(0, x), (1, w)],
            _ => Vec::new(),
        }
    }

    pub(crate) fn inputs(&self) -> Vec<&Tensor> {
        use Op::*;
        match self {
            Add { a, b }
            | Mul { a, b }
            | Sub { a, b }
            | Div { a, b }
            | MatMul { a, b, .. }
            | MatMulT { a, b, .. } => vec![a, b],
            Scale { a, .. }
            | Permute { a, .. }
            | Reshape { a }
            | Narrow { a, .. }
            | Sum { a }
            | Mean { a }
            | Softmax { a, .. }
            | Gelu { a }
            | Silu { a }
            | Rope { a, .. }
            | RepeatInterleave { a, .. }
            | SumDim { a, .. }
            | MeanDim { a, .. }
            | MaxDim { a, .. }
            | Unary { a, .. }
            | IndexSelect { a, .. }
            | Gather { a, .. } => vec![a],
            #[cfg(feature = "cuda")]
            ToDevice { a } => vec![a],
            LayerNorm { x, w, b, .. } => vec![x, w, b],
            RmsNorm { x, w, .. } => vec![x, w],
            Embedding { table, .. } => vec![table],
            CrossEntropy { logits, .. } | CrossEntropyMasked { logits, .. } => vec![logits],
            Concat { parts, .. } => parts.iter().collect(),
        }
    }

    /// The input handles, by value (for the iterative drop of a graph, see `tensor.rs`).
    pub(crate) fn into_inputs(self) -> Vec<Tensor> {
        use Op::*;
        match self {
            Add { a, b }
            | Mul { a, b }
            | Sub { a, b }
            | Div { a, b }
            | MatMul { a, b, .. }
            | MatMulT { a, b, .. } => vec![a, b],
            Scale { a, .. }
            | Permute { a, .. }
            | Reshape { a }
            | Narrow { a, .. }
            | Sum { a }
            | Mean { a }
            | Softmax { a, .. }
            | Gelu { a }
            | Silu { a }
            | Rope { a, .. }
            | RepeatInterleave { a, .. }
            | SumDim { a, .. }
            | MeanDim { a, .. }
            | MaxDim { a, .. }
            | Unary { a, .. }
            | IndexSelect { a, .. }
            | Gather { a, .. } => vec![a],
            #[cfg(feature = "cuda")]
            ToDevice { a } => vec![a],
            LayerNorm { x, w, b, .. } => vec![x, w, b],
            RmsNorm { x, w, .. } => vec![x, w],
            Embedding { table, .. } => vec![table],
            CrossEntropy { logits, .. } | CrossEntropyMasked { logits, .. } => vec![logits],
            Concat { parts, .. } => parts,
        }
    }

    /// `out` is this op's output node, `g` the gradient of the loss w.r.t. it, on `out`'s
    /// device. Runs the backward on that device.
    pub(crate) fn backward(&self, out: &Tensor, g: &Storage) {
        #[cfg(feature = "cuda")]
        if let Op::ToDevice { a } = self {
            crate::cuda::grad_to_device(a, g);
            return;
        }
        match g {
            Storage::Cpu(g) => self.backward_cpu(out, g),
            #[cfg(feature = "cuda")]
            Storage::Cuda(g) => crate::cuda::backward::run(self, out, g),
        }
    }

    /// The CPU backward: every operand and saved value is on the CPU.
    fn backward_cpu(&self, out: &Tensor, g: &[f32]) {
        match self {
            // Broadcast operands get the output gradient summed over the dims they were broadcast
            // along. On the shapes the old suffix rule allowed ([B,T,C] + [C]) every path below runs
            // the same arithmetic as before general broadcasting, so gradients are bit-identical.
            Op::Add { a, b } => {
                accumulate_reduced(a, g, out.shape());
                accumulate_reduced(b, g, out.shape());
            }
            Op::Sub { a, b } => {
                accumulate_reduced(a, g, out.shape());
                if b.is_tracked() {
                    let neg: Vec<f32> = g.iter().map(|x| -x).collect();
                    accumulate_reduced_owned(b, neg, out.shape());
                }
            }
            Op::Mul { a, b } => {
                let so = out.shape();
                if a.is_tracked() {
                    let ga = zip_broadcast(g, so, &b.data(), b.shape(), so, |gv, bv| gv * bv);
                    accumulate_reduced_owned(a, ga, so);
                }
                if b.is_tracked() {
                    let gb = zip_broadcast(g, so, &a.data(), a.shape(), so, |gv, av| gv * av);
                    accumulate_reduced_owned(b, gb, so);
                }
            }
            Op::Div { a, b } => {
                // d(a/b)/da = 1/b;  d(a/b)/db = −a/b², computed as −g·((a/b)/b) like PyTorch
                let so = out.shape();
                if a.is_tracked() {
                    let ga = zip_broadcast(g, so, &b.data(), b.shape(), so, |gv, bv| gv / bv);
                    accumulate_reduced_owned(a, ga, so);
                }
                if b.is_tracked() {
                    let q =
                        zip_broadcast(&a.data(), a.shape(), &b.data(), b.shape(), so, |x, y| {
                            x / y / y
                        });
                    let gb: Vec<f32> = g.iter().zip(&q).map(|(gv, qv)| -gv * qv).collect();
                    accumulate_reduced_owned(b, gb, so);
                }
            }
            Op::MatMulT { a, b, rows, k, n } => {
                // out = a @ bᵀ:  da = g @ b  (b is [n, k], so a plain matmul);  db = gᵀ @ a
                if a.is_tracked() {
                    a.accumulate_grad_owned(kernels::matmul(g, &b.data(), 1, *rows, *n, *k, false));
                }
                if b.is_tracked() {
                    b.accumulate_grad_owned(kernels::matmul_bt_grad_w(&a.data(), g, *rows, *k, *n));
                }
            }
            Op::SumDim { a, dim } => ops_ext::sum_dim_backward(a, *dim, g, false),
            Op::MeanDim { a, dim } => ops_ext::sum_dim_backward(a, *dim, g, true),
            Op::MaxDim { a, dim, idx } => ops_ext::max_dim_backward(a, *dim, idx, g),
            Op::Unary { a, kind } => ops_ext::unary_backward(a, *kind, g),
            Op::Concat { parts, dim } => ops_ext::concat_backward(parts, *dim, g),
            Op::IndexSelect { a, dim, index } => {
                ops_ext::index_select_backward(a, *dim, index, g);
            }
            Op::Gather {
                a,
                dim,
                index,
                index_shape,
            } => ops_ext::gather_backward(a, *dim, index, index_shape, g),
            Op::Scale { a, s } => {
                if a.is_tracked() {
                    a.accumulate_grad(&g.iter().map(|x| x * s).collect::<Vec<_>>());
                }
            }
            Op::MatMul {
                a,
                b,
                batch,
                m,
                k,
                n,
                b_batched,
            } => {
                if a.is_tracked() {
                    a.accumulate_grad(&kernels::matmul_grad_a(
                        g,
                        &b.data(),
                        *batch,
                        *m,
                        *k,
                        *n,
                        *b_batched,
                    ));
                }
                if b.is_tracked() {
                    b.accumulate_grad(&kernels::matmul_grad_w(
                        &a.data(),
                        g,
                        *batch,
                        *m,
                        *k,
                        *n,
                        *b_batched,
                    ));
                }
            }
            Op::Permute { a, perm } => {
                if a.is_tracked() {
                    // gradient flows back through the inverse permutation
                    a.accumulate_grad(&kernels::permute(g, out.shape(), &kernels::invert(perm)));
                }
            }
            Op::Reshape { a } => {
                if a.is_tracked() {
                    a.accumulate_grad(g);
                }
            }
            Op::Narrow { a, dim, start } => {
                if a.is_tracked() {
                    let mut ga = vec![0.0f32; a.numel()];
                    let (outer, src_len, inner) = narrow_dims(a.shape(), *dim);
                    let len = out.shape()[*dim];
                    for o in 0..outer {
                        let dst = (o * src_len + start) * inner;
                        let srcb = o * len * inner;
                        ga[dst..dst + len * inner].copy_from_slice(&g[srcb..srcb + len * inner]);
                    }
                    a.accumulate_grad(&ga);
                }
            }
            Op::Sum { a } => {
                if a.is_tracked() {
                    a.accumulate_grad(&vec![g[0]; a.numel()]);
                }
            }
            Op::Mean { a } => {
                if a.is_tracked() {
                    a.accumulate_grad(&vec![g[0] / a.numel() as f32; a.numel()]);
                }
            }
            Op::Softmax { a, out: s, scale } => {
                if a.is_tracked() {
                    let s = s.host();
                    // dx = scale · s ⊙ (g − Σ_j g_j s_j), row by row
                    let c = last_dim(a.shape());
                    let mut ga = vec![0.0f32; g.len()];
                    // c == 0: an empty tensor, so the gradient is empty too (chunks(0) would panic)
                    for ((gr, sr), dr) in g
                        .chunks(c.max(1))
                        .zip(s.chunks(c.max(1)))
                        .zip(ga.chunks_mut(c.max(1)))
                    {
                        let dot: f32 = gr.iter().zip(sr).map(|(x, y)| x * y).sum();
                        for ((d, gv), sv) in dr.iter_mut().zip(gr).zip(sr) {
                            *d = scale * sv * (gv - dot);
                        }
                    }
                    a.accumulate_grad(&ga);
                }
            }
            Op::Gelu { a } => {
                if a.is_tracked() {
                    let x = a.data();
                    let ga: Vec<f32> = x.iter().zip(g).map(|(&x, &gv)| gv * gelu_grad(x)).collect();
                    a.accumulate_grad(&ga);
                }
            }
            Op::LayerNorm {
                x,
                w,
                b,
                mean,
                rstd,
            } => layernorm_backward(x, w, b, mean.host(), rstd.host(), g),
            Op::RmsNorm { x, w, rstd } => rmsnorm_backward(x, w, rstd.host(), g),
            Op::Silu { a } => {
                if a.is_tracked() {
                    let x = a.data();
                    let ga: Vec<f32> = x.iter().zip(g).map(|(&x, &gv)| gv * silu_grad(x)).collect();
                    a.accumulate_grad(&ga);
                }
            }
            Op::Rope { a, cos, sin, t } => {
                if a.is_tracked() {
                    // y = R(θ)·x for every (x[i], x[i + D/2]) pair, so dx = R(θ)ᵀ·dy = R(−θ)·dy:
                    // the gradient is rotated back by the same angle
                    let d = last_dim(a.shape());
                    let half = d / 2;
                    let mut ga = g.to_vec();
                    kernels::for_rows(&mut ga, d, |r, row| {
                        let p = r % t;
                        let (c, s) = (
                            &cos[p * half..(p + 1) * half],
                            &sin[p * half..(p + 1) * half],
                        );
                        kernels::rope_rotate(row, c, s, true);
                    });
                    a.accumulate_grad(&ga);
                }
            }
            Op::RepeatInterleave { a, dim, reps } => {
                if a.is_tracked() {
                    // each input slice was copied to `reps` output slices: sum their gradients
                    let (outer, n, inner) = narrow_dims(a.shape(), *dim);
                    let mut ga = vec![0.0f32; a.numel()];
                    for o in 0..outer {
                        for j in 0..n * reps {
                            let src = (o * n * reps + j) * inner;
                            let dst = (o * n + j / reps) * inner;
                            for (d, gv) in ga[dst..dst + inner].iter_mut().zip(&g[src..src + inner])
                            {
                                *d += gv;
                            }
                        }
                    }
                    a.accumulate_grad(&ga);
                }
            }
            Op::Embedding { table, ids } => {
                if table.is_tracked() {
                    // scatter-add straight into the table's gradient: a token that appears twice
                    // gets both rows. No dense [V, C] temporary (see `accumulate_grad_rows`).
                    table.accumulate_grad_rows(ids, g, table.shape()[1]);
                }
            }
            Op::CrossEntropy {
                logits,
                targets,
                probs,
            } => {
                if logits.is_tracked() {
                    // d(mean NLL)/dlogits = (softmax − onehot(target)) / N
                    let v = logits.shape()[1];
                    let nrows = targets.len() as f32;
                    let mut gl = probs.host().to_vec();
                    for (r, &t) in targets.iter().enumerate() {
                        gl[r * v + t] -= 1.0;
                    }
                    let s = g[0] / nrows;
                    gl.iter_mut().for_each(|x| *x *= s);
                    logits.accumulate_grad(&gl);
                }
            }
            Op::CrossEntropyMasked {
                logits,
                targets,
                ignore_index,
                probs,
                n_valid,
            } => {
                if logits.is_tracked() {
                    // counted rows: (softmax − onehot(target)) / n_valid, the same arithmetic (and
                    // so the same bits) as `CrossEntropy`; ignored rows: exactly 0. When every row
                    // is ignored, n_valid = 0 and no row is scaled, so the gradient is all zeros
                    // (as in PyTorch) instead of 0 · inf = NaN.
                    let v = logits.shape()[1];
                    let s = g[0] / *n_valid as f32;
                    let mut gl = probs.host().to_vec();
                    for (r, &t) in targets.iter().enumerate() {
                        if t == *ignore_index {
                            continue;
                        }
                        let row = &mut gl[r * v..(r + 1) * v];
                        row[t] -= 1.0;
                        row.iter_mut().for_each(|x| *x *= s);
                    }
                    logits.accumulate_grad(&gl);
                }
            }
            #[cfg(feature = "cuda")]
            Op::ToDevice { a } => crate::cuda::grad_to_device(a, &Storage::Cpu(g.to_vec())),
        }
    }
}

/// The size of the last dimension (1 for a 0-d tensor, whose single element is its own row).
fn last_dim(shape: &[usize]) -> usize {
    shape.last().copied().unwrap_or(1)
}

/// Give every tracked tensor in `ts` its (empty) gradient: the backward of an op over a zero-size
/// dimension, where every input is empty.
fn accumulate_empty(ts: &[&Tensor]) {
    for t in ts {
        if t.is_tracked() {
            t.accumulate_grad(&vec![0.0; t.numel()]);
        }
    }
}

/// Accumulate the output gradient `g` (shape `out_shape`) into broadcast operand `t`, summed down
/// to `t`'s shape. An operand with the output's shape takes `g` as is.
fn accumulate_reduced(t: &Tensor, g: &[f32], out_shape: &[usize]) {
    if !t.is_tracked() {
        return;
    }
    if t.shape() == out_shape {
        t.accumulate_grad(g);
    } else {
        t.accumulate_grad_owned(reduce_to(g, out_shape, t.shape()));
    }
}

/// [`accumulate_reduced`] for a gradient the caller owns (no copy when no reduction is needed).
fn accumulate_reduced_owned(t: &Tensor, g: Vec<f32>, out_shape: &[usize]) {
    if t.shape() == out_shape {
        t.accumulate_grad_owned(g);
    } else {
        t.accumulate_grad_owned(reduce_to(&g, out_shape, t.shape()));
    }
}

/// The broadcast output shape of `a` and `b` for the elementwise op `name`.
///
/// # Panics
/// If the shapes are not broadcastable, or the output's element count overflows `usize`.
fn broadcast_for(a: &Tensor, b: &Tensor, name: &str) -> Vec<usize> {
    let (sa, sb) = (a.shape(), b.shape());
    let shape = broadcast_shape(sa, sb).unwrap_or_else(|| {
        panic!(
            "{name}: shapes {sa:?} and {sb:?} cannot be broadcast together (aligned from the \
             last dim, each pair of sizes must be equal or contain a 1)"
        )
    });
    if let Err(e) = checked_numel(&shape) {
        panic!("{name}: {e}");
    }
    shape
}

fn narrow_dims(shape: &[usize], dim: usize) -> (usize, usize, usize) {
    let outer: usize = shape[..dim].iter().product();
    let inner: usize = shape[dim + 1..].iter().product();
    (outer, shape[dim], inner)
}

fn gelu_grad(x: f32) -> f32 {
    let u = GELU_C * (x + GELU_A * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
}

/// d/dx of x·σ(x) = σ(x)·(1 + x·(1 − σ(x))).
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn rmsnorm_backward(x: &Tensor, w: &Tensor, rstd: &[f32], g: &[f32]) {
    let c = w.numel();
    if c == 0 {
        // normalising over an empty last dim: every gradient is empty
        accumulate_empty(&[x, w]);
        return;
    }
    let xd = x.data();
    let wd = w.data();
    let mut gx = vec![0.0f32; xd.len()];
    let mut gw = vec![0.0f32; c];
    for (r, ((xr, gr), gxr)) in xd
        .chunks(c)
        .zip(g.chunks(c))
        .zip(gx.chunks_mut(c))
        .enumerate()
    {
        let rs = rstd[r];
        // y = xhat ⊙ w, xhat = x · rstd.  dxhat = g ⊙ w;  dx = rstd · (dxhat − xhat · mean(dxhat ⊙ xhat))
        // (LayerNorm's formula without the mean(dxhat) term, because no mean was subtracted)
        let mut m = 0.0f32;
        for j in 0..c {
            let xhat = xr[j] * rs;
            m += gr[j] * wd[j] * xhat;
            gw[j] += gr[j] * xhat;
        }
        m /= c as f32;
        for j in 0..c {
            gxr[j] = rs * (gr[j] * wd[j] - xr[j] * rs * m);
        }
    }
    drop((xd, wd));
    if x.is_tracked() {
        x.accumulate_grad(&gx);
    }
    if w.is_tracked() {
        w.accumulate_grad(&gw);
    }
}

fn layernorm_backward(x: &Tensor, w: &Tensor, b: &Tensor, mean: &[f32], rstd: &[f32], g: &[f32]) {
    let c = w.numel();
    if c == 0 {
        accumulate_empty(&[x, w, b]);
        return;
    }
    let xd = x.data();
    let wd = w.data();
    let mut gx = vec![0.0f32; xd.len()];
    let mut gw = vec![0.0f32; c];
    let mut gb = vec![0.0f32; c];
    for (r, ((xr, gr), gxr)) in xd
        .chunks(c)
        .zip(g.chunks(c))
        .zip(gx.chunks_mut(c))
        .enumerate()
    {
        let (mu, rs) = (mean[r], rstd[r]);
        // dxhat = g ⊙ w ;  dx = rstd · (dxhat − mean(dxhat) − xhat · mean(dxhat ⊙ xhat))
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        for j in 0..c {
            let xhat = (xr[j] - mu) * rs;
            let dxhat = gr[j] * wd[j];
            m1 += dxhat;
            m2 += dxhat * xhat;
            gw[j] += gr[j] * xhat;
            gb[j] += gr[j];
        }
        m1 /= c as f32;
        m2 /= c as f32;
        for j in 0..c {
            let xhat = (xr[j] - mu) * rs;
            gxr[j] = rs * (gr[j] * wd[j] - m1 - xhat * m2);
        }
    }
    drop((xd, wd));
    if x.is_tracked() {
        x.accumulate_grad(&gx);
    }
    if w.is_tracked() {
        w.accumulate_grad(&gw);
    }
    if b.is_tracked() {
        b.accumulate_grad(&gb);
    }
}

// ---- public op API ------------------------------------------------------------------------------
impl Tensor {
    /// `self + other` with NumPy / PyTorch broadcasting: the shapes are aligned at the last dim
    /// and every pair of sizes must be equal or contain a 1, e.g. `[B,T,C] + [C]`, `[N,1] + [1,C]`,
    /// `[C] + [B,T,C]`. The output has the broadcast shape; each operand's gradient is the output
    /// gradient summed over the dims it was broadcast along. NaN and infinities propagate as in
    /// IEEE arithmetic (and PyTorch).
    ///
    /// For the shapes earlier versions accepted (`other`'s shape equal to trailing dims of
    /// `self`'s) the result and gradients are bit-identical to those versions.
    ///
    /// # Panics
    /// If the shapes cannot be broadcast together, or the output size overflows `usize`.
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, "add", |x, y| x + y, |a, b| Op::Add { a, b })
    }

    /// `self − other`, broadcasting as in [`Tensor::add`].
    ///
    /// # Panics
    /// As [`Tensor::add`].
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, "sub", |x, y| x - y, |a, b| Op::Sub { a, b })
    }

    /// Elementwise product, broadcasting as in [`Tensor::add`]. Backward reads both operands, so
    /// their versions are recorded (in-place updates before backward are an error).
    ///
    /// # Panics
    /// As [`Tensor::add`].
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, "mul", |x, y| x * y, |a, b| Op::Mul { a, b })
    }

    /// Elementwise `self / other`, broadcasting as in [`Tensor::add`]. Division by zero gives
    /// ±inf or NaN as in IEEE arithmetic (and PyTorch), in the value and in the gradients
    /// `d/da = 1/b`, `d/db = −(a/b)/b`. Backward reads both operands (versions recorded).
    ///
    /// # Panics
    /// As [`Tensor::add`].
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary(other, "div", |x, y| x / y, |a, b| Op::Div { a, b })
    }

    fn binary(
        &self,
        other: &Tensor,
        name: &str,
        f: impl Fn(f32, f32) -> f32,
        op: impl FnOnce(Tensor, Tensor) -> Op,
    ) -> Tensor {
        let shape = broadcast_for(self, other, name);
        #[cfg(feature = "cuda")]
        if let Some(out) = crate::cuda::ops::binary(self, other, name, &shape) {
            return Tensor::from_op_storage(out, shape, op(self.clone(), other.clone()));
        }
        let out = zip_broadcast(
            &self.data(),
            self.shape(),
            &other.data(),
            other.shape(),
            &shape,
            f,
        );
        Tensor::from_op(out, shape, op(self.clone(), other.clone()))
    }

    pub fn scale(&self, s: f32) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::scale(self, s) {
            return t;
        }
        let out: Vec<f32> = self.data().iter().map(|x| x * s).collect();
        Tensor::from_op(out, self.shape().to_vec(), Op::Scale { a: self.clone(), s })
    }

    /// Batched matmul. `self` is [..., M, K]; `other` is [K, N] (shared, like a weight) or
    /// [..., K, N] with the same leading dims.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (sa, sb) = (self.shape(), other.shape());
        assert!(
            sa.len() >= 2 && sb.len() >= 2,
            "matmul needs ≥2-D operands, got {sa:?} @ {sb:?}"
        );
        let (m, k) = (sa[sa.len() - 2], sa[sa.len() - 1]);
        let (k2, n) = (sb[sb.len() - 2], sb[sb.len() - 1]);
        assert_eq!(k, k2, "matmul inner dims differ: {sa:?} @ {sb:?}");
        let lead = &sa[..sa.len() - 2];
        let b_batched = sb.len() > 2;
        if b_batched {
            assert_eq!(
                &sb[..sb.len() - 2],
                lead,
                "matmul batch dims differ: {sa:?} @ {sb:?}"
            );
        }
        let batch: usize = lead.iter().product();
        let mut shape = lead.to_vec();
        shape.extend([m, n]);
        // validate the output size before the kernel allocates it (an overflowing size would
        // otherwise wrap in release builds); zero-size dims are fine and give an empty or zero result
        if let Err(e) = checked_numel(&shape) {
            panic!("matmul {sa:?} @ {sb:?}: {e}");
        }
        #[cfg(feature = "cuda")]
        if let Some(t) =
            crate::cuda::ops::matmul(self, other, batch, m, k, n, b_batched, shape.clone())
        {
            return t;
        }
        let out = kernels::matmul(&self.data(), &other.data(), batch, m, k, n, b_batched);
        Tensor::from_op(
            out,
            shape,
            Op::MatMul {
                a: self.clone(),
                b: other.clone(),
                batch,
                m,
                k,
                n,
                b_batched,
            },
        )
    }

    /// `self @ otherᵀ` for `self` `[..., M, K]` and `other` `[N, K]`, giving `[..., M, N]`, without
    /// building the transposed copy of `other`. This is the tied LM head `x @ wteᵀ`: the result
    /// and both gradients are bit-identical to `self.matmul(&other.transpose(0, 1))`, but neither
    /// the forward nor the backward allocates a `[K, N]` or `[N, K]` temporary (for GPT-2's head,
    /// two 154 MB copies per step). Backward reads both operands (versions recorded).
    ///
    /// # Panics
    /// If `self` is not at least 1-D, `other` is not 2-D, the inner dims differ, or the output
    /// size overflows `usize`.
    pub fn matmul_t(&self, other: &Tensor) -> Tensor {
        let (sa, sb) = (self.shape(), other.shape());
        assert!(
            !sa.is_empty() && sb.len() == 2,
            "matmul_t needs [..., M, K] @ [N, K]ᵀ, got {sa:?} @ {sb:?}ᵀ"
        );
        let k = sa[sa.len() - 1];
        let n = sb[0];
        assert_eq!(k, sb[1], "matmul_t inner dims differ: {sa:?} @ {sb:?}ᵀ");
        let mut shape = sa[..sa.len() - 1].to_vec();
        shape.push(n);
        if let Err(e) = checked_numel(&shape) {
            panic!("matmul_t {sa:?} @ {sb:?}ᵀ: {e}");
        }
        let rows: usize = sa[..sa.len() - 1].iter().product();
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::matmul_t(self, other, rows, k, n, shape.clone()) {
            return t;
        }
        let out = kernels::matmul_bt(&self.data(), &other.data(), rows, k, n);
        Tensor::from_op(
            out,
            shape,
            Op::MatMulT {
                a: self.clone(),
                b: other.clone(),
                rows,
                k,
                n,
            },
        )
    }

    /// Reorder dimensions (copies). `perm[i]` is the input dim that becomes output dim `i`.
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        assert_eq!(
            perm.len(),
            self.ndim(),
            "permute: {perm:?} for shape {:?}",
            self.shape()
        );
        let mut seen = vec![false; perm.len()];
        for &p in perm {
            assert!(
                p < perm.len() && !seen[p],
                "permute: {perm:?} is not a permutation"
            );
            seen[p] = true;
        }
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::permute(self, perm) {
            return t;
        }
        let out = kernels::permute(&self.data(), self.shape(), perm);
        let shape = perm.iter().map(|&p| self.shape()[p]).collect();
        Tensor::from_op(
            out,
            shape,
            Op::Permute {
                a: self.clone(),
                perm: perm.to_vec(),
            },
        )
    }

    /// Swap two dimensions (a copy, like every layout change here).
    pub fn transpose(&self, d0: usize, d1: usize) -> Tensor {
        let mut perm: Vec<usize> = (0..self.ndim()).collect();
        perm.swap(d0, d1);
        self.permute(&perm)
    }

    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            numel(shape),
            self.numel(),
            "reshape {:?} -> {shape:?}",
            self.shape()
        );
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::reshape(self, shape) {
            return t;
        }
        Tensor::from_op(
            self.to_vec(),
            shape.to_vec(),
            Op::Reshape { a: self.clone() },
        )
    }

    /// `len` entries of dimension `dim` starting at `start` (copies).
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Tensor {
        assert!(
            dim < self.ndim() && start + len <= self.shape()[dim],
            "narrow out of range"
        );
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::narrow(self, dim, start, len) {
            return t;
        }
        let (outer, src_len, inner) = narrow_dims(self.shape(), dim);
        let d = self.data();
        let mut out = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            let s = (o * src_len + start) * inner;
            out.extend_from_slice(&d[s..s + len * inner]);
        }
        drop(d);
        let mut shape = self.shape().to_vec();
        shape[dim] = len;
        Tensor::from_op(
            out,
            shape,
            Op::Narrow {
                a: self.clone(),
                dim,
                start,
            },
        )
    }

    /// Sum of all elements, accumulated in f64. The sum of an empty tensor is 0.
    pub fn sum(&self) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::sum(self, false) {
            return t;
        }
        let s: f64 = self.data().iter().map(|&x| x as f64).sum();
        Tensor::from_op(vec![s as f32], vec![1], Op::Sum { a: self.clone() })
    }

    /// Mean of all elements. The mean of an empty tensor is NaN (0/0), as in PyTorch; its
    /// gradient is empty.
    pub fn mean(&self) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::sum(self, true) {
            return t;
        }
        let s: f64 = self.data().iter().map(|&x| x as f64).sum();
        Tensor::from_op(
            vec![(s / self.numel() as f64) as f32],
            vec![1],
            Op::Mean { a: self.clone() },
        )
    }

    /// Softmax over the last dimension (max-subtracted, so large logits don't overflow).
    /// A zero-size tensor gives a zero-size result; a 0-d tensor is one row of one element (1.0).
    pub fn softmax(&self) -> Tensor {
        self.softmax_impl(1.0, false)
    }

    /// softmax(scale · x) over the last dim with position j > i masked out, for x shaped
    /// [..., T, T]: the causal attention pattern. Fused so masked entries are exactly 0 and no
    /// -inf ever enters the arithmetic.
    pub fn causal_softmax(&self, scale: f32) -> Tensor {
        let s = self.shape();
        assert!(
            s.len() >= 2 && s[s.len() - 1] == s[s.len() - 2],
            "causal_softmax needs [..., T, T]"
        );
        self.softmax_impl(scale, true)
    }

    fn softmax_impl(&self, scale: f32, causal: bool) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::softmax(self, scale, causal) {
            return t;
        }
        let c = last_dim(self.shape());
        let t = if causal {
            self.shape()[self.ndim() - 2]
        } else {
            0
        };
        let mut out = self.to_vec();
        kernels::for_rows(&mut out, c, |r, row| {
            let valid = if causal { r % t + 1 } else { c };
            kernels::softmax_scaled(&mut row[..valid], scale);
            row[valid..].iter_mut().for_each(|x| *x = 0.0);
        });
        let saved = Storage::Cpu(out.clone());
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::Softmax {
                a: self.clone(),
                out: saved,
                scale,
            },
        )
    }

    /// GELU, tanh approximation (the one GPT-2 uses).
    pub fn gelu(&self) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::gelu(self) {
            return t;
        }
        let out = kernels::map(&self.data(), gelu);
        Tensor::from_op(out, self.shape().to_vec(), Op::Gelu { a: self.clone() })
    }

    /// LayerNorm over the last dim: (x − mean) / sqrt(var + eps) · w + b, biased variance.
    ///
    /// A last dim of size 0 gives an empty output and empty gradients (PyTorch's
    /// `F.layer_norm(x, (0,))` does the same); zero rows give an empty output.
    ///
    /// # Panics
    /// If `self` is 0-d, or `w`/`b` are not shaped `[C]` for the last dim C of `self`.
    pub fn layernorm(&self, w: &Tensor, b: &Tensor, eps: f32) -> Tensor {
        assert!(self.ndim() >= 1, "layernorm needs at least one dimension");
        let c = last_dim(self.shape());
        assert_eq!(w.shape(), [c], "layernorm weight must be [{c}]");
        assert_eq!(b.shape(), [c], "layernorm bias must be [{c}]");
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::layernorm(self, w, b, eps) {
            return t;
        }
        let x = self.data();
        let (wd, bd) = (w.data(), b.data());
        let rows = x.len().checked_div(c).unwrap_or(0); // C = 0: no rows to normalise
        let mut out = vec![0.0f32; x.len()];
        // per-row statistics first (cheap), then the normalised rows in parallel
        let stats = kernels::layernorm_rows(&x, &wd, &bd, eps, &mut out);
        let (mean, rstd): (Vec<f32>, Vec<f32>) = stats.into_iter().unzip();
        debug_assert_eq!(mean.len(), rows);
        drop((x, wd, bd));
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::LayerNorm {
                x: self.clone(),
                w: w.clone(),
                b: b.clone(),
                mean: Storage::Cpu(mean),
                rstd: Storage::Cpu(rstd),
            },
        )
    }

    /// RMSNorm over the last dim: x / sqrt(mean(x²) + eps) · w. No mean subtraction and no bias
    /// (Zhang & Sennrich, 2019; the norm Llama uses).
    ///
    /// Zero-size inputs behave as in [`Tensor::layernorm`].
    pub fn rmsnorm(&self, w: &Tensor, eps: f32) -> Tensor {
        assert!(self.ndim() >= 1, "rmsnorm needs at least one dimension");
        let c = last_dim(self.shape());
        assert_eq!(w.shape(), [c], "rmsnorm weight must be [{c}]");
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::rmsnorm(self, w, eps) {
            return t;
        }
        let x = self.data();
        let wd = w.data();
        let mut out = vec![0.0f32; x.len()];
        let rstd = kernels::rmsnorm_rows(&x, &wd, eps, &mut out);
        drop((x, wd));
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::RmsNorm {
                x: self.clone(),
                w: w.clone(),
                rstd: Storage::Cpu(rstd),
            },
        )
    }

    /// SiLU (swish): x · sigmoid(x).
    pub fn silu(&self) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::silu(self) {
            return t;
        }
        let out = kernels::map(&self.data(), kernels::silu);
        Tensor::from_op(out, self.shape().to_vec(), Op::Silu { a: self.clone() })
    }

    /// Rotary position embedding (Su et al., 2021) for `self` shaped [..., T, D] with D even, in
    /// the rotate-half convention of GPT-NeoX and Llama: at position p = `pos0` + (index along T),
    /// the pair `(x[i], x[i + D/2])` is rotated by the angle p · base^(−2i/D).
    pub fn rope(&self, base: f32, pos0: usize) -> Tensor {
        assert!(self.ndim() >= 2, "rope needs [..., T, D]");
        let d = last_dim(self.shape());
        let t = self.shape()[self.ndim() - 2];
        let (cos, sin) = kernels::rope_tables(pos0, t, d, base);
        #[cfg(feature = "cuda")]
        let (cos, sin) = match crate::cuda::ops::rope(self, cos, sin, t) {
            Ok(out) => return out,
            Err(tables) => tables,
        };
        let half = d / 2;
        let mut out = self.to_vec();
        kernels::for_rows(&mut out, d, |r, row| {
            let p = r % t;
            kernels::rope_rotate(
                row,
                &cos[p * half..(p + 1) * half],
                &sin[p * half..(p + 1) * half],
                false,
            );
        });
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::Rope {
                a: self.clone(),
                cos,
                sin,
                t,
            },
        )
    }

    /// Repeat every entry along `dim` `reps` times in place, like `torch.repeat_interleave`:
    /// [.., n, ..] -> [.., n·reps, ..], output index j reads input index j / reps. Grouped-query
    /// attention uses it to share each key/value head with a group of query heads.
    pub fn repeat_interleave(&self, dim: usize, reps: usize) -> Tensor {
        assert!(
            dim < self.ndim() && reps >= 1,
            "repeat_interleave out of range"
        );
        let (outer, n, inner) = narrow_dims(self.shape(), dim);
        let mut shape = self.shape().to_vec();
        shape[dim] = shape[dim]
            .checked_mul(reps)
            .unwrap_or_else(|| panic!("repeat_interleave: dim {dim} x {reps} overflows usize"));
        if let Err(e) = checked_numel(&shape) {
            panic!("repeat_interleave: {e}");
        }
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::repeat_interleave(self, dim, reps, shape.clone()) {
            return t;
        }
        let d = self.data();
        let mut out = Vec::with_capacity(numel(&shape));
        for o in 0..outer {
            for j in 0..n * reps {
                let s = (o * n + j / reps) * inner;
                out.extend_from_slice(&d[s..s + inner]);
            }
        }
        drop(d);
        Tensor::from_op(
            out,
            shape,
            Op::RepeatInterleave {
                a: self.clone(),
                dim,
                reps,
            },
        )
    }

    /// Gather rows of `self` (a [V, C] table) for each id. Output shape = `ids_shape + [C]`.
    pub fn embedding(&self, ids: &[usize], ids_shape: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "embedding table must be [V, C]");
        assert_eq!(ids.len(), numel(ids_shape));
        let (v, c) = (self.shape()[0], self.shape()[1]);
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::embedding(self, ids, ids_shape) {
            return t;
        }
        let t = self.data();
        let mut out = Vec::with_capacity(ids.len() * c);
        for &id in ids {
            assert!(id < v, "token id {id} out of range for vocab {v}");
            out.extend_from_slice(&t[id * c..(id + 1) * c]);
        }
        drop(t);
        let mut shape = ids_shape.to_vec();
        shape.push(c);
        Tensor::from_op(
            out,
            shape,
            Op::Embedding {
                table: self.clone(),
                ids: ids.to_vec(),
            },
        )
    }

    /// Mean cross-entropy of `self` ([N, V] logits) against integer targets: fused log-softmax + NLL.
    ///
    /// With N = 0 the mean is over no rows and the loss is NaN (0/0), as in PyTorch.
    ///
    /// # Panics
    /// If `self` is not 2-D, `targets.len() != N`, or a target is `>= V`.
    pub fn cross_entropy(&self, targets: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "cross_entropy expects [N, V] logits");
        let (n, v) = (self.shape()[0], self.shape()[1]);
        assert_eq!(
            targets.len(),
            n,
            "cross_entropy: {n} rows but {} targets",
            targets.len()
        );
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::cross_entropy(self, targets, None) {
            return t;
        }
        let x = self.data();
        let mut probs = vec![0.0f32; n * v];
        let mut loss = 0.0f64;
        for r in 0..n {
            let t = targets[r];
            assert!(t < v, "target {t} out of range for vocab {v}");
            loss += softmax_nll_row(&x[r * v..(r + 1) * v], &mut probs[r * v..(r + 1) * v], t);
        }
        drop(x);
        let out = vec![(loss / n as f64) as f32];
        Tensor::from_op(
            out,
            vec![1],
            Op::CrossEntropy {
                logits: self.clone(),
                targets: targets.to_vec(),
                probs: Storage::Cpu(probs),
            },
        )
    }

    /// Mean cross-entropy over the rows whose target is not `ignore_index`, like PyTorch's
    /// `F.cross_entropy(logits, targets, ignore_index=...)` with `reduction="mean"`: padding,
    /// prompt tokens in supervised fine-tuning, document boundaries in packed sequences.
    ///
    /// * Ignored rows contribute nothing to the loss, are not counted in the mean, and get an
    ///   exactly-zero gradient. Their logits are not read (a NaN there does not leak into the loss).
    /// * Counted rows use the same stable log-sum-exp as [`Tensor::cross_entropy`]: with no
    ///   ignored rows the loss and gradient are bit-identical to it.
    /// * If every row is ignored (or N = 0) the loss is NaN (0/0) and the gradient is all zeros,
    ///   which is exactly what PyTorch 2.x returns. Check `n_valid > 0` upstream if a NaN loss
    ///   would be fatal (e.g. a batch made only of padding).
    ///
    /// Use `usize::MAX` as `ignore_index` for the conventional "-100" sentinel.
    ///
    /// # Panics
    /// If `self` is not 2-D, `targets.len() != N`, or a non-ignored target is `>= V`.
    pub fn cross_entropy_masked(&self, targets: &[usize], ignore_index: usize) -> Tensor {
        assert_eq!(self.ndim(), 2, "cross_entropy_masked expects [N, V] logits");
        let (n, v) = (self.shape()[0], self.shape()[1]);
        assert_eq!(
            targets.len(),
            n,
            "cross_entropy_masked: {n} rows but {} targets",
            targets.len()
        );
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::cross_entropy(self, targets, Some(ignore_index)) {
            return t;
        }
        let x = self.data();
        let mut probs = vec![0.0f32; n * v];
        let mut loss = 0.0f64;
        let mut n_valid = 0usize;
        for r in 0..n {
            let t = targets[r];
            if t == ignore_index {
                continue;
            }
            assert!(t < v, "target {t} out of range for vocab {v}");
            loss += softmax_nll_row(&x[r * v..(r + 1) * v], &mut probs[r * v..(r + 1) * v], t);
            n_valid += 1;
        }
        drop(x);
        let out = vec![(loss / n_valid as f64) as f32];
        Tensor::from_op(
            out,
            vec![1],
            Op::CrossEntropyMasked {
                logits: self.clone(),
                targets: targets.to_vec(),
                ignore_index,
                probs: Storage::Cpu(probs),
                n_valid,
            },
        )
    }
}

/// One row of cross-entropy: writes softmax(row) into `probs` and returns −log softmax(row)[t]
/// = logsumexp(row) − row[t], max-subtracted so large logits do not overflow.
fn softmax_nll_row(row: &[f32], probs: &mut [f32], t: usize) -> f64 {
    let mx = row.iter().fold(f32::NEG_INFINITY, |m, &a| m.max(a));
    let mut z = 0.0f32;
    for (p, &a) in probs.iter_mut().zip(row) {
        *p = (a - mx).exp();
        z += *p;
    }
    probs.iter_mut().for_each(|p| *p /= z);
    f64::from(mx + z.ln() - row[t])
}
