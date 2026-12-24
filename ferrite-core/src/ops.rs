//! Differentiable operations: forward kernels plus hand-derived backward passes.
//!
//! Every op follows the same pattern: compute the output eagerly, then `Tensor::from_op` records an
//! [`Op`] holding the inputs and any values the backward pass needs. `Op::backward` receives the
//! gradient of the loss w.r.t. this op's output and accumulates gradients into its inputs.
//! Derivations: docs/guide/03-backward-derivations.md.

use crate::kernels::{self, GELU_A, GELU_C, gelu};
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
    Softmax {
        a: Tensor,
        out: Vec<f32>,
        scale: f32,
    },
    Gelu {
        a: Tensor,
    },
    LayerNorm {
        x: Tensor,
        w: Tensor,
        b: Tensor,
        mean: Vec<f32>,
        rstd: Vec<f32>,
    },
    RmsNorm {
        x: Tensor,
        w: Tensor,
        rstd: Vec<f32>,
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
        probs: Vec<f32>,
    },
    /// `probs` holds softmax rows for the counted rows only (ignored rows are all zero);
    /// `n_valid` is the number of targets that are not `ignore_index`.
    CrossEntropyMasked {
        logits: Tensor,
        targets: Vec<usize>,
        ignore_index: usize,
        probs: Vec<f32>,
        n_valid: usize,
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
            // d(a*b)/da needs b, d(a*b)/db needs a; same for matmul
            Mul { a, b } | MatMul { a, b, .. } => {
                let mut v = Vec::with_capacity(2);
                if b.is_tracked() {
                    v.push((0, a));
                }
                if a.is_tracked() {
                    v.push((1, b));
                }
                v
            }
            Gelu { a } | Silu { a } => vec![(0, a)],
            LayerNorm { x, w, .. } | RmsNorm { x, w, .. } => vec![(0, x), (1, w)],
            _ => Vec::new(),
        }
    }

    pub(crate) fn inputs(&self) -> Vec<&Tensor> {
        use Op::*;
        match self {
            Add { a, b } | Mul { a, b } | MatMul { a, b, .. } => vec![a, b],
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
            | RepeatInterleave { a, .. } => vec![a],
            LayerNorm { x, w, b, .. } => vec![x, w, b],
            RmsNorm { x, w, .. } => vec![x, w],
            Embedding { table, .. } => vec![table],
            CrossEntropy { logits, .. } | CrossEntropyMasked { logits, .. } => vec![logits],
        }
    }

    /// The input handles, by value (for the iterative drop of a graph, see `tensor.rs`).
    pub(crate) fn into_inputs(self) -> Vec<Tensor> {
        use Op::*;
        match self {
            Add { a, b } | Mul { a, b } | MatMul { a, b, .. } => vec![a, b],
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
            | RepeatInterleave { a, .. } => vec![a],
            LayerNorm { x, w, b, .. } => vec![x, w, b],
            RmsNorm { x, w, .. } => vec![x, w],
            Embedding { table, .. } => vec![table],
            CrossEntropy { logits, .. } | CrossEntropyMasked { logits, .. } => vec![logits],
        }
    }

    /// `out` is this op's output node, `g` the gradient of the loss w.r.t. it.
    pub(crate) fn backward(&self, out: &Tensor, g: &[f32]) {
        match self {
            Op::Add { a, b } => {
                if a.is_tracked() {
                    a.accumulate_grad(g);
                }
                if b.is_tracked() {
                    b.accumulate_grad(&reduce_broadcast(g, b.numel()));
                }
            }
            Op::Mul { a, b } => {
                let (ad, bd) = (a.data(), b.data());
                let bn = bd.len();
                if a.is_tracked() {
                    let ga: Vec<f32> = g
                        .iter()
                        .enumerate()
                        .map(|(i, gv)| gv * bd[i % bn])
                        .collect();
                    a.accumulate_grad(&ga);
                }
                if b.is_tracked() {
                    let prod: Vec<f32> = g.iter().zip(ad.iter()).map(|(gv, av)| gv * av).collect();
                    b.accumulate_grad(&reduce_broadcast(&prod, bn));
                }
            }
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
            } => layernorm_backward(x, w, b, mean, rstd, g),
            Op::RmsNorm { x, w, rstd } => rmsnorm_backward(x, w, rstd, g),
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
                    let c = table.shape()[1];
                    let mut gt = vec![0.0f32; table.numel()];
                    for (i, &id) in ids.iter().enumerate() {
                        for (d, gv) in gt[id * c..(id + 1) * c]
                            .iter_mut()
                            .zip(&g[i * c..(i + 1) * c])
                        {
                            *d += gv; // scatter-add: a token that appears twice gets both gradients
                        }
                    }
                    table.accumulate_grad(&gt);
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
                    let mut gl = probs.clone();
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
                    let mut gl = probs.clone();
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
        }
    }
}

/// The size of the last dimension (1 for a 0-d tensor, whose single element is its own row).
fn last_dim(shape: &[usize]) -> usize {
    shape.last().copied().unwrap_or(1)
}

/// Sum a full-size gradient down to a trailing-dims broadcast operand of `n` elements.
/// Give every tracked tensor in `ts` its (empty) gradient: the backward of an op over a zero-size
/// dimension, where every input is empty.
fn accumulate_empty(ts: &[&Tensor]) {
    for t in ts {
        if t.is_tracked() {
            t.accumulate_grad(&vec![0.0; t.numel()]);
        }
    }
}

fn reduce_broadcast(g: &[f32], n: usize) -> Vec<f32> {
    if g.len() == n {
        return g.to_vec();
    }
    if n == 0 {
        // an empty broadcast operand: its (empty) gradient; chunks(0) would panic
        return Vec::new();
    }
    let mut out = vec![0.0f32; n];
    for chunk in g.chunks(n) {
        for (o, x) in out.iter_mut().zip(chunk) {
            *o += x;
        }
    }
    out
}

fn check_broadcast(a: &Tensor, b: &Tensor, op: &str) {
    let (sa, sb) = (a.shape(), b.shape());
    let ok = sb.len() <= sa.len() && sa[sa.len() - sb.len()..] == *sb;
    assert!(
        ok,
        "{op}: shape {sb:?} must equal the trailing dims of {sa:?}"
    );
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
    /// `self + other`, `other` broadcast over leading dims (shape = trailing dims of self).
    pub fn add(&self, other: &Tensor) -> Tensor {
        check_broadcast(self, other, "add");
        let bd = other.data();
        let bn = bd.len();
        let out: Vec<f32> = self
            .data()
            .iter()
            .enumerate()
            .map(|(i, a)| a + bd[i % bn])
            .collect();
        drop(bd);
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::Add {
                a: self.clone(),
                b: other.clone(),
            },
        )
    }

    /// Elementwise product with the same broadcast rule as [`Tensor::add`].
    pub fn mul(&self, other: &Tensor) -> Tensor {
        check_broadcast(self, other, "mul");
        let bd = other.data();
        let bn = bd.len();
        let out: Vec<f32> = self
            .data()
            .iter()
            .enumerate()
            .map(|(i, a)| a * bd[i % bn])
            .collect();
        drop(bd);
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::Mul {
                a: self.clone(),
                b: other.clone(),
            },
        )
    }

    pub fn scale(&self, s: f32) -> Tensor {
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
        let s: f64 = self.data().iter().map(|&x| x as f64).sum();
        Tensor::from_op(vec![s as f32], vec![1], Op::Sum { a: self.clone() })
    }

    /// Mean of all elements. The mean of an empty tensor is NaN (0/0), as in PyTorch; its
    /// gradient is empty.
    pub fn mean(&self) -> Tensor {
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
        let saved = out.clone();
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
                mean,
                rstd,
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
                rstd,
            },
        )
    }

    /// SiLU (swish): x · sigmoid(x).
    pub fn silu(&self) -> Tensor {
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
                probs,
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
                probs,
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
