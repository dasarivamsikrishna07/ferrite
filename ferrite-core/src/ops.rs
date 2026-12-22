//! Differentiable operations: forward kernels plus hand-derived backward passes.
//!
//! Every op follows the same pattern: compute the output eagerly, then `Tensor::from_op` records an
//! [`Op`] holding the inputs and any values the backward pass needs. `Op::backward` receives the
//! gradient of the loss w.r.t. this op's output and accumulates gradients into its inputs.
//! Derivations: docs/guide/03-backward-derivations.md.

use crate::kernels;
use crate::tensor::{Tensor, numel};

const GELU_C: f32 = 0.797_884_6; // sqrt(2/pi)
const GELU_A: f32 = 0.044_715;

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
    Embedding {
        table: Tensor,
        ids: Vec<usize>,
    },
    CrossEntropy {
        logits: Tensor,
        targets: Vec<usize>,
        probs: Vec<f32>,
    },
}

impl Op {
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
            | Gelu { a } => vec![a],
            LayerNorm { x, w, b, .. } => vec![x, w, b],
            Embedding { table, .. } => vec![table],
            CrossEntropy { logits, .. } => vec![logits],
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
                    let c = *a.shape().last().unwrap();
                    let mut ga = vec![0.0f32; g.len()];
                    for ((gr, sr), dr) in g.chunks(c).zip(s.chunks(c)).zip(ga.chunks_mut(c)) {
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
        }
    }
}

/// Sum a full-size gradient down to a trailing-dims broadcast operand of `n` elements.
fn reduce_broadcast(g: &[f32], n: usize) -> Vec<f32> {
    if g.len() == n {
        return g.to_vec();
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

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_C * (x + GELU_A * x * x * x)).tanh())
}

fn gelu_grad(x: f32) -> f32 {
    let u = GELU_C * (x + GELU_A * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
}

fn layernorm_backward(x: &Tensor, w: &Tensor, b: &Tensor, mean: &[f32], rstd: &[f32], g: &[f32]) {
    let c = w.numel();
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
        let out = kernels::matmul(&self.data(), &other.data(), batch, m, k, n, b_batched);
        let mut shape = lead.to_vec();
        shape.extend([m, n]);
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

    pub fn sum(&self) -> Tensor {
        let s: f64 = self.data().iter().map(|&x| x as f64).sum();
        Tensor::from_op(vec![s as f32], vec![1], Op::Sum { a: self.clone() })
    }

    pub fn mean(&self) -> Tensor {
        let s: f64 = self.data().iter().map(|&x| x as f64).sum();
        Tensor::from_op(
            vec![(s / self.numel() as f64) as f32],
            vec![1],
            Op::Mean { a: self.clone() },
        )
    }

    /// Softmax over the last dimension (max-subtracted, so large logits don't overflow).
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
        let c = *self.shape().last().expect("softmax of a 0-d tensor");
        let t = if causal {
            self.shape()[self.ndim() - 2]
        } else {
            0
        };
        let mut out = self.to_vec();
        kernels::for_rows(&mut out, c, |r, row| {
            let valid = if causal { r % t + 1 } else { c };
            let mx = row[..valid]
                .iter()
                .fold(f32::NEG_INFINITY, |m, &x| m.max(x * scale));
            let mut z = 0.0f32;
            for x in row[..valid].iter_mut() {
                *x = (*x * scale - mx).exp();
                z += *x;
            }
            for x in row[..valid].iter_mut() {
                *x /= z;
            }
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
    pub fn layernorm(&self, w: &Tensor, b: &Tensor, eps: f32) -> Tensor {
        let c = *self.shape().last().unwrap();
        assert_eq!(w.shape(), [c]);
        assert_eq!(b.shape(), [c]);
        let x = self.data();
        let (wd, bd) = (w.data(), b.data());
        let rows = x.len() / c;
        // per-row statistics first (cheap), then the normalised rows in parallel
        let stats: Vec<(f32, f32)> = x
            .chunks(c)
            .map(|xr| {
                let mu = xr.iter().sum::<f32>() / c as f32;
                let var = xr.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / c as f32;
                (mu, 1.0 / (var + eps).sqrt())
            })
            .collect();
        let mut out = vec![0.0f32; x.len()];
        // plain slices (RefCell guards are not Sync, slices are)
        let (xs, ws, bs): (&[f32], &[f32], &[f32]) = (&x, &wd, &bd);
        kernels::for_rows(&mut out, c, |r, row| {
            let (mu, rs) = stats[r];
            let (wd, bd) = (ws, bs);
            let xr = &xs[r * c..(r + 1) * c];
            for j in 0..c {
                row[j] = (xr[j] - mu) * rs * wd[j] + bd[j];
            }
        });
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

    /// Gather rows of `self` (a [V, C] table) for each id. Output shape = ids_shape + [C].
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
    pub fn cross_entropy(&self, targets: &[usize]) -> Tensor {
        assert_eq!(self.ndim(), 2, "cross_entropy expects [N, V] logits");
        let (n, v) = (self.shape()[0], self.shape()[1]);
        assert_eq!(targets.len(), n);
        let x = self.data();
        let mut probs = vec![0.0f32; n * v];
        let mut loss = 0.0f64;
        for r in 0..n {
            let row = &x[r * v..(r + 1) * v];
            let mx = row.iter().fold(f32::NEG_INFINITY, |m, &a| m.max(a));
            let mut z = 0.0f32;
            for (p, &a) in probs[r * v..(r + 1) * v].iter_mut().zip(row) {
                *p = (a - mx).exp();
                z += *p;
            }
            probs[r * v..(r + 1) * v].iter_mut().for_each(|p| *p /= z);
            let t = targets[r];
            assert!(t < v, "target {t} out of range for vocab {v}");
            loss += f64::from(mx + z.ln() - row[t]); // -log softmax[t] = logsumexp - x_t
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
}
