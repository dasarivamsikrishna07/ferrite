//! Milestone 2 tensor ops: elementwise unary functions, reductions over one dimension, concat,
//! and index_select / gather, each with a hand-written backward. (The broadcasting binary ops and
//! `matmul_t` are in `ops.rs` next to `add`/`mul`/`matmul`.)
//!
//! Semantics follow PyTorch 2.x, including the edge cases: zero-size dimensions, NaN propagation,
//! and which element a `max` gradient goes to. Each op's doc comment states what it does there.

use crate::broadcast::{for_each_offset, split_at_dim};
use crate::kernels;
use crate::ops::Op;
use crate::tensor::{Tensor, checked_numel};

/// The elementwise unary ops sharing `Op::Unary`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryKind {
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
    Neg,
    Sqrt,
}

impl UnaryKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            UnaryKind::Exp => "exp",
            UnaryKind::Log => "log",
            UnaryKind::Relu => "relu",
            UnaryKind::Sigmoid => "sigmoid",
            UnaryKind::Tanh => "tanh",
            UnaryKind::Neg => "neg",
            UnaryKind::Sqrt => "sqrt",
        }
    }

    /// Whether backward reads the input's values. All but `neg` do (the ones whose derivative is
    /// a function of the output recompute it from the input rather than keep a copy of the
    /// output), so their input's version is recorded.
    pub(crate) fn reads_input(self) -> bool {
        self != UnaryKind::Neg
    }

    fn forward(self, x: f32) -> f32 {
        match self {
            UnaryKind::Exp => x.exp(),
            UnaryKind::Log => x.ln(),
            // `x < 0 → 0` keeps NaN (NaN < 0 is false) and −0.0, as torch.relu does
            UnaryKind::Relu => {
                if x < 0.0 {
                    0.0
                } else {
                    x
                }
            }
            UnaryKind::Sigmoid => sigmoid(x),
            UnaryKind::Tanh => x.tanh(),
            UnaryKind::Neg => -x,
            UnaryKind::Sqrt => x.sqrt(),
        }
    }

    /// d(out)/dx · g, written the way PyTorch's derivative formulas are.
    fn backward(self, x: f32, g: f32) -> f32 {
        match self {
            UnaryKind::Exp => g * x.exp(),
            UnaryKind::Log => g / x,
            // torch's threshold_backward: zero where x <= 0, so a NaN input passes g through
            UnaryKind::Relu => {
                if x <= 0.0 {
                    0.0
                } else {
                    g
                }
            }
            UnaryKind::Sigmoid => {
                let s = sigmoid(x);
                g * (1.0 - s) * s
            }
            UnaryKind::Tanh => {
                let t = x.tanh();
                g * (1.0 - t * t)
            }
            UnaryKind::Neg => -g,
            UnaryKind::Sqrt => g / (2.0 * x.sqrt()),
        }
    }
}

/// 1 / (1 + e^(−x)): 0 at −inf, 1 at +inf, NaN for NaN.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn unary_backward(a: &Tensor, kind: UnaryKind, g: &[f32]) {
    if !a.is_tracked() {
        return;
    }
    let ga: Vec<f32> = if kind.reads_input() {
        a.data()
            .iter()
            .zip(g)
            .map(|(&x, &gv)| kind.backward(x, gv))
            .collect()
    } else {
        g.iter().map(|&gv| kind.backward(0.0, gv)).collect()
    };
    a.accumulate_grad_owned(ga);
}

/// Output shape of a reduction over `dim`: the dim removed, or kept with size 1.
fn reduced_shape(shape: &[usize], dim: usize, keepdim: bool) -> Vec<usize> {
    let mut s = shape.to_vec();
    if keepdim {
        s[dim] = 1;
    } else {
        s.remove(dim);
    }
    s
}

fn check_dim(t: &Tensor, dim: usize, op: &str) {
    assert!(
        dim < t.ndim(),
        "{op}: dim {dim} out of range for shape {:?}",
        t.shape()
    );
}

pub(crate) fn sum_dim_backward(a: &Tensor, dim: usize, g: &[f32], mean: bool) {
    if !a.is_tracked() {
        return;
    }
    let (outer, n, inner) = split_at_dim(a.shape(), dim);
    let nf = n as f32;
    let mut ga = vec![0.0f32; a.numel()];
    for o in 0..outer {
        let go = &g[o * inner..(o + 1) * inner];
        for j in 0..n {
            let dst = &mut ga[(o * n + j) * inner..(o * n + j + 1) * inner];
            for (d, &gv) in dst.iter_mut().zip(go) {
                *d = if mean { gv / nf } else { gv }; // mean: g / n, as PyTorch
            }
        }
    }
    a.accumulate_grad_owned(ga);
}

pub(crate) fn max_dim_backward(a: &Tensor, dim: usize, idx: &[usize], g: &[f32]) {
    if !a.is_tracked() {
        return;
    }
    let (_, n, inner) = split_at_dim(a.shape(), dim);
    let mut ga = vec![0.0f32; a.numel()];
    for (p, (&j, &gv)) in idx.iter().zip(g).enumerate() {
        let (o, i) = (p / inner, p % inner);
        ga[(o * n + j) * inner + i] = gv;
    }
    a.accumulate_grad_owned(ga);
}

pub(crate) fn concat_backward(parts: &[Tensor], dim: usize, g: &[f32]) {
    let total: usize = parts.iter().map(|t| t.shape()[dim]).sum();
    let (outer, _, inner) = split_at_dim(parts[0].shape(), dim);
    let mut start = 0;
    for t in parts {
        let len = t.shape()[dim];
        if t.is_tracked() {
            let mut gt = Vec::with_capacity(t.numel());
            for o in 0..outer {
                let s = (o * total + start) * inner;
                gt.extend_from_slice(&g[s..s + len * inner]);
            }
            t.accumulate_grad_owned(gt);
        }
        start += len;
    }
}

pub(crate) fn index_select_backward(a: &Tensor, dim: usize, index: &[usize], g: &[f32]) {
    if !a.is_tracked() {
        return;
    }
    let (outer, n, inner) = split_at_dim(a.shape(), dim);
    let m = index.len();
    let mut ga = vec![0.0f32; a.numel()];
    for o in 0..outer {
        for (j, &src) in index.iter().enumerate() {
            let gs = &g[(o * m + j) * inner..(o * m + j + 1) * inner];
            let dst = &mut ga[(o * n + src) * inner..(o * n + src + 1) * inner];
            for (d, &gv) in dst.iter_mut().zip(gs) {
                *d += gv; // index_add: a repeated index gets every gradient that read it
            }
        }
    }
    a.accumulate_grad_owned(ga);
}

/// Strides for walking a gather/scatter index of shape `index_shape` through the input: the
/// input's row-major strides with `dim`'s stride zeroed (that coordinate comes from the index).
fn gather_strides(input_shape: &[usize], dim: usize) -> (Vec<usize>, usize) {
    let mut st = kernels::strides(input_shape);
    let d = st[dim];
    st[dim] = 0;
    (st, d)
}

/// The flat offset in the input of every element `gather` reads (the GPU path gathers and
/// scatters through these).
#[cfg(feature = "cuda")]
pub(crate) fn gather_sources(
    input_shape: &[usize],
    dim: usize,
    index: &[usize],
    index_shape: &[usize],
) -> Vec<usize> {
    let (st, st_dim) = gather_strides(input_shape, dim);
    let mut src = vec![0usize; index.len()];
    for_each_offset(index_shape, &st, |i, off| {
        src[i] = off + index[i] * st_dim;
    });
    src
}

pub(crate) fn gather_backward(
    a: &Tensor,
    dim: usize,
    index: &[usize],
    index_shape: &[usize],
    g: &[f32],
) {
    if !a.is_tracked() {
        return;
    }
    let (st, st_dim) = gather_strides(a.shape(), dim);
    let mut ga = vec![0.0f32; a.numel()];
    for_each_offset(index_shape, &st, |i, off| {
        ga[off + index[i] * st_dim] += g[i]; // scatter_add
    });
    a.accumulate_grad_owned(ga);
}

// ---- public op API ------------------------------------------------------------------------------
impl Tensor {
    fn unary(&self, kind: UnaryKind) -> Tensor {
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::unary(self, kind) {
            return t;
        }
        let out = kernels::map(&self.data(), move |x| kind.forward(x));
        Tensor::from_op(
            out,
            self.shape().to_vec(),
            Op::Unary {
                a: self.clone(),
                kind,
            },
        )
    }

    /// Elementwise eˣ. Gradient g·eˣ (recomputed from the input in backward rather than kept, so
    /// the input's version is recorded). exp(−inf) = 0, exp(NaN) = NaN.
    pub fn exp(&self) -> Tensor {
        self.unary(UnaryKind::Exp)
    }

    /// Elementwise natural logarithm. As in PyTorch: log(0) = −inf, log of a negative number or
    /// NaN is NaN; the gradient g/x is ±inf at ±0. Backward reads the input (version recorded).
    pub fn log(&self) -> Tensor {
        self.unary(UnaryKind::Log)
    }

    /// Elementwise max(x, 0), as `torch.relu`: NaN stays NaN and −0.0 stays −0.0. The gradient
    /// is g where x > 0 and 0 where x ≤ 0; at a NaN input it is g (PyTorch's rule: zero only where
    /// x ≤ 0). Backward reads the input (version recorded).
    pub fn relu(&self) -> Tensor {
        self.unary(UnaryKind::Relu)
    }

    /// Elementwise 1 / (1 + e⁻ˣ). Gradient g·(1 − σ)·σ. Backward reads the input (version
    /// recorded).
    pub fn sigmoid(&self) -> Tensor {
        self.unary(UnaryKind::Sigmoid)
    }

    /// Elementwise tanh. Gradient g·(1 − tanh²). Backward reads the input (version recorded).
    pub fn tanh(&self) -> Tensor {
        self.unary(UnaryKind::Tanh)
    }

    /// Elementwise −x. Backward reads nothing.
    pub fn neg(&self) -> Tensor {
        self.unary(UnaryKind::Neg)
    }

    /// Elementwise square root. As in PyTorch: sqrt of a negative number is NaN, the gradient
    /// g / (2·√x) is +inf at 0 (−inf at −0.0). Backward reads the input (version recorded).
    pub fn sqrt(&self) -> Tensor {
        self.unary(UnaryKind::Sqrt)
    }

    /// Sum over dimension `dim`, accumulated in f64 (like [`Tensor::sum`]). The dim is removed,
    /// or kept with size 1 if `keepdim` (`torch.sum(x, dim, keepdim)`); reducing the only dim of
    /// a 1-D tensor without `keepdim` gives a 0-d tensor. Summing over a size-0 dim gives zeros.
    ///
    /// # Panics
    /// If `dim >= self.ndim()`.
    pub fn sum_dim(&self, dim: usize, keepdim: bool) -> Tensor {
        check_dim(self, dim, "sum_dim");
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::sum_dim(self, dim, keepdim, false) {
            return t;
        }
        let out = self.reduce_f64(dim, |s, _| s);
        Tensor::from_op(
            out,
            reduced_shape(self.shape(), dim, keepdim),
            Op::SumDim {
                a: self.clone(),
                dim,
            },
        )
    }

    /// Mean over dimension `dim` (shapes as in [`Tensor::sum_dim`]). The mean over a size-0 dim
    /// is NaN (0/0), as in PyTorch.
    ///
    /// # Panics
    /// If `dim >= self.ndim()`.
    pub fn mean_dim(&self, dim: usize, keepdim: bool) -> Tensor {
        check_dim(self, dim, "mean_dim");
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::sum_dim(self, dim, keepdim, true) {
            return t;
        }
        let out = self.reduce_f64(dim, |s, n| s / n as f64);
        Tensor::from_op(
            out,
            reduced_shape(self.shape(), dim, keepdim),
            Op::MeanDim {
                a: self.clone(),
                dim,
            },
        )
    }

    /// `[outer, inner]` results of summing along `dim` in f64, finished by `f(sum, n)`.
    fn reduce_f64(&self, dim: usize, f: impl Fn(f64, usize) -> f64) -> Vec<f32> {
        let (outer, n, inner) = split_at_dim(self.shape(), dim);
        let x = self.data();
        let mut out = Vec::with_capacity(outer * inner);
        let mut acc = vec![0.0f64; inner];
        for o in 0..outer {
            acc.fill(0.0);
            for j in 0..n {
                let row = &x[(o * n + j) * inner..(o * n + j + 1) * inner];
                for (s, &v) in acc.iter_mut().zip(row) {
                    *s += f64::from(v);
                }
            }
            out.extend(acc.iter().map(|&s| f(s, n) as f32));
        }
        out
    }

    /// Maximum over dimension `dim` (shapes as in [`Tensor::sum_dim`]), the values of
    /// `torch.max(x, dim, keepdim)`.
    ///
    /// Which element gets the gradient: the *first* position along `dim` holding the maximum (ties
    /// go to the lowest index), and if the slice contains NaN the result is NaN and the gradient
    /// goes to the first NaN. Both match PyTorch's CPU `max(dim)` (checked against torch 2.16,
    /// including all-equal rows and rows with NaN). Only that one element receives the gradient;
    /// note that `torch.amax` instead splits it evenly among ties. −0.0 and +0.0 compare equal, so
    /// the first of them wins.
    ///
    /// # Panics
    /// If `dim >= self.ndim()`, or the dim has size 0 while the output is non-empty (PyTorch
    /// raises "Expected reduction dim to have non-zero size").
    pub fn max_dim(&self, dim: usize, keepdim: bool) -> Tensor {
        check_dim(self, dim, "max_dim");
        #[cfg(feature = "cuda")]
        if let Some(t) =
            crate::cuda::ops::max_dim(self, dim, reduced_shape(self.shape(), dim, keepdim))
        {
            return t;
        }
        let (vals, idx) = self.max_with_index(dim);
        Tensor::from_op(
            vals,
            reduced_shape(self.shape(), dim, keepdim),
            Op::MaxDim {
                a: self.clone(),
                dim,
                idx,
            },
        )
    }

    /// The index along `dim` that [`Tensor::max_dim`] takes each output from (the first maximum,
    /// or the first NaN), laid out like `max_dim(dim, false)`. Not differentiable.
    ///
    /// # Panics
    /// As [`Tensor::max_dim`].
    pub fn argmax_dim(&self, dim: usize) -> Vec<usize> {
        check_dim(self, dim, "argmax_dim");
        #[cfg(feature = "cuda")]
        if let Some(idx) = crate::cuda::ops::argmax_dim(self, dim) {
            return idx;
        }
        self.max_with_index(dim).1
    }

    fn max_with_index(&self, dim: usize) -> (Vec<f32>, Vec<usize>) {
        let (outer, n, inner) = split_at_dim(self.shape(), dim);
        assert!(
            n > 0 || outer * inner == 0,
            "max_dim: reduction dim {dim} of shape {:?} has size 0",
            self.shape()
        );
        let x = self.data();
        let mut vals = Vec::with_capacity(outer * inner);
        let mut idx = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            for i in 0..inner {
                let at = |j: usize| x[(o * n + j) * inner + i];
                let (mut best, mut bj) = (at(0), 0);
                for j in 1..n {
                    let v = at(j);
                    // strictly greater keeps the first of equal values; the first NaN wins and
                    // stays (nothing compares greater than NaN, and NaN > x is false)
                    if !best.is_nan() && (v > best || v.is_nan()) {
                        best = v;
                        bj = j;
                    }
                }
                vals.push(best);
                idx.push(bj);
            }
        }
        (vals, idx)
    }

    /// Concatenate tensors along `dim` (`torch.cat`). Every tensor must have the same number of
    /// dims and the same sizes outside `dim`; pieces of size 0 along `dim` are allowed. Each
    /// input's gradient is its slice of the output gradient. Backward reads no values.
    ///
    /// # Panics
    /// If `tensors` is empty, `dim` is out of range, or the shapes disagree outside `dim`.
    pub fn concat(tensors: &[&Tensor], dim: usize) -> Tensor {
        assert!(!tensors.is_empty(), "concat: no tensors");
        let first = tensors[0].shape();
        assert!(
            dim < first.len(),
            "concat: dim {dim} out of range for shape {first:?}"
        );
        let mut total = 0usize;
        for t in tensors {
            let s = t.shape();
            let same = s.len() == first.len()
                && s.iter()
                    .zip(first)
                    .enumerate()
                    .all(|(d, (x, y))| d == dim || x == y);
            assert!(
                same,
                "concat: shape {s:?} does not match {first:?} outside dim {dim}"
            );
            total = total
                .checked_add(s[dim])
                .unwrap_or_else(|| panic!("concat: dim {dim} overflows usize"));
        }
        let mut shape = first.to_vec();
        shape[dim] = total;
        if let Err(e) = checked_numel(&shape) {
            panic!("concat: {e}");
        }
        #[cfg(feature = "cuda")]
        if let Some(t) = crate::cuda::ops::concat(tensors, dim, shape.clone()) {
            return t;
        }
        let (outer, _, inner) = split_at_dim(first, dim);
        let datas: Vec<_> = tensors.iter().map(|t| t.data()).collect();
        let mut out = Vec::with_capacity(outer * total * inner);
        for o in 0..outer {
            for (t, d) in tensors.iter().zip(&datas) {
                let len = t.shape()[dim] * inner;
                out.extend_from_slice(&d[o * len..(o + 1) * len]);
            }
        }
        drop(datas);
        Tensor::from_op(
            out,
            shape,
            Op::Concat {
                parts: tensors.iter().map(|&t| t.clone()).collect(),
                dim,
            },
        )
    }

    /// Select entries along `dim` by `index` (`torch.index_select`): output size along `dim` is
    /// `index.len()`, entry j is input entry `index[j]`. Indices may repeat (their gradients add
    /// up, like `index_add`) and may be empty (a size-0 dim). Backward reads no values.
    ///
    /// # Panics
    /// If `dim` is out of range or an index is `>= self.shape()[dim]`.
    pub fn index_select(&self, dim: usize, index: &[usize]) -> Tensor {
        check_dim(self, dim, "index_select");
        let (outer, n, inner) = split_at_dim(self.shape(), dim);
        for &i in index {
            assert!(
                i < n,
                "index_select: index {i} out of range for dim {dim} of size {n}"
            );
        }
        let mut shape = self.shape().to_vec();
        shape[dim] = index.len();
        if let Err(e) = checked_numel(&shape) {
            panic!("index_select: {e}");
        }
        #[cfg(feature = "cuda")]
        let shape = match crate::cuda::ops::index_select(self, dim, index, shape) {
            Ok(t) => return t,
            Err(shape) => shape,
        };
        let x = self.data();
        let mut out = Vec::with_capacity(outer * index.len() * inner);
        for o in 0..outer {
            for &i in index {
                let s = (o * n + i) * inner;
                out.extend_from_slice(&x[s..s + inner]);
            }
        }
        drop(x);
        Tensor::from_op(
            out,
            shape,
            Op::IndexSelect {
                a: self.clone(),
                dim,
                index: index.to_vec(),
            },
        )
    }

    /// `torch.gather(self, dim, index)`: `index` (row-major, shaped `index_shape`, same number of
    /// dims as `self`) picks, for every output position p, the element of `self` at p with its
    /// `dim` coordinate replaced by `index[p]`. The output has shape `index_shape`; outside `dim`
    /// it may be smaller than `self` (as in PyTorch). The gradient is scattered back with
    /// `scatter_add`, so repeated indices accumulate. Backward reads no values.
    ///
    /// # Panics
    /// If `dim` is out of range, `index_shape` has a different number of dims or a larger size
    /// than `self` outside `dim`, `index.len()` does not match `index_shape`, or an index is
    /// `>= self.shape()[dim]`.
    pub fn gather(&self, dim: usize, index: &[usize], index_shape: &[usize]) -> Tensor {
        check_dim(self, dim, "gather");
        let s = self.shape();
        assert_eq!(
            index_shape.len(),
            s.len(),
            "gather: index shape {index_shape:?} must have as many dims as {s:?}"
        );
        for (d, (&i, &n)) in index_shape.iter().zip(s).enumerate() {
            assert!(
                d == dim || i <= n,
                "gather: index shape {index_shape:?} is larger than {s:?} in dim {d}"
            );
        }
        let count = checked_numel(index_shape).unwrap_or_else(|e| panic!("gather: {e}"));
        assert_eq!(
            index.len(),
            count,
            "gather: {} indices for index shape {index_shape:?}",
            index.len()
        );
        let n = s[dim];
        for &i in index {
            assert!(
                i < n,
                "gather: index {i} out of range for dim {dim} of size {n}"
            );
        }
        #[cfg(feature = "cuda")]
        if self.device().is_cuda() {
            let sources = gather_sources(s, dim, index, index_shape);
            if let Some(t) = crate::cuda::ops::gather(self, dim, index, index_shape, &sources) {
                return t;
            }
        }
        let (st, st_dim) = gather_strides(s, dim);
        let x = self.data();
        let mut out = vec![0.0f32; count];
        for_each_offset(index_shape, &st, |i, off| {
            out[i] = x[off + index[i] * st_dim];
        });
        drop(x);
        Tensor::from_op(
            out,
            index_shape.to_vec(),
            Op::Gather {
                a: self.clone(),
                dim,
                index: index.to_vec(),
                index_shape: index_shape.to_vec(),
            },
        )
    }
}
