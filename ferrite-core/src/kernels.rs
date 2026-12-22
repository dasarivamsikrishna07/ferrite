//! CPU kernels. Plain loops in cache-friendly order, parallel over independent rows with rayon.
//! These are the reference implementations every faster backend is tested against.

use rayon::prelude::*;

/// Rows below this many multiply-adds run serially: thread hand-off would cost more than it saves.
pub const PAR_THRESHOLD: usize = 1 << 15;

/// √(2/π), the constant inside GPT-2's tanh GELU.
pub const GELU_C: f32 = 0.797_884_6;
/// The cubic coefficient of GPT-2's tanh GELU.
pub const GELU_A: f32 = 0.044_715;

/// GELU, tanh approximation (GPT-2): 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))).
#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_C * (x + GELU_A * x * x * x)).tanh())
}

/// In place: row ← softmax(scale · row), max-subtracted so large values don't overflow.
#[inline]
pub fn softmax_scaled(row: &mut [f32], scale: f32) {
    let mx = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x * scale));
    let mut z = 0.0f32;
    for x in row.iter_mut() {
        *x = (*x * scale - mx).exp();
        z += *x;
    }
    for x in row.iter_mut() {
        *x /= z;
    }
}

/// LayerNorm of every `c`-long row of `x` into `out`: (x − mean) / sqrt(var + eps) · w + b with the
/// biased variance. The exact arithmetic of `Tensor::layernorm`, which calls this.
pub fn layernorm_rows(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Vec<(f32, f32)> {
    let c = w.len();
    let stats: Vec<(f32, f32)> = x
        .chunks(c)
        .map(|xr| {
            let mu = xr.iter().sum::<f32>() / c as f32;
            let var = xr.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / c as f32;
            (mu, 1.0 / (var + eps).sqrt())
        })
        .collect();
    for_rows(out, c, |r, row| {
        let (mu, rs) = stats[r];
        let xr = &x[r * c..(r + 1) * c];
        for j in 0..c {
            row[j] = (xr[j] - mu) * rs * w[j] + b[j];
        }
    });
    stats
}

/// out[b] = a[b] @ w[b or shared]: a is [batch, m, k], w is [batch?, k, n], out is [batch, m, n].
///
/// i-k-j loop order: the inner loop walks a row of `w` and a row of `out` contiguously, which the
/// compiler auto-vectorises. Parallel over the batch*m output rows.
pub fn matmul(
    a: &[f32],
    w: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    w_batched: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * m * n];
    // Register blocking: compute ROWS output rows together so each row of `w` pulled from cache is
    // reused ROWS times (the one-row version was bound by re-reading `w` for every output row).
    const ROWS: usize = 4;
    let block = |bi: usize, first_row: usize, out_blk: &mut [f32]| {
        let wb = if w_batched {
            &w[bi * k * n..(bi + 1) * k * n]
        } else {
            w
        };
        let nrows = out_blk.len() / n;
        let base = (bi * m + first_row) * k;
        if nrows == ROWS {
            let (o01, o23) = out_blk.split_at_mut(2 * n);
            let (o0, o1) = o01.split_at_mut(n);
            let (o2, o3) = o23.split_at_mut(n);
            for kk in 0..k {
                let (a0, a1, a2, a3) = (
                    a[base + kk],
                    a[base + k + kk],
                    a[base + 2 * k + kk],
                    a[base + 3 * k + kk],
                );
                let w_row = &wb[kk * n..(kk + 1) * n];
                for j in 0..n {
                    let wv = w_row[j];
                    o0[j] += a0 * wv;
                    o1[j] += a1 * wv;
                    o2[j] += a2 * wv;
                    o3[j] += a3 * wv;
                }
            }
        } else {
            for (i, out_row) in out_blk.chunks_mut(n).enumerate() {
                let a_row = &a[base + i * k..base + (i + 1) * k];
                for (kk, &av) in a_row.iter().enumerate() {
                    let w_row = &wb[kk * n..(kk + 1) * n];
                    for (o, &wv) in out_row.iter_mut().zip(w_row) {
                        *o += av * wv;
                    }
                }
            }
        }
    };
    // blocks never cross a batch boundary (each batch may use a different w)
    let per_batch = |(bi, ob): (usize, &mut [f32])| {
        ob.chunks_mut(ROWS * n)
            .enumerate()
            .for_each(|(blk, o)| block(bi, blk * ROWS, o));
    };
    let par_rows = |(bi, ob): (usize, &mut [f32])| {
        ob.par_chunks_mut(ROWS * n)
            .enumerate()
            .for_each(|(blk, o)| block(bi, blk * ROWS, o));
    };
    if batch * m * k * n < PAR_THRESHOLD {
        out.chunks_mut(m * n).enumerate().for_each(per_batch);
    } else if batch >= rayon::current_num_threads() {
        out.par_chunks_mut(m * n).enumerate().for_each(per_batch);
    } else {
        out.chunks_mut(m * n).enumerate().for_each(par_rows);
    }
    out
}

/// Gradient w.r.t. `a` of out = a @ w:  da = dout @ wᵀ.
/// da[i, kk] = Σ_j dout[i, j] · w[kk, j]  (a dot product of two contiguous rows).
///
/// Computed as dout @ (wᵀ) with w transposed once up front, so it reuses the vectorisable i-k-j
/// kernel. (The obvious row·row dot-product version is a serial floating-point reduction that the
/// compiler may not reorder, so it cannot use SIMD: it measured ~3x slower.)
pub fn matmul_grad_a(
    dout: &[f32],
    w: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    w_batched: bool,
) -> Vec<f32> {
    let w_batches = if w_batched { batch } else { 1 };
    let mut wt = vec![0.0f32; w.len()];
    for b in 0..w_batches {
        let (src, dst) = (
            &w[b * k * n..(b + 1) * k * n],
            &mut wt[b * k * n..(b + 1) * k * n],
        );
        for kk in 0..k {
            for j in 0..n {
                dst[j * k + kk] = src[kk * n + j];
            }
        }
    }
    matmul(dout, &wt, batch, m, n, k, w_batched)
}

/// Gradient w.r.t. `w`:  dw = aᵀ @ dout, summed over the batch when `w` is shared (a Linear layer's
/// weight is used by every token). dw[kk, j] = Σ_{b,i} a[b,i,kk] · dout[b,i,j].
/// Parallel over rows kk of dw, so no two threads write the same memory.
pub fn matmul_grad_w(
    a: &[f32],
    dout: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    w_batched: bool,
) -> Vec<f32> {
    let w_batches = if w_batched { batch } else { 1 };
    let mut dw = vec![0.0f32; w_batches * k * n];
    // Transpose a once per weight matrix ([rows, k] -> [k, rows]) so the loop below reads a
    // contiguous column of `a` instead of striding by k on every element (the slow version).
    let rows_per = if w_batched { m } else { batch * m };
    let mut at = vec![0.0f32; a.len()];
    for wb in 0..w_batches {
        let src = &a[wb * rows_per * k..(wb + 1) * rows_per * k];
        let dst = &mut at[wb * rows_per * k..(wb + 1) * rows_per * k];
        for r in 0..rows_per {
            for kk in 0..k {
                dst[kk * rows_per + r] = src[r * k + kk];
            }
        }
    }
    let fill = |slot: usize, dw_row: &mut [f32]| {
        let wb = slot / k; // which weight matrix (0 when shared)
        let kk = slot % k;
        let col = &at[wb * rows_per * k + kk * rows_per..wb * rows_per * k + (kk + 1) * rows_per];
        for (i, &av) in col.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let r = wb * rows_per + i;
            let g = &dout[r * n..(r + 1) * n];
            for (d, &gv) in dw_row.iter_mut().zip(g) {
                *d += av * gv;
            }
        }
    };
    if batch * m * k * n >= PAR_THRESHOLD {
        dw.par_chunks_mut(n)
            .enumerate()
            .for_each(|(s, d)| fill(s, d));
    } else {
        dw.chunks_mut(n).enumerate().for_each(|(s, d)| fill(s, d));
    }
    dw
}

/// Apply `f(row_index, row)` to every `width`-long row, in parallel when the buffer is large.
pub fn for_rows(buf: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
    if buf.len() >= PAR_THRESHOLD {
        buf.par_chunks_mut(width)
            .enumerate()
            .for_each(|(r, row)| f(r, row));
    } else {
        buf.chunks_mut(width)
            .enumerate()
            .for_each(|(r, row)| f(r, row));
    }
}

/// Elementwise map, parallel when large.
pub fn map(src: &[f32], f: impl Fn(f32) -> f32 + Sync + Send) -> Vec<f32> {
    if src.len() >= PAR_THRESHOLD {
        src.par_iter().map(|&x| f(x)).collect()
    } else {
        src.iter().map(|&x| f(x)).collect()
    }
}

/// Row-major strides of a shape.
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Copy `src` (shape `shape`) into a new buffer laid out as `src.permute(perm)`.
/// out index (o_0..o_n) reads src at Σ o_d · stride_src[perm[d]].
pub fn permute(src: &[f32], shape: &[usize], perm: &[usize]) -> Vec<f32> {
    let nd = shape.len();
    let s_src = strides(shape);
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let src_stride_for_out: Vec<usize> = perm.iter().map(|&p| s_src[p]).collect();
    let total = src.len();
    let mut out = vec![0.0f32; total];
    if nd == 0 {
        out.copy_from_slice(src);
        return out;
    }
    // walk the output in order with an odometer over its indices
    let last = nd - 1;
    let inner = out_shape[last];
    let inner_stride = src_stride_for_out[last];
    let mut idx = vec![0usize; nd];
    let mut o = 0;
    while o < total {
        let base: usize = (0..last).map(|d| idx[d] * src_stride_for_out[d]).sum();
        for j in 0..inner {
            out[o + j] = src[base + j * inner_stride];
        }
        o += inner;
        // advance the odometer over dims 0..last
        let mut d = last;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Inverse permutation: inv[perm[i]] = i.
pub fn invert(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i;
    }
    inv
}
