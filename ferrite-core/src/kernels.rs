//! CPU kernels, parallel with rayon. These are the reference implementations every faster backend
//! is tested against. The matmuls share one packed, cache-blocked GEMM (`kernels/gemm.rs`) with a
//! micro-kernel chosen at run time: AVX2/FMA where the CPU has it, otherwise AVX or portable code
//! (those two compute identical bits). See [`fused_multiply_add`].

use rayon::prelude::*;

mod gemm;
mod qgemm;
use gemm::View;

use crate::quant::QMatrix;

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
    if c == 0 {
        return Vec::new(); // empty rows: nothing to normalise (and x, out are empty)
    }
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

/// RMSNorm of every `c`-long row of `x` into `out`: x / sqrt(mean(x²) + eps) · w (no mean
/// subtraction, no bias). Returns 1/rms per row. The exact arithmetic of `Tensor::rmsnorm`.
pub fn rmsnorm_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Vec<f32> {
    let c = w.len();
    if c == 0 {
        return Vec::new();
    }
    let rstd: Vec<f32> = x
        .chunks(c)
        .map(|xr| {
            let ms = xr.iter().map(|v| v * v).sum::<f32>() / c as f32;
            1.0 / (ms + eps).sqrt()
        })
        .collect();
    for_rows(out, c, |r, row| {
        let rs = rstd[r];
        let xr = &x[r * c..(r + 1) * c];
        for j in 0..c {
            row[j] = xr[j] * rs * w[j];
        }
    });
    rstd
}

/// SiLU (a.k.a. swish): x · sigmoid(x), the gate nonlinearity of SwiGLU.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// RoPE angle tables for positions `pos0 .. pos0 + t` and head size `d` (even): entry
/// `[p, i]` (i < d/2) holds cos/sin of `(pos0 + p) · base^(−2i/d)`. Computed in f64 and rounded
/// once, so the training op and the KV-cache decoder get bit-identical tables.
pub fn rope_tables(pos0: usize, t: usize, d: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(d.is_multiple_of(2), "RoPE needs an even head size, got {d}");
    let half = d / 2;
    let mut cos = Vec::with_capacity(t * half);
    let mut sin = Vec::with_capacity(t * half);
    for p in 0..t {
        for i in 0..half {
            let inv_freq = (base as f64).powf(-((2 * i) as f64) / d as f64);
            let angle = (pos0 + p) as f64 * inv_freq;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// Rotate one `d`-long head vector in place, rotate-half (GPT-NeoX / Llama) convention: the pair
/// `(x[i], x[i + d/2])` is rotated by the angle whose cos/sin are `cos[i]`, `sin[i]`.
/// `inverse` rotates by the negative angle (the backward pass: a rotation's transpose is its inverse).
#[inline]
pub fn rope_rotate(x: &mut [f32], cos: &[f32], sin: &[f32], inverse: bool) {
    let half = x.len() / 2;
    let (x1, x2) = x.split_at_mut(half);
    for i in 0..half {
        let (a, b) = (x1[i], x2[i]);
        let (c, s) = (cos[i], if inverse { -sin[i] } else { sin[i] });
        x1[i] = a * c - b * s;
        x2[i] = b * c + a * s;
    }
}

/// Whether the matmul kernels (and [`dot`], [`axpy`], [`dot_rows`]) fuse each multiply-add into
/// one FMA (one rounding) on this CPU: true on x86-64 with AVX and FMA, false elsewhere, where
/// each step is a separately rounded multiply then add. Fixed for the life of the process, so all
/// of a run's results are computed one way; results can differ in the last bits between CPUs
/// that differ here.
pub fn fused_multiply_add() -> bool {
    gemm::uses_fma()
}

/// Σ_i `a[i]` · `b[i]` accumulated from 0.0 in i order with the matmul kernels' per-step
/// arithmetic, so it is bit-identical to the matching element of a [`matmul`]. `a` and `b` must
/// have the same length.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: lengths differ");
    gemm::dot(a, b)
}

/// `y[j] ← y[j] + alpha · x[j]` with the matmul kernels' per-step arithmetic: applying it for
/// kk = 0, 1, … to a zeroed `y` with `alpha = a[i, kk]`, `x = w[kk, ..]` reproduces row i of
/// [`matmul`] bit for bit. `y` and `x` must have the same length.
pub fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
    assert_eq!(y.len(), x.len(), "axpy: lengths differ");
    gemm::axpy(y, alpha, x);
}

/// `out[r]` = [`dot`]`(x, rows[r·k .. (r+1)·k])` for every row r, k = `x.len()`: one row of
/// [`matmul_bt`] without packing `rows` (a decode step's output head), several dot products in
/// flight at once.
pub fn dot_rows(x: &[f32], rows: &[f32], out: &mut [f32]) {
    assert_eq!(
        rows.len(),
        x.len() * out.len(),
        "dot_rows: rows is not out.len() × x.len()"
    );
    gemm::dot_rows(x, rows, out);
}

/// `x · Wᵀ` for x `[m, w.cols()]` against a quantized weight matrix W `[rows, cols]`
/// (weight-only INT8 / INT4, see [`crate::quant`]): returns `[m, w.rows()]`.
///
/// Every output element is bit-identical to the same element of [`matmul`] on the dequantized
/// matrix ([`QMatrix::dequantize`], transposed to `[cols, rows]`): each weight is dequantized to
/// f32 (`code · scale`, one rounding) and the products are accumulated from 0.0 in column order
/// with this CPU's multiply-add ([`fused_multiply_add`]), whatever m, the thread count or the SIMD
/// path (AVX2/FMA, or portable code, chosen at run time). One row (`m = 1`) is a decode step.
pub fn qmatmul(x: &[f32], m: usize, w: &QMatrix) -> Vec<f32> {
    let mut out = vec![0.0f32; m * w.rows()];
    qgemm::qmatmul_with(qgemm::best_path(), x, m, w, &mut out);
    out
}

/// The code path [`qmatmul`] runs on this CPU: `"avx2-fma"`, `"fma-scalar"` (FMA without AVX2)
/// or `"portable"` (no FMA). All three give the bits of [`matmul`] on the dequantized weights
/// with this CPU's multiply-add; only speed differs. For logs.
pub fn qmatmul_path() -> &'static str {
    match qgemm::best_path() {
        qgemm::Path::Avx2 => "avx2-fma",
        qgemm::Path::FusedScalar => "fma-scalar",
        qgemm::Path::Portable => "portable",
    }
}

/// `out[b] = a[b] @ w[b or shared]`: a is [batch, m, k], w is [batch?, k, n], out is [batch, m, n].
///
/// Every output element is Σ_kk `a[i,kk]` · `w[kk,j]` accumulated from 0.0 in kk order, one
/// multiply-add per step (fused or not, see [`fused_multiply_add`]), whatever the shapes and
/// thread count (see the private `gemm` module): the KV-cache decoder relies on that to match a
/// full forward pass bit for bit. A shared `w` makes the whole batch one [batch·m, k] @ [k, n]
/// product. A batched `w` runs one product per batch, in parallel
/// over the batch when there are at least as many batches as threads.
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
    if out.is_empty() || k == 0 {
        // batch, m or n is 0: nothing to compute; k == 0: an empty sum, all zeros
        return out;
    }
    if !w_batched {
        let par = work(batch, m, k, n) >= PAR_THRESHOLD;
        gemm::gemm(
            batch * m,
            k,
            n,
            View::row_major(a, k),
            View::row_major(w, n),
            &mut out,
            par,
        );
        return out;
    }
    per_batch(&mut out, m * n, batch, m, k, n, |bi, ob, par| {
        let ab = &a[bi * m * k..(bi + 1) * m * k];
        let wb = &w[bi * k * n..(bi + 1) * k * n];
        gemm::gemm(
            m,
            k,
            n,
            View::row_major(ab, k),
            View::row_major(wb, n),
            ob,
            par,
        );
    });
    out
}

/// Run `f(batch_index, out_chunk, parallel_inside)` for every `chunk`-long slice of `out`: in
/// parallel over the batch when there are at least as many batches as threads (each product
/// serial), otherwise one batch at a time with each product parallel. `m, k, n` size the work.
fn per_batch(
    out: &mut [f32],
    chunk: usize,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    f: impl Fn(usize, &mut [f32], bool) + Sync + Send,
) {
    let big = work(batch, m, k, n) >= PAR_THRESHOLD;
    if big && batch >= rayon::current_num_threads() {
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(bi, ob)| f(bi, ob, false));
    } else {
        out.chunks_mut(chunk)
            .enumerate()
            .for_each(|(bi, ob)| f(bi, ob, big));
    }
}

/// Gradient w.r.t. `a` of out = a @ w:  da = dout @ wᵀ.
/// da[i, kk] = Σ_j dout[i, j] · w[kk, j], summed in j order from 0.0.
///
/// The GEMM reads `w` transposed in place (as a strided view), so no transposed copy is made.
pub fn matmul_grad_a(
    dout: &[f32],
    w: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    w_batched: bool,
) -> Vec<f32> {
    let mut da = vec![0.0f32; batch * m * k];
    if da.is_empty() || n == 0 {
        return da;
    }
    // wᵀ is [n, k]: element (j, kk) is w[kk·n + j]
    if !w_batched {
        let par = work(batch, m, k, n) >= PAR_THRESHOLD;
        gemm::gemm(
            batch * m,
            n,
            k,
            View::row_major(dout, n),
            View::transposed(w, n),
            &mut da,
            par,
        );
        return da;
    }
    per_batch(&mut da, m * k, batch, m, k, n, |bi, db, par| {
        let gb = &dout[bi * m * n..(bi + 1) * m * n];
        let wb = &w[bi * k * n..(bi + 1) * k * n];
        gemm::gemm(
            m,
            n,
            k,
            View::row_major(gb, n),
            View::transposed(wb, n),
            db,
            par,
        );
    });
    da
}

/// Gradient w.r.t. `w`:  dw = aᵀ @ dout, summed over the batch when `w` is shared (a Linear layer's
/// weight is used by every token). dw[kk, j] = Σ_{b,i} `a[b,i,kk]` · `dout[b,i,j]`, summed in
/// (b, i) order from 0.0. `a` is read transposed in place.
///
/// Every term is computed, including those with a zero activation: IEEE (and PyTorch) give
/// 0 · NaN = NaN and 0 · inf = NaN, so a non-finite upstream gradient must reach dw even where
/// the activation is exactly 0. (An earlier `if av == 0.0 { continue }` shortcut hid such NaNs.)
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
    if dw.is_empty() {
        return dw; // k or n (or a batched w's batch) is 0
    }
    let rows = if w_batched { m } else { batch * m }; // the reduction length per weight matrix
    if rows == 0 {
        return dw;
    }
    // aᵀ is [k, rows]: element (kk, r) is a[r·k + kk]
    if !w_batched {
        let par = work(batch, m, k, n) >= PAR_THRESHOLD;
        gemm::gemm(
            k,
            rows,
            n,
            View::transposed(a, k),
            View::row_major(dout, n),
            &mut dw,
            par,
        );
        return dw;
    }
    per_batch(&mut dw, k * n, batch, m, k, n, |bi, dwb, par| {
        let ab = &a[bi * m * k..(bi + 1) * m * k];
        let gb = &dout[bi * m * n..(bi + 1) * m * n];
        gemm::gemm(
            k,
            m,
            n,
            View::transposed(ab, k),
            View::row_major(gb, n),
            dwb,
            par,
        );
    });
    dw
}

/// `out = a @ wᵀ` for `a` `[m, k]` and `w` `[n, k]`, without ever materialising `wᵀ`. This is the
/// tied LM head (`x @ wteᵀ`), where `wᵀ` would be a full copy of the embedding table.
///
/// Every output is Σ_kk `a[i,kk]` · `w[j,kk]` accumulated from 0.0 in kk order, which is exactly what
/// [`matmul`] computes for `matmul(a, wᵀ)`: the two are bit-identical. The GEMM packs `w`'s rows
/// directly into its column panels.
pub fn matmul_bt(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if out.is_empty() || k == 0 {
        return out; // nothing to compute, or an empty sum (all zeros)
    }
    let av = View::row_major(a, k);
    // wᵀ is [k, n]: element (kk, j) is w[j·k + kk]
    let wt = View::transposed(w, k);
    gemm::gemm(m, k, n, av, wt, &mut out, work(1, m, k, n) >= PAR_THRESHOLD);
    out
}

/// Gradient w.r.t. `w` of `out = a @ wᵀ` ([`matmul_bt`]): `dw = doutᵀ @ a`, shape `[n, k]`,
/// `dw[j, kk]` = Σ_r `dout[r, j]` · `a[r, kk]` summed in r order from 0.0. That is the same sum, in
/// the same order, as `matmul_grad_w(a, dout)` (which gives `d(wᵀ)`) followed by a transpose, so
/// the result is bit-identical to the old transpose-based head, with neither transposed copy.
pub fn matmul_bt_grad_w(a: &[f32], dout: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dw = vec![0.0f32; n * k];
    if dw.is_empty() || m == 0 {
        return dw;
    }
    // doutᵀ is [n, m]: element (j, r) is dout[r·n + j]
    let gt = View::transposed(dout, n);
    let av = View::row_major(a, k);
    gemm::gemm(n, m, k, gt, av, &mut dw, work(1, m, k, n) >= PAR_THRESHOLD);
    dw
}

/// Multiply-adds of a [batch, m, k] @ [k, n] product, saturating: it is only compared with
/// `PAR_THRESHOLD`, and must not wrap to a small number for huge shapes.
fn work(batch: usize, m: usize, k: usize, n: usize) -> usize {
    batch.saturating_mul(m).saturating_mul(k).saturating_mul(n)
}

/// Apply `f(row_index, row)` to every `width`-long row, in parallel when the buffer is large.
/// An empty buffer (including any buffer with `width == 0`) calls `f` zero times.
pub fn for_rows(buf: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
    if buf.is_empty() || width == 0 {
        assert!(
            buf.is_empty(),
            "for_rows: width 0 with {} elements",
            buf.len()
        );
        return;
    }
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
/// out index (o_0..o_n) reads src at Σ o_d · `stride_src[perm[d]]`.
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

/// Inverse permutation: `inv[perm[i]] = i`.
pub fn invert(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i;
    }
    inv
}
