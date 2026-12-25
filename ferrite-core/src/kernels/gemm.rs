//! The one f32 matrix-multiply engine behind every matmul kernel in [`super`]: `C += A · B` for
//! strided views of A and B (so transposed operands are read in place) into a row-major C.
//!
//! # Numerics: why every caller gets bit-identical results
//!
//! Each output element is computed as `c ← madd(c, a[i,p], b[p,j])` for p = 0, 1, …, k−1 in that
//! order, starting from whatever `c` holds (the callers pass zeros). `madd` is one fused
//! multiply-add (`fma(a, b, c)`, one rounding) on x86-64 CPUs with AVX and FMA, and a separately
//! rounded multiply then add everywhere else ([`uses_fma`] decides, once per process, from the
//! hardware). Blocking, packing, threads and SIMD width only decide *which* elements are computed
//! together, never the sequence of operations applied to one element:
//!
//! - k is split into KC-long blocks in increasing order and the running value of each element is
//!   stored to C and reloaded between blocks; storing an f32 and loading it back is exact;
//! - an edge tile (fewer than MR rows or NR columns left) runs the same micro-kernel on a
//!   zero-padded copy of A, B and its C tile, and only the valid part is written back;
//! - without FMA, the AVX micro-kernel (`vmulps` then `vaddps`) and the portable one
//!   (`acc += a * b`) perform the same two IEEE operations per step.
//!
//! So an element's value depends only on its row of A, its column of B and k, not on m, on where
//! the row sits in a block or on the thread count. [`dot`], [`axpy`] and [`dot_rows`] apply the
//! same `madd` in the same order, for the KV-cache decoder in ferrite-nn, so cached and uncached
//! logits stay bit-identical.
//!
//! # Structure (Goto / BLIS)
//!
//! For each NC-wide column panel and each KC-deep slice of k: B's panel is packed into NR-wide
//! slivers (shared by all threads), then tasks of (MC rows × a range of slivers) each pack their
//! MC×KC block of A into MR-tall slivers and run the MR×NR register-tile micro-kernel over it.
//! The B sliver (KC·NR floats, 16 KB) stays in L1 while the A block (MC·KC, 72 KB) streams from L2.

// The kernels below index fixed-size tiles with loop counters; iterator chains would obscure them.
#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;

use rayon::prelude::*;

thread_local! {
    /// Each thread's packed block of A (MC·KC floats), reused by every task the thread runs, so
    /// a product allocates only its packed B panel.
    static APACK: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Rows of the register tile.
const MR: usize = 6;
/// Columns of the register tile (two 8-lane AVX vectors).
const NR: usize = 16;
/// Depth of one k block: one packed B sliver is KC·NR floats.
const KC: usize = 256;
/// Rows of A packed per task (a multiple of MR).
const MC: usize = 72;
/// Columns of B packed per panel (a multiple of NR).
const NC: usize = 4096;

/// A read-only strided matrix view: element (i, j) is `data[i * rs + j * cs]`.
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    pub data: &'a [f32],
    pub rs: usize,
    pub cs: usize,
}

impl<'a> View<'a> {
    /// A row-major matrix with `cols` columns: (i, j) is `data[i · cols + j]`.
    pub fn row_major(data: &'a [f32], cols: usize) -> View<'a> {
        View {
            data,
            rs: cols,
            cs: 1,
        }
    }

    /// The transpose of a row-major matrix with `cols` columns: (i, j) is `data[j · cols + i]`.
    pub fn transposed(data: &'a [f32], cols: usize) -> View<'a> {
        View {
            data,
            rs: 1,
            cs: cols,
        }
    }

    #[inline(always)]
    fn at(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.rs + j * self.cs]
    }
}

/// Micro-kernel: `C[0..MR, 0..NR] += Apanel · Bpanel` over `kc` steps, where `a` is an MR-tall
/// packed sliver (`kc · MR` floats, column by column), `b` an NR-wide packed sliver (`kc · NR`
/// floats, row by row) and `c` points at an MR×NR tile with row stride `ldc`.
///
/// # Safety
/// `a` must be valid for `kc · MR` reads, `b` for `kc · NR` reads, and `c` for reads and writes
/// of `c[i · ldc + j]` for all i < MR, j < NR, with no other thread accessing that tile.
type Kernel = unsafe fn(usize, *const f32, *const f32, *mut f32, usize);

/// The portable micro-kernel. Any CPU; LLVM vectorises the NR-wide rows with whatever SIMD the
/// target has. Same operations per element as the AVX kernel.
///
/// # Safety
/// See [`Kernel`].
unsafe fn kernel_portable(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize) {
    // SAFETY: the caller guarantees these extents (see `Kernel`); the slices cover exactly them.
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts(a, kc * MR),
            std::slice::from_raw_parts(b, kc * NR),
        )
    };
    let mut acc = [[0.0f32; NR]; MR];
    for i in 0..MR {
        for j in 0..NR {
            // SAFETY: i < MR, j < NR: inside the tile the caller guarantees
            acc[i][j] = unsafe { *c.add(i * ldc + j) };
        }
    }
    for (ap, bp) in a.as_chunks::<MR>().0.iter().zip(b.as_chunks::<NR>().0) {
        for i in 0..MR {
            let av = ap[i];
            for j in 0..NR {
                acc[i][j] += av * bp[j];
            }
        }
    }
    for i in 0..MR {
        for j in 0..NR {
            // SAFETY: as above
            unsafe { *c.add(i * ldc + j) = acc[i][j] };
        }
    }
}

/// The body of the AVX micro-kernels: a 6×16 tile in twelve 8-lane accumulators, per step two
/// loads of B, six broadcasts of A and one multiply-add (`$madd`) per accumulator.
#[cfg(target_arch = "x86_64")]
macro_rules! avx_tile {
    ($kc:ident, $a:ident, $b:ident, $c:ident, $ldc:ident, $madd:ident) => {{
        use std::arch::x86_64::*;
        let r = |i: usize| $c.add(i * $ldc);
        let (mut c00, mut c01) = (_mm256_loadu_ps(r(0)), _mm256_loadu_ps(r(0).add(8)));
        let (mut c10, mut c11) = (_mm256_loadu_ps(r(1)), _mm256_loadu_ps(r(1).add(8)));
        let (mut c20, mut c21) = (_mm256_loadu_ps(r(2)), _mm256_loadu_ps(r(2).add(8)));
        let (mut c30, mut c31) = (_mm256_loadu_ps(r(3)), _mm256_loadu_ps(r(3).add(8)));
        let (mut c40, mut c41) = (_mm256_loadu_ps(r(4)), _mm256_loadu_ps(r(4).add(8)));
        let (mut c50, mut c51) = (_mm256_loadu_ps(r(5)), _mm256_loadu_ps(r(5).add(8)));
        for p in 0..$kc {
            let bp = $b.add(p * NR);
            let (b0, b1) = (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8)));
            let ap = $a.add(p * MR);
            let x = _mm256_broadcast_ss(&*ap);
            $madd!(c00, x, b0);
            $madd!(c01, x, b1);
            let x = _mm256_broadcast_ss(&*ap.add(1));
            $madd!(c10, x, b0);
            $madd!(c11, x, b1);
            let x = _mm256_broadcast_ss(&*ap.add(2));
            $madd!(c20, x, b0);
            $madd!(c21, x, b1);
            let x = _mm256_broadcast_ss(&*ap.add(3));
            $madd!(c30, x, b0);
            $madd!(c31, x, b1);
            let x = _mm256_broadcast_ss(&*ap.add(4));
            $madd!(c40, x, b0);
            $madd!(c41, x, b1);
            let x = _mm256_broadcast_ss(&*ap.add(5));
            $madd!(c50, x, b0);
            $madd!(c51, x, b1);
        }
        _mm256_storeu_ps(r(0), c00);
        _mm256_storeu_ps(r(0).add(8), c01);
        _mm256_storeu_ps(r(1), c10);
        _mm256_storeu_ps(r(1).add(8), c11);
        _mm256_storeu_ps(r(2), c20);
        _mm256_storeu_ps(r(2).add(8), c21);
        _mm256_storeu_ps(r(3), c30);
        _mm256_storeu_ps(r(3).add(8), c31);
        _mm256_storeu_ps(r(4), c40);
        _mm256_storeu_ps(r(4).add(8), c41);
        _mm256_storeu_ps(r(5), c50);
        _mm256_storeu_ps(r(5).add(8), c51);
    }};
}

/// `acc ← acc + x·y` lane by lane, multiply and add rounded separately.
#[cfg(target_arch = "x86_64")]
macro_rules! mul_then_add {
    ($acc:ident, $x:ident, $y:ident) => {
        $acc = _mm256_add_ps($acc, _mm256_mul_ps($x, $y))
    };
}

/// `acc ← fma(x, y, acc)` lane by lane: one rounding.
#[cfg(target_arch = "x86_64")]
macro_rules! fused {
    ($acc:ident, $x:ident, $y:ident) => {
        $acc = _mm256_fmadd_ps($x, $y, $acc)
    };
}

/// The AVX micro-kernel without FMA: `vmulps` + `vaddps`, the arithmetic of [`kernel_portable`].
///
/// # Safety
/// See [`Kernel`]; additionally the CPU must support AVX (checked by [`select_kernel`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn kernel_avx(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize) {
    // SAFETY: every pointer offset stays inside the extents the caller guarantees (`Kernel`):
    // C rows i < 6 at columns 0..16, A at p·6 + i < kc·6, B at p·16 + 0..16 < kc·16.
    unsafe { avx_tile!(kc, a, b, c, ldc, mul_then_add) }
}

/// The AVX2/FMA micro-kernel: one `vfmadd` per accumulator and step (one rounding per step).
///
/// # Safety
/// See [`Kernel`]; additionally the CPU must support AVX and FMA (checked by [`uses_fma`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn kernel_fma(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize) {
    // SAFETY: as in `kernel_avx`
    unsafe { avx_tile!(kc, a, b, c, ldc, fused) }
}

/// Whether this CPU runs the fused micro-kernel (x86-64 with AVX and FMA). Decided once per
/// process by the hardware, so every product in a run uses the same per-step arithmetic.
pub(super) fn uses_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The micro-kernel for this CPU: FMA when [`uses_fma`], else AVX, else portable (the last two
/// give identical results).
fn select_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if uses_fma() {
            return kernel_fma;
        }
        if std::is_x86_feature_detected!("avx") {
            return kernel_avx;
        }
    }
    kernel_portable
}

/// `acc + a·b`, rounded twice (the non-FMA arithmetic).
#[inline(always)]
fn sep(acc: f32, a: f32, b: f32) -> f32 {
    acc + a * b
}

/// `fma(a, b, acc)`, rounded once. Only called from FMA-enabled functions, where it is one
/// instruction (elsewhere `mul_add` would be a slow library call).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fused_scalar(acc: f32, a: f32, b: f32) -> f32 {
    a.mul_add(b, acc)
}

#[inline(always)]
fn dot_body(a: &[f32], b: &[f32], madd: impl Fn(f32, f32, f32) -> f32) -> f32 {
    a.iter().zip(b).fold(0.0f32, |s, (&x, &y)| madd(s, x, y))
}

#[inline(always)]
fn axpy_body(y: &mut [f32], alpha: f32, x: &[f32], madd: impl Fn(f32, f32, f32) -> f32) {
    for (yv, &xv) in y.iter_mut().zip(x) {
        *yv = madd(*yv, alpha, xv);
    }
}

#[inline(always)]
fn dot_rows_body(x: &[f32], rows: &[f32], out: &mut [f32], madd: impl Fn(f32, f32, f32) -> f32) {
    const R: usize = 8; // independent chains in flight (one dot product is latency-bound)
    let k = x.len();
    let (full, rest) = out.as_chunks_mut::<R>();
    let done = full.len() * R;
    for (blk, ob) in full.iter_mut().enumerate() {
        let w = &rows[blk * R * k..(blk + 1) * R * k];
        let wr: [&[f32]; R] = std::array::from_fn(|r| &w[r * k..(r + 1) * k]);
        let mut s = [0.0f32; R];
        for (cc, &a) in x.iter().enumerate() {
            for r in 0..R {
                s[r] = madd(s[r], a, wr[r][cc]);
            }
        }
        *ob = s;
    }
    for (r, o) in rest.iter_mut().enumerate() {
        let row = &rows[(done + r) * k..(done + r + 1) * k];
        *o = dot_body(x, row, &madd);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn dot_fma(a: &[f32], b: &[f32]) -> f32 {
    dot_body(a, b, fused_scalar)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn axpy_fma(y: &mut [f32], alpha: f32, x: &[f32]) {
    axpy_body(y, alpha, x, fused_scalar)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn dot_rows_fma(x: &[f32], rows: &[f32], out: &mut [f32]) {
    dot_rows_body(x, rows, out, fused_scalar)
}

/// Σ a[i]·b[i] from 0.0 in order, each step the GEMM's multiply-add.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if uses_fma() {
            // SAFETY: the CPU supports AVX and FMA (just checked)
            return unsafe { dot_fma(a, b) };
        }
    }
    dot_body(a, b, sep)
}

/// y[j] ← y[j] + alpha·x[j], each the GEMM's multiply-add.
pub(super) fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if uses_fma() {
            // SAFETY: the CPU supports AVX and FMA (just checked)
            return unsafe { axpy_fma(y, alpha, x) };
        }
    }
    axpy_body(y, alpha, x, sep)
}

/// out[r] = dot(x, rows[r·k .. (r+1)·k]) with k = x.len(), several rows at a time.
pub(super) fn dot_rows(x: &[f32], rows: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if uses_fma() {
            // SAFETY: the CPU supports AVX and FMA (just checked)
            return unsafe { dot_rows_fma(x, rows, out) };
        }
    }
    dot_rows_body(x, rows, out, sep)
}

/// Pack rows `i0 .. i0 + mc` and columns `p0 .. p0 + kc` of `a` into MR-tall slivers:
/// `out[s·kc·MR + p·MR + ii] = a[i0 + s·MR + ii, p0 + p]`, zero past row `i0 + mc`.
fn pack_a(a: View, i0: usize, mc: usize, p0: usize, kc: usize, out: &mut [f32]) {
    for (s, sliver) in out[..mc.div_ceil(MR) * kc * MR]
        .chunks_exact_mut(kc * MR)
        .enumerate()
    {
        let rows = MR.min(mc - s * MR);
        let r0 = i0 + s * MR;
        if a.cs == 1 {
            // row-major A: read each row contiguously
            for ii in 0..rows {
                let row = &a.data[(r0 + ii) * a.rs + p0..(r0 + ii) * a.rs + p0 + kc];
                for (p, &v) in row.iter().enumerate() {
                    sliver[p * MR + ii] = v;
                }
            }
        } else {
            for p in 0..kc {
                for ii in 0..rows {
                    sliver[p * MR + ii] = a.at(r0 + ii, p0 + p);
                }
            }
        }
        if rows < MR {
            for p in 0..kc {
                sliver[p * MR + rows..(p + 1) * MR].fill(0.0);
            }
        }
    }
}

/// Pack rows `p0 .. p0 + kc` and columns `j0 .. j0 + nc` of `b` into NR-wide slivers:
/// `out[s·kc·NR + p·NR + jj] = b[p0 + p, j0 + s·NR + jj]`, zero past column `j0 + nc`.
fn pack_b(b: View, p0: usize, kc: usize, j0: usize, nc: usize, out: &mut [f32], par: bool) {
    let sliver = |(s, sl): (usize, &mut [f32])| {
        let cols = NR.min(nc - s * NR);
        let c0 = j0 + s * NR;
        if b.cs == 1 {
            // row-major B: each sliver row is a contiguous run
            for p in 0..kc {
                let src = &b.data[(p0 + p) * b.rs + c0..(p0 + p) * b.rs + c0 + cols];
                sl[p * NR..p * NR + cols].copy_from_slice(src);
            }
        } else if b.rs == 1 {
            // transposed B (columns contiguous): read each column contiguously
            for jj in 0..cols {
                let col = &b.data[(c0 + jj) * b.cs + p0..(c0 + jj) * b.cs + p0 + kc];
                for (p, &v) in col.iter().enumerate() {
                    sl[p * NR + jj] = v;
                }
            }
        } else {
            for p in 0..kc {
                for jj in 0..cols {
                    sl[p * NR + jj] = b.at(p0 + p, c0 + jj);
                }
            }
        }
        if cols < NR {
            for p in 0..kc {
                sl[p * NR + cols..(p + 1) * NR].fill(0.0);
            }
        }
    };
    let out = &mut out[..nc.div_ceil(NR) * kc * NR];
    if par {
        out.par_chunks_mut(kc * NR).enumerate().for_each(sliver);
    } else {
        out.chunks_mut(kc * NR).enumerate().for_each(sliver);
    }
}

/// C's base pointer, shared by the tasks of one k block.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: the tasks that share it write pairwise disjoint tiles of C (distinct row blocks or
// distinct column slivers), and C outlives the parallel region (`gemm` borrows it mutably).
unsafe impl Send for OutPtr {}
// SAFETY: as above
unsafe impl Sync for OutPtr {}
impl OutPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// `c += a · b` for `a` an m×k view, `b` a k×n view and `c` row-major m×n (`c.len() == m·n`),
/// each element accumulated as described in the module docs. Runs on the rayon pool when
/// `parallel` (callers pass it for large products); the result does not depend on it.
pub(super) fn gemm(m: usize, k: usize, n: usize, a: View, b: View, c: &mut [f32], parallel: bool) {
    gemm_with(select_kernel(), m, k, n, a, b, c, parallel);
}

#[allow(clippy::too_many_arguments)] // `gemm` plus the micro-kernel choice (tests force one)
fn gemm_with(
    kern: Kernel,
    m: usize,
    k: usize,
    n: usize,
    a: View,
    b: View,
    c: &mut [f32],
    parallel: bool,
) {
    assert_eq!(c.len(), m * n, "gemm: output is not m·n");
    if m == 0 || n == 0 || k == 0 {
        return; // nothing to add
    }
    // bounds of the views (the packers index them; checked once here for a clear message)
    let last = |v: View, r: usize, cl: usize| (r - 1) * v.rs + (cl - 1) * v.cs;
    assert!(last(a, m, k) < a.data.len(), "gemm: A view out of bounds");
    assert!(last(b, k, n) < b.data.len(), "gemm: B view out of bounds");
    let threads = if parallel {
        rayon::current_num_threads()
    } else {
        1
    };
    let par = threads > 1;
    let ldc = n;
    let out = OutPtr(c.as_mut_ptr());
    let mut bpack = vec![0.0f32; KC.min(k) * NC.min(n).next_multiple_of(NR)];

    for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        let slivers = nc.div_ceil(NR);
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            pack_b(b, pc, kc, jc, nc, &mut bpack, par);
            let bpack = &bpack[..];
            let row_blocks = m.div_ceil(MC);
            // enough tasks (≈ 8 per thread) to balance the load; split the panel's columns too
            // when there are few row blocks
            let col_parts = (8 * threads).div_ceil(row_blocks).clamp(1, slivers);
            let per_part = slivers.div_ceil(col_parts);
            let col_parts = slivers.div_ceil(per_part);
            let task = |t: usize, apack: &mut [f32]| {
                let (rb, cp) = (t / col_parts, t % col_parts);
                let i0 = rb * MC;
                let mc = MC.min(m - i0);
                pack_a(a, i0, mc, pc, kc, apack);
                for s in cp * per_part..slivers.min((cp + 1) * per_part) {
                    let j = jc + s * NR;
                    let nr = NR.min(n - j);
                    let bs = &bpack[s * kc * NR..(s + 1) * kc * NR];
                    for (si, as_) in apack[..mc.div_ceil(MR) * kc * MR]
                        .chunks_exact(kc * MR)
                        .enumerate()
                    {
                        let i = i0 + si * MR;
                        let mr = MR.min(m - i);
                        let cbase = out.get();
                        if mr == MR && nr == NR {
                            // SAFETY: rows i..i+MR < m and columns j..j+NR <= n are inside C
                            // (len m·n, stride n); `as_`/`bs` hold kc·MR / kc·NR floats; this
                            // task is the only writer of the tile (OutPtr).
                            unsafe {
                                kern(kc, as_.as_ptr(), bs.as_ptr(), cbase.add(i * ldc + j), ldc)
                            };
                        } else {
                            // edge tile: the same kernel on a padded copy of the C tile
                            let mut tile = [0.0f32; MR * NR];
                            for ii in 0..mr {
                                for jj in 0..nr {
                                    // SAFETY: (i+ii, j+jj) is inside C, owned by this task
                                    tile[ii * NR + jj] =
                                        unsafe { *cbase.add((i + ii) * ldc + j + jj) };
                                }
                            }
                            // SAFETY: `tile` is MR×NR with stride NR; panels as above
                            unsafe { kern(kc, as_.as_ptr(), bs.as_ptr(), tile.as_mut_ptr(), NR) };
                            for ii in 0..mr {
                                for jj in 0..nr {
                                    // SAFETY: as above
                                    unsafe {
                                        *cbase.add((i + ii) * ldc + j + jj) = tile[ii * NR + jj]
                                    };
                                }
                            }
                        }
                    }
                }
            };
            let tasks = row_blocks * col_parts;
            // a task makes no rayon calls, so the thread-local buffer is never borrowed twice;
            // `try_borrow_mut` keeps that a performance assumption, not a correctness one
            let run = |t: usize| {
                APACK.with(|cell| match cell.try_borrow_mut() {
                    Ok(mut ap) => {
                        if ap.len() < MC * KC {
                            ap.resize(MC * KC, 0.0);
                        }
                        task(t, &mut ap)
                    }
                    Err(_) => task(t, &mut vec![0.0f32; MC * KC]),
                })
            };
            if par {
                (0..tasks).into_par_iter().for_each(run);
            } else {
                (0..tasks).for_each(run);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    /// The defining loop: each element summed from 0.0 in k order, each step fused (`mul_add`,
    /// a correctly rounded library call here) or multiply then add.
    fn naive(m: usize, k: usize, n: usize, a: View, b: View, fused: bool) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s = if fused {
                        a.at(i, p).mul_add(b.at(p, j), s)
                    } else {
                        s + a.at(i, p) * b.at(p, j)
                    };
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn every_kernel_and_layout_matches_the_naive_loop_bit_for_bit() {
        let shapes = [
            (1, 1, 1),
            (1, 7, 17),
            (7, 1, 5),
            (6, 256, 16),
            (13, 300, 33),
            (65, 17, 257),
            (97, 513, 40),
            (3, 20, 4100), // more than one NC panel
        ];
        for &(m, k, n) in &shapes {
            let ad = data(m * k, 1);
            let bd = data(k * n, 2);
            // row-major and transposed storage of both operands
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                let a = if ta {
                    View {
                        data: &ad,
                        rs: 1,
                        cs: m,
                    }
                } else {
                    View {
                        data: &ad,
                        rs: k,
                        cs: 1,
                    }
                };
                let b = if tb {
                    View {
                        data: &bd,
                        rs: 1,
                        cs: k,
                    }
                } else {
                    View {
                        data: &bd,
                        rs: n,
                        cs: 1,
                    }
                };
                let sep = bits(&naive(m, k, n, a, b, false));
                #[allow(unused_mut)] // only x86_64 adds the AVX kernels
                let mut kernels: Vec<(&str, Kernel, bool)> =
                    vec![("portable", kernel_portable, false)];
                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("avx") {
                        kernels.push(("avx", kernel_avx as Kernel, false));
                    }
                    if uses_fma() {
                        kernels.push(("fma", kernel_fma as Kernel, true));
                    }
                }
                for (name, kern, fused) in kernels {
                    let want = if fused {
                        bits(&naive(m, k, n, a, b, true))
                    } else {
                        sep.clone()
                    };
                    for par in [false, true] {
                        let mut c = vec![0.0f32; m * n];
                        gemm_with(kern, m, k, n, a, b, &mut c, par);
                        assert_eq!(
                            bits(&c),
                            want,
                            "{name} par={par} {m}x{k}x{n} ta={ta} tb={tb}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn accumulates_into_c_and_handles_empty_shapes() {
        let mut c = vec![1.5f32; 4];
        let a = [2.0f32, 3.0];
        let b = [1.0f32, 10.0, 100.0, 1000.0]; // [2, 2]
        gemm(
            2,
            1,
            2,
            View {
                data: &a,
                rs: 1,
                cs: 1,
            },
            View {
                data: &b,
                rs: 2,
                cs: 1,
            },
            &mut c,
            false,
        );
        assert_eq!(c, [3.5, 21.5, 4.5, 31.5]);
        let mut e: Vec<f32> = Vec::new();
        gemm(
            0,
            3,
            4,
            View {
                data: &[],
                rs: 3,
                cs: 1,
            },
            View {
                data: &[0.0; 12],
                rs: 4,
                cs: 1,
            },
            &mut e,
            true,
        );
        let mut z = vec![0.0f32; 6];
        gemm(
            2,
            0,
            3,
            View {
                data: &[],
                rs: 0,
                cs: 1,
            },
            View {
                data: &[],
                rs: 3,
                cs: 1,
            },
            &mut z,
            true,
        );
        assert_eq!(z, [0.0; 6]);
    }

    #[test]
    fn dot_axpy_and_dot_rows_match_the_gemm() {
        let (k, n) = (77, 21);
        let x = data(k, 5);
        let w = data(k * n, 6); // [k, n]
        let wt: Vec<f32> = (0..n * k).map(|i| w[(i % k) * n + i / k]).collect(); // [n, k]
        let mut c = vec![0.0f32; n];
        gemm(
            1,
            k,
            n,
            View::row_major(&x, k),
            View::row_major(&w, n),
            &mut c,
            false,
        );
        let mut rows = vec![0.0f32; n];
        dot_rows(&x, &wt, &mut rows);
        let mut y = vec![0.0f32; n];
        for (kk, &xv) in x.iter().enumerate() {
            axpy(&mut y, xv, &w[kk * n..(kk + 1) * n]);
        }
        for j in 0..n {
            assert_eq!(
                dot(&x, &wt[j * k..(j + 1) * k]).to_bits(),
                c[j].to_bits(),
                "dot {j}"
            );
            assert_eq!(rows[j].to_bits(), c[j].to_bits(), "dot_rows {j}");
            assert_eq!(y[j].to_bits(), c[j].to_bits(), "axpy {j}");
        }
    }
}
