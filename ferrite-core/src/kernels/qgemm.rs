//! `x · Wᵀ` against a quantized weight matrix ([`QMatrix`]): the decode-step matrix-vector product
//! and small-batch (prefill) products of weight-only INT8 / INT4 inference.
//!
//! # Numerics
//!
//! Every output element is `acc ← madd(acc, x[i, c], q[j, c] · s[j, c / G])` for c = 0, 1, …,
//! cols − 1 in that order, starting from 0.0, where the weight `q · s` is one rounded f32 multiply
//! and `madd` is the f32 GEMM's multiply-add (one FMA where [`super::fused_multiply_add`], else a
//! multiply then an add). That is the sequence `kernels::matmul` applies to the dequantized
//! matrix ([`QMatrix::dequantize`]), so the results are bit-identical to it, on every path below,
//! for any number of rows, any row position in a tile and any thread count.
//!
//! # Paths (chosen at run time)
//!
//! - **AVX2 + FMA**: a tile of up to 4 rows of x by one 16-row panel of W in eight 8-lane
//!   accumulators. Per input column: one load of the panel's 16 codes (16 bytes INT8, 8 bytes
//!   INT4), widened to i32, converted to f32 and multiplied by the group's 16 scales (loaded once
//!   per group), then one broadcast of x and two FMAs per row.
//! - **FMA without AVX2** (rare): the portable loop with a fused scalar multiply-add.
//! - **No FMA**: the portable loop with a separate multiply and add, matching the GEMM's AVX and
//!   portable kernels on such machines.
//!
//! Work is split over groups of panels (output columns); each task writes a disjoint block of a
//! column-major buffer that is transposed into the row-major result at the end (no copy for a
//! single row).

// The tile loops index fixed-size arrays with loop counters; iterator chains would obscure them.
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

use crate::quant::{Bits, PANEL, QMatrix};

/// Rows of x per tile.
const MR: usize = 4;
/// Multiply-adds below which a product runs on the calling thread.
const PAR_MACS: usize = 1 << 18;

/// One tile's results: `[row][lane]`.
type Tile = [[f32; PANEL]; MR];

/// `acc + a·b`, rounded twice (the non-FMA arithmetic of the f32 GEMM).
#[inline(always)]
fn sep(acc: f32, a: f32, b: f32) -> f32 {
    acc + a * b
}

/// `fma(a, b, acc)`, rounded once. Only called from FMA-enabled functions.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fused_scalar(acc: f32, a: f32, b: f32) -> f32 {
    a.mul_add(b, acc)
}

/// The portable tile: rows `x` (`r` rows of `w.cols`, r ≤ MR) by panel `p`.
#[inline(always)]
fn tile_portable(
    x: &[f32],
    r: usize,
    w: &QMatrix,
    p: usize,
    madd: impl Fn(f32, f32, f32) -> f32,
) -> Tile {
    let (k, gs, groups) = (w.cols, w.format.group_size, w.groups);
    let scales = &w.scales[p * groups * PANEL..(p + 1) * groups * PANEL];
    let mut acc = [[0.0f32; PANEL]; MR];
    let mut wv = [0.0f32; PANEL];
    for g in 0..groups {
        let s = &scales[g * PANEL..(g + 1) * PANEL];
        for c in g * gs..((g + 1) * gs).min(k) {
            match w.format.bits {
                Bits::Int8 => {
                    let codes = &w.data[(p * k + c) * PANEL..(p * k + c + 1) * PANEL];
                    for l in 0..PANEL {
                        wv[l] = (codes[l] as i8) as f32 * s[l];
                    }
                }
                Bits::Int4 => {
                    let codes = &w.data[(p * k + c) * (PANEL / 2)..(p * k + c + 1) * (PANEL / 2)];
                    for b in 0..PANEL / 2 {
                        wv[b] = ((codes[b] & 0x0F) as i32 - 8) as f32 * s[b];
                        wv[b + 8] = ((codes[b] >> 4) as i32 - 8) as f32 * s[b + 8];
                    }
                }
            }
            for i in 0..r {
                let xv = x[i * k + c];
                for l in 0..PANEL {
                    acc[i][l] = madd(acc[i][l], xv, wv[l]);
                }
            }
        }
    }
    acc
}

/// [`tile_portable`] with the fused multiply-add.
///
/// # Safety
/// The CPU must support FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn tile_fused_scalar(x: &[f32], r: usize, w: &QMatrix, p: usize) -> Tile {
    tile_portable(x, r, w, p, fused_scalar)
}

/// The AVX2/FMA tile for exactly `R` rows.
///
/// # Safety
/// The CPU must support AVX2 and FMA; `x` holds `R · w.cols` values and `p` is a panel of `w`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2<const R: usize>(x: &[f32], w: &QMatrix, p: usize) -> Tile {
    use std::arch::x86_64::*;
    let (k, gs, groups) = (w.cols, w.format.group_size, w.groups);
    debug_assert!(x.len() >= R * k && (p + 1) * groups * PANEL <= w.scales.len());
    let mut out = [[0.0f32; PANEL]; MR];
    // SAFETY: the CPU supports AVX2 and FMA (caller). Every pointer read stays in bounds: codes of
    // panel p span (p·k .. (p+1)·k) · bytes-per-column, inside `w.data` for a panel of `w`; scales
    // (p·groups + g)·16 + 0..16 for g < groups; x at i·k + c for i < R, c < k (caller). Stores go
    // to the R·16 floats of `out`.
    unsafe {
        let xp = x.as_ptr();
        let sp = w.scales.as_ptr().add(p * groups * PANEL);
        let mut acc = [[_mm256_setzero_ps(); 2]; R];
        match w.format.bits {
            Bits::Int8 => {
                let base = w.data.as_ptr().add(p * k * PANEL);
                for g in 0..groups {
                    let s0 = _mm256_loadu_ps(sp.add(g * PANEL));
                    let s1 = _mm256_loadu_ps(sp.add(g * PANEL + 8));
                    for c in g * gs..((g + 1) * gs).min(k) {
                        let b = _mm_loadu_si128(base.add(c * PANEL) as *const __m128i);
                        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
                        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(b)));
                        let (w0, w1) = (_mm256_mul_ps(q0, s0), _mm256_mul_ps(q1, s1));
                        for i in 0..R {
                            let xv = _mm256_set1_ps(*xp.add(i * k + c));
                            acc[i][0] = _mm256_fmadd_ps(xv, w0, acc[i][0]);
                            acc[i][1] = _mm256_fmadd_ps(xv, w1, acc[i][1]);
                        }
                    }
                }
            }
            Bits::Int4 => {
                let base = w.data.as_ptr().add(p * k * (PANEL / 2));
                let (mask, eight) = (_mm256_set1_epi32(0x0F), _mm256_set1_epi32(8));
                for g in 0..groups {
                    let s0 = _mm256_loadu_ps(sp.add(g * PANEL));
                    let s1 = _mm256_loadu_ps(sp.add(g * PANEL + 8));
                    for c in g * gs..((g + 1) * gs).min(k) {
                        let b = _mm_loadl_epi64(base.add(c * (PANEL / 2)) as *const __m128i);
                        let v = _mm256_cvtepu8_epi32(b);
                        let lo = _mm256_sub_epi32(_mm256_and_si256(v, mask), eight);
                        let hi = _mm256_sub_epi32(_mm256_srli_epi32::<4>(v), eight);
                        let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(lo), s0);
                        let w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(hi), s1);
                        for i in 0..R {
                            let xv = _mm256_set1_ps(*xp.add(i * k + c));
                            acc[i][0] = _mm256_fmadd_ps(xv, w0, acc[i][0]);
                            acc[i][1] = _mm256_fmadd_ps(xv, w1, acc[i][1]);
                        }
                    }
                }
            }
        }
        for i in 0..R {
            _mm256_storeu_ps(out[i].as_mut_ptr(), acc[i][0]);
            _mm256_storeu_ps(out[i].as_mut_ptr().add(8), acc[i][1]);
        }
    }
    out
}

/// Which tile implementation runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// x86-64 with AVX2 and FMA.
    Avx2,
    /// FMA without AVX2: the portable loop, fused.
    FusedScalar,
    /// No FMA: the portable loop, multiply then add.
    Portable,
}

/// The fastest path this CPU supports with the GEMM's multiply-add ([`super::fused_multiply_add`]).
pub(crate) fn best_path() -> Path {
    #[cfg(target_arch = "x86_64")]
    {
        if super::gemm::uses_fma() {
            return if std::is_x86_feature_detected!("avx2") {
                Path::Avx2
            } else {
                Path::FusedScalar
            };
        }
    }
    Path::Portable
}

/// Whether `path` can run here with the GEMM's arithmetic (tests run every available one).
pub(crate) fn path_available(path: Path) -> bool {
    match path {
        Path::Portable => !super::gemm::uses_fma(),
        Path::FusedScalar => super::gemm::uses_fma(),
        Path::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                super::gemm::uses_fma() && std::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    }
}

/// One tile on `path` (which must be available, see [`path_available`]).
fn tile(path: Path, x: &[f32], r: usize, w: &QMatrix, p: usize) -> Tile {
    debug_assert!((1..=MR).contains(&r));
    match path {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Avx2 is only selected when the CPU has AVX2 and FMA (`path_available`); x holds
        // r rows and p is a panel of w (the caller iterates panels of w).
        Path::Avx2 => unsafe {
            match r {
                1 => tile_avx2::<1>(x, w, p),
                2 => tile_avx2::<2>(x, w, p),
                3 => tile_avx2::<3>(x, w, p),
                _ => tile_avx2::<4>(x, w, p),
            }
        },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: FusedScalar is only selected when the CPU has FMA
        Path::FusedScalar => unsafe { tile_fused_scalar(x, r, w, p) },
        _ => tile_portable(x, r, w, p, sep),
    }
}

/// `out[i, j] = Σ_c x[i, c] · W[j, c]` for x `[m, w.cols]` into `out` `[m, w.rows]` (overwritten),
/// on `path`.
pub(crate) fn qmatmul_with(path: Path, x: &[f32], m: usize, w: &QMatrix, out: &mut [f32]) {
    let (n, k) = (w.rows, w.cols);
    assert_eq!(x.len(), m * k, "qmatmul: x is not [m, cols]");
    assert_eq!(out.len(), m * n, "qmatmul: out is not [m, rows]");
    assert!(path_available(path), "qmatmul: path {path:?} unavailable");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    let panels = n.div_ceil(PANEL);
    // column-major result: colmaj[j · m + i], panel p owns colmaj[p·16·m .. (p+1)·16·m]
    let mut colmaj = vec![0.0f32; panels * PANEL * m];
    let run = |p0: usize, block: &mut [f32]| {
        for (pp, pblock) in block.chunks_mut(PANEL * m).enumerate() {
            let p = p0 + pp;
            for i0 in (0..m).step_by(MR) {
                let r = MR.min(m - i0);
                let t = tile(path, &x[i0 * k..(i0 + r) * k], r, w, p);
                for i in 0..r {
                    for l in 0..PANEL {
                        pblock[l * m + i0 + i] = t[i][l];
                    }
                }
            }
        }
    };
    let work = m.saturating_mul(k).saturating_mul(n);
    if work >= PAR_MACS && panels > 1 {
        // about four tasks per thread, whole panels each
        let per_task = panels.div_ceil(4 * rayon::current_num_threads()).max(1);
        colmaj
            .par_chunks_mut(per_task * PANEL * m)
            .enumerate()
            .for_each(|(t, block)| run(t * per_task, block));
    } else {
        run(0, &mut colmaj);
    }
    if m == 1 {
        out.copy_from_slice(&colmaj[..n]);
    } else {
        for (i, row) in out.chunks_mut(n).enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                *o = colmaj[j * m + i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::QuantFormat;

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// The reference: dequantize, then the f32 matmul kernel on x @ Wᵀ (W dequantized, transposed
    /// to the [in, out] orientation).
    fn reference(x: &[f32], m: usize, w: &QMatrix) -> Vec<f32> {
        let (n, k) = (w.rows(), w.cols());
        let d = w.dequantize();
        let mut wt = vec![0.0f32; k * n];
        for j in 0..n {
            for c in 0..k {
                wt[c * n + j] = d[j * k + c];
            }
        }
        crate::kernels::matmul(x, &wt, 1, m, k, n, false)
    }

    #[test]
    fn every_path_matches_dequantize_then_matmul_bit_for_bit() {
        let paths: Vec<Path> = [Path::Avx2, Path::FusedScalar, Path::Portable]
            .into_iter()
            .filter(|&p| path_available(p))
            .collect();
        assert!(!paths.is_empty());
        println!("qgemm paths tested: {paths:?} (best {:?})", best_path());
        for bits_ in [Bits::Int8, Bits::Int4] {
            for gs in [32, 64] {
                // n not a multiple of 16, k with a partial last group, m across tile edges
                for &(m, k, n) in &[
                    (1, 64, 16),
                    (1, 100, 37),
                    (3, 96, 50),
                    (5, 130, 33),
                    (9, 64, 300),
                ] {
                    let f = QuantFormat {
                        bits: bits_,
                        group_size: gs,
                    };
                    let w = QMatrix::quantize(&data(n * k, 11), n, k, f).unwrap();
                    let x = data(m * k, 5);
                    let want = reference(&x, m, &w);
                    for &path in &paths {
                        let mut got = vec![f32::NAN; m * n];
                        qmatmul_with(path, &x, m, &w, &mut got);
                        assert_eq!(bits(&got), bits(&want), "{f} {path:?} m={m} k={k} n={n}");
                    }
                }
            }
        }
    }

    #[test]
    fn rows_do_not_depend_on_batch_or_threads() {
        // big enough to run in parallel; each row must equal the single-row product
        let (m, k, n) = (6, 512, 1024);
        let w = QMatrix::quantize(&data(n * k, 2), n, k, QuantFormat::new(Bits::Int4)).unwrap();
        let x = data(m * k, 3);
        let path = best_path();
        let mut all = vec![0.0f32; m * n];
        qmatmul_with(path, &x, m, &w, &mut all);
        for i in 0..m {
            let mut one = vec![0.0f32; n];
            qmatmul_with(path, &x[i * k..(i + 1) * k], 1, &w, &mut one);
            assert_eq!(bits(&one), bits(&all[i * n..(i + 1) * n]));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let mut serial = vec![0.0f32; m * n];
        pool.install(|| qmatmul_with(path, &x, m, &w, &mut serial));
        assert_eq!(bits(&serial), bits(&all));
    }

    #[test]
    fn empty_shapes() {
        let f = QuantFormat::new(Bits::Int8);
        let w = QMatrix::quantize(&[], 4, 0, f).unwrap();
        let mut out = vec![1.0f32; 8];
        qmatmul_with(best_path(), &[], 2, &w, &mut out);
        assert_eq!(out, vec![0.0; 8]);
        let w = QMatrix::quantize(&[], 0, 8, f).unwrap();
        qmatmul_with(best_path(), &[0.0; 16], 2, &w, &mut []);
    }
}
