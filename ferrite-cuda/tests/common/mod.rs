//! Shared helpers for the GPU tests and the benchmark: random data, CPU references and error
//! statistics. A `tests/common/` module, so cargo does not build it as a test target of its own;
//! the benchmark example includes it with `#[path]`.
#![allow(dead_code)] // each includer uses a subset

use ferrite_cuda::gemm::RowMajorGemm;

/// `n` normal(mean, std) floats from ferrite-core's seeded generator.
pub fn randn(n: usize, mean: f32, std: f32, seed: u64) -> Vec<f32> {
    ferrite_core::Tensor::randn(&[n.max(1)], std, seed).to_vec()[..n]
        .iter()
        .map(|v| v + mean)
        .collect()
}

/// Row-major `[batch, M, N]` product on the CPU with ferrite-core's kernel; a transposed `B`
/// (`[N, K]` per batch entry) is transposed to `[K, N]` first.
pub fn cpu_gemm(g: &RowMajorGemm, a: &[f32], b: &[f32]) -> Vec<f32> {
    let b_kn = if g.trans_b {
        let mut t = vec![0.0f32; b.len()];
        for (src, dst) in b.chunks(g.n * g.k).zip(t.chunks_mut(g.n * g.k)) {
            for j in 0..g.n {
                for l in 0..g.k {
                    dst[l * g.n + j] = src[j * g.k + l];
                }
            }
        }
        t
    } else {
        b.to_vec()
    };
    ferrite_core::kernels::matmul(a, &b_kn, g.batch, g.m, g.k, g.n, g.b_batched)
}

/// `Σ_l |A[i,l]| · |op(B)[l,j]|` for every output: the natural scale of the rounding error of an
/// f32 dot product (its error is bounded by about `K · ε` times this, whatever the sum order).
pub fn gemm_abs_scale(g: &RowMajorGemm, a: &[f32], b: &[f32]) -> Vec<f32> {
    let aa: Vec<f32> = a.iter().map(|v| v.abs()).collect();
    let bb: Vec<f32> = b.iter().map(|v| v.abs()).collect();
    cpu_gemm(g, &aa, &bb)
}

/// Max errors of `got` against `want`.
#[derive(Debug, Clone, Copy)]
pub struct Errors {
    /// max |got − want|
    pub max_abs: f64,
    /// max |got − want| / |want| over elements with |want| ≥ 1e-3 (tiny references make relative
    /// error meaningless)
    pub max_rel: f64,
    /// elements outside `atol + rtol·|want|` (or `rtol·scale` for GEMM)
    pub failures: usize,
}

/// Compare elementwise with `|d| ≤ atol + rtol·|want|`. NaN must match NaN.
pub fn compare(got: &[f32], want: &[f32], atol: f64, rtol: f64) -> Errors {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut e = Errors {
        max_abs: 0.0,
        max_rel: 0.0,
        failures: 0,
    };
    for (&g, &w) in got.iter().zip(want) {
        if g.is_nan() || w.is_nan() {
            if !(g.is_nan() && w.is_nan()) {
                e.failures += 1;
            }
            continue;
        }
        let d = (g as f64 - w as f64).abs();
        e.max_abs = e.max_abs.max(d);
        if (w as f64).abs() >= 1e-3 {
            e.max_rel = e.max_rel.max(d / (w as f64).abs());
        }
        if d > atol + rtol * (w as f64).abs() {
            e.failures += 1;
        }
    }
    e
}
