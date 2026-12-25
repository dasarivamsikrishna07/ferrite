//! Row-major matrix products expressed as column-major cuBLAS calls.
//!
//! Ferrite stores every tensor row-major; cuBLAS follows Fortran BLAS and reads every matrix
//! column-major. No data needs to move to bridge the two, because the same bytes read in the other
//! order are the transpose:
//!
//! - a row-major `[r, c]` buffer *is* a column-major `c × r` matrix with leading dimension `c`.
//! - We want row-major `C = A · op(B)`, with `A` `[M, K]`, `C` `[M, N]` and `B` either `[K, N]`
//!   (`op` = identity) or `[N, K]` (`op` = transpose, the tied LM head's `x · Wᵀ`).
//! - Read column-major, `C` is `Cᵀ` (`N × M`), and `Cᵀ = op(B)ᵀ · Aᵀ`. `Aᵀ` is exactly how cuBLAS
//!   sees `A`'s buffer (`K × M`, ld `K`) and `Bᵀ` is how it sees a `[K, N]` `B` (`N × K`, ld `N`).
//!
//! So the call is `gemm(m = N, n = M, k = K, first operand = B, second operand = A)`: the operands
//! swap places and nothing is transposed in memory. When `B` is `[N, K]`, cuBLAS sees it as `K × N`
//! with ld `K` and is told to transpose it (`CUBLAS_OP_T`).
//!
//! Batches (`[batch, M, K] · [K, N]` or `· [batch, K, N]`) use `cublasSgemmStridedBatched`: matrix
//! `i` of each operand starts `i · stride` floats after the first. The shared-weight case (one `B`
//! for every batch entry, a Linear layer applied to `[B, T, C]`) uses stride 0 for `B`. (A shared
//! `B` can equally be done as one `[batch·M, K] · [K, N]` GEMM, which is what
//! [`RowMajorGemm::cublas_call`] picks, since one large GEMM beats many small ones.)
//!
//! This module has no CUDA dependency: the mapping is checked on the CPU in CI against
//! `ferrite_core::kernels::matmul` through a reference column-major GEMM (see the tests below).

use crate::error::{CudaError, Result};

/// cuBLAS's `cublasOperation_t` for the two values we use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `CUBLAS_OP_N` (0): use the matrix as stored.
    N,
    /// `CUBLAS_OP_T` (1): use its transpose.
    T,
}

impl Op {
    /// The `cublasOperation_t` value.
    pub fn raw(self) -> i32 {
        match self {
            Op::N => 0,
            Op::T => 1,
        }
    }
}

/// A row-major product `C[b] = A[b] · op(B[b or shared])`, in Ferrite's terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMajorGemm {
    /// Number of independent products (1 for a plain matmul).
    pub batch: usize,
    /// Rows of `A` and `C`.
    pub m: usize,
    /// Columns of `op(B)` and `C`.
    pub n: usize,
    /// The contraction length: columns of `A`, rows of `op(B)`.
    pub k: usize,
    /// `B` is stored `[N, K]` and used transposed (`C = A · Bᵀ`); otherwise it is `[K, N]`.
    pub trans_b: bool,
    /// `B` has its own matrix per batch entry (`[batch, ...]`); otherwise one `B` is shared.
    pub b_batched: bool,
}

/// The column-major cuBLAS call (arguments in cuBLAS order) that computes a [`RowMajorGemm`].
///
/// `first` is cuBLAS's `A` operand and `second` its `B`; per the module docs, `first` is Ferrite's
/// `B` buffer and `second` is Ferrite's `A` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CublasGemm {
    /// Operation on the first operand (Ferrite's `B`).
    pub transa: Op,
    /// Operation on the second operand (Ferrite's `A`): [`Op::N`], or [`Op::T`] for the
    /// transposed-`A` products of [`RowMajorGemmAt`].
    pub transb: Op,
    /// cuBLAS `m`: rows of the column-major result = Ferrite's `N`.
    pub m: i32,
    /// cuBLAS `n`: columns of the column-major result = Ferrite's `M` (times `batch` when a shared
    /// `B` lets the batch fold into one GEMM).
    pub n: i32,
    /// cuBLAS `k` = Ferrite's `K`.
    pub k: i32,
    /// Leading dimension of the first operand.
    pub lda: i32,
    /// Leading dimension of the second operand.
    pub ldb: i32,
    /// Leading dimension of the result.
    pub ldc: i32,
    /// Floats between consecutive first-operand matrices (0 = shared).
    pub stride_a: i64,
    /// Floats between consecutive second-operand matrices.
    pub stride_b: i64,
    /// Floats between consecutive result matrices.
    pub stride_c: i64,
    /// cuBLAS batch count; 1 means a plain `cublasSgemm_v2`.
    pub batch: i32,
}

fn to_i32(v: usize, what: &str) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| CudaError::invalid(format!("{what} = {v} exceeds cuBLAS's 32-bit int")))
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| CudaError::invalid(format!("size overflow: {a} * {b}")))
}

impl RowMajorGemm {
    /// Floats in `A`: `batch · M · K`.
    pub fn a_len(&self) -> Result<usize> {
        mul(mul(self.batch, self.m)?, self.k)
    }

    /// Floats in `B`: `K · N`, times `batch` when batched.
    pub fn b_len(&self) -> Result<usize> {
        mul(
            mul(if self.b_batched { self.batch } else { 1 }, self.k)?,
            self.n,
        )
    }

    /// Floats in `C`: `batch · M · N`.
    pub fn c_len(&self) -> Result<usize> {
        mul(mul(self.batch, self.m)?, self.n)
    }

    /// Multiply-adds times two: the FLOP count used for GFLOP/s figures.
    pub fn flops(&self) -> f64 {
        2.0 * self.batch as f64 * self.m as f64 * self.n as f64 * self.k as f64
    }

    /// The cuBLAS call computing this product. Errors if a dimension does not fit cuBLAS's `int`.
    ///
    /// The caller handles empty products (`batch`, `M`, `N` or `K` zero) before calling cuBLAS;
    /// this function still maps them, with leading dimensions clamped to 1 as BLAS requires.
    pub fn cublas_call(&self) -> Result<CublasGemm> {
        // shared B: fold the batch into M, so [batch, M, K] · [K, N] is one [batch·M, K] · [K, N]
        let (rows, batch) = if self.b_batched || self.batch == 1 {
            (self.m, self.batch)
        } else {
            (mul(self.batch, self.m)?, 1)
        };
        let (n, m, k) = (
            to_i32(self.n, "N")?,
            to_i32(rows, "M")?,
            to_i32(self.k, "K")?,
        );
        let (transa, lda) = if self.trans_b {
            (Op::T, k.max(1)) // B is [N, K]: column-major K × N, ld K, transposed
        } else {
            (Op::N, n.max(1)) // B is [K, N]: column-major N × K, ld N
        };
        let stride = |a: usize, b: usize| -> Result<i64> {
            i64::try_from(mul(a, b)?).map_err(|_| CudaError::invalid("stride overflows i64"))
        };
        Ok(CublasGemm {
            transa,
            transb: Op::N,
            m: n,
            n: m,
            k,
            lda,
            ldb: k.max(1),
            ldc: n.max(1),
            stride_a: if self.b_batched {
                stride(self.k, self.n)?
            } else {
                0
            },
            stride_b: stride(self.m, self.k)?,
            stride_c: stride(self.m, self.n)?,
            batch: to_i32(batch, "batch")?,
        })
    }
}

/// A row-major product with the *first* operand transposed, `C[b] = A[b]ᵀ · B[b]`: `A` is
/// stored `[K, M]`, `B` `[K, N]`, `C` `[M, N]`, every operand with its own matrix per batch entry.
/// This is the weight gradient of a matmul (`dW = Xᵀ·dY`, with the batch folded into `K` when the
/// weight is shared) and of the tied head (`dWte = dLogitsᵀ·X`).
///
/// Column-major, `Cᵀ = Bᵀ·A`: cuBLAS's first operand is `B`'s buffer as stored (`N × K`, ld
/// `N`, [`Op::N`]) and its second is `A`'s buffer (`M × K`, ld `M`) transposed ([`Op::T`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMajorGemmAt {
    /// Number of independent products.
    pub batch: usize,
    /// Rows of `C` (columns of the stored `A`).
    pub m: usize,
    /// Columns of `B` and `C`.
    pub n: usize,
    /// The contraction length: rows of the stored `A` and `B`.
    pub k: usize,
}

impl RowMajorGemmAt {
    /// Floats in `A`: `batch · K · M`.
    pub fn a_len(&self) -> Result<usize> {
        mul(mul(self.batch, self.k)?, self.m)
    }

    /// Floats in `B`: `batch · K · N`.
    pub fn b_len(&self) -> Result<usize> {
        mul(mul(self.batch, self.k)?, self.n)
    }

    /// Floats in `C`: `batch · M · N`.
    pub fn c_len(&self) -> Result<usize> {
        mul(mul(self.batch, self.m)?, self.n)
    }

    /// The cuBLAS call (operands: first = `B`'s buffer, second = `A`'s buffer). Errors if a
    /// dimension does not fit cuBLAS's `int`; empty products are the caller's to skip.
    pub fn cublas_call(&self) -> Result<CublasGemm> {
        let (n, m, k) = (
            to_i32(self.n, "N")?,
            to_i32(self.m, "M")?,
            to_i32(self.k, "K")?,
        );
        let stride = |a: usize, b: usize| -> Result<i64> {
            i64::try_from(mul(a, b)?).map_err(|_| CudaError::invalid("stride overflows i64"))
        };
        Ok(CublasGemm {
            transa: Op::N,
            transb: Op::T,
            m: n,
            n: m,
            k,
            lda: n.max(1),
            ldb: m.max(1),
            ldc: n.max(1),
            stride_a: stride(self.k, self.n)?,
            stride_b: stride(self.k, self.m)?,
            stride_c: stride(self.m, self.n)?,
            batch: to_i32(self.batch, "batch")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference column-major SGEMM with the BLAS argument semantics (alpha = 1, beta = 0), strided
    /// over `batch`: `C[i + j·ldc] = Σ_l opA(i, l) · opB(l, j)`.
    fn ref_sgemm_strided(g: &CublasGemm, a: &[f32], b: &[f32], c: &mut [f32]) {
        let (m, n, k) = (g.m as usize, g.n as usize, g.k as usize);
        let (lda, ldb, ldc) = (g.lda as usize, g.ldb as usize, g.ldc as usize);
        for p in 0..g.batch as usize {
            let a = &a[p * g.stride_a as usize..];
            let b = &b[p * g.stride_b as usize..];
            let c = &mut c[p * g.stride_c as usize..];
            for j in 0..n {
                for i in 0..m {
                    let mut s = 0.0f64;
                    for l in 0..k {
                        let av = match g.transa {
                            Op::N => a[i + l * lda],
                            Op::T => a[l + i * lda],
                        };
                        let bv = match g.transb {
                            Op::N => b[l + j * ldb],
                            Op::T => b[j + l * ldb],
                        };
                        s += av as f64 * bv as f64;
                    }
                    c[i + j * ldc] = s as f32;
                }
            }
        }
    }

    /// `ferrite_core::kernels::matmul` on `B` itself, or on each `B` transposed to `[K, N]` first.
    fn cpu_reference(g: &RowMajorGemm, a: &[f32], b: &[f32]) -> Vec<f32> {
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

    fn rand(n: usize, seed: u64) -> Vec<f32> {
        ferrite_core::Tensor::randn(&[n], 1.0, seed).to_vec()
    }

    /// The mapping, run through the reference column-major GEMM, reproduces Ferrite's row-major
    /// CPU matmul (`kernels::matmul`) for plain, shared-B batched, batched and transposed-B
    /// products (every combination), including odd sizes; the unbatched transposed case is also
    /// checked against `kernels::matmul_bt`, the tied LM head.
    #[test]
    fn mapping_matches_cpu_matmul() {
        let cases = [
            (1, 1, 1, 1),
            (1, 7, 5, 3),
            (1, 33, 17, 65),
            (3, 5, 9, 4),
            (4, 13, 6, 11),
        ];
        let mut seed = 1;
        for &(batch, m, n, k) in &cases {
            for trans_b in [false, true] {
                for b_batched in [false, true] {
                    let g = RowMajorGemm {
                        batch,
                        m,
                        n,
                        k,
                        trans_b,
                        b_batched,
                    };
                    seed += 2;
                    let a = rand(g.a_len().unwrap(), seed);
                    let b = rand(g.b_len().unwrap(), seed + 1);
                    let want = cpu_reference(&g, &a, &b);
                    let call = g.cublas_call().unwrap();
                    let mut got = vec![0.0f32; g.c_len().unwrap()];
                    // operands swap: cuBLAS's A is our B, cuBLAS's B is our A
                    ref_sgemm_strided(&call, &b, &a, &mut got);
                    if trans_b && batch == 1 {
                        let bt = ferrite_core::kernels::matmul_bt(&a, &b, m, k, n);
                        assert_eq!(bt.len(), want.len());
                        for (x, y) in bt.iter().zip(&want) {
                            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()));
                        }
                    }
                    for (x, y) in got.iter().zip(&want) {
                        assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{g:?}: {x} vs {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn shared_b_folds_into_one_gemm() {
        let g = RowMajorGemm {
            batch: 4,
            m: 8,
            n: 3,
            k: 5,
            trans_b: false,
            b_batched: false,
        };
        let c = g.cublas_call().unwrap();
        assert_eq!((c.m, c.n, c.k, c.batch), (3, 32, 5, 1));
        let g = RowMajorGemm {
            b_batched: true,
            ..g
        };
        let c = g.cublas_call().unwrap();
        assert_eq!((c.m, c.n, c.k, c.batch), (3, 8, 5, 4));
        assert_eq!((c.stride_a, c.stride_b, c.stride_c), (15, 40, 24));
    }

    #[test]
    fn oversized_dimensions_are_errors_not_truncation() {
        let g = RowMajorGemm {
            batch: 1,
            m: 1 << 31,
            n: 1,
            k: 1,
            trans_b: false,
            b_batched: false,
        };
        assert!(matches!(
            g.cublas_call(),
            Err(CudaError::InvalidArgument(_))
        ));
        let g = RowMajorGemm {
            batch: usize::MAX,
            m: 2,
            ..g
        };
        assert!(g.a_len().is_err());
    }

    /// `Aᵀ·B` through the mapping and the reference column-major GEMM equals the product computed
    /// directly, and the special cases ferrite-core uses equal its CPU gradient kernels.
    #[test]
    fn transposed_a_mapping_matches_direct_product() {
        let mut seed = 500;
        for &(batch, m, n, k) in &[(1, 1, 1, 1), (1, 7, 5, 3), (2, 33, 17, 65), (3, 4, 9, 13)] {
            let g = RowMajorGemmAt { batch, m, n, k };
            seed += 2;
            let a = rand(g.a_len().unwrap(), seed);
            let b = rand(g.b_len().unwrap(), seed + 1);
            let mut want = vec![0.0f32; g.c_len().unwrap()];
            for p in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let s: f64 = (0..k)
                            .map(|l| {
                                a[p * k * m + l * m + i] as f64 * b[p * k * n + l * n + j] as f64
                            })
                            .sum();
                        want[p * m * n + i * n + j] = s as f32;
                    }
                }
            }
            let call = g.cublas_call().unwrap();
            let mut got = vec![0.0f32; want.len()];
            ref_sgemm_strided(&call, &b, &a, &mut got);
            for (x, y) in got.iter().zip(&want) {
                assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{g:?}: {x} vs {y}");
            }
            if batch == 1 {
                // the shared-weight matmul gradient: dW = Xᵀ·dY with X [K', M] = a, dY = b
                let cpu = ferrite_core::kernels::matmul_grad_w(&a, &b, 1, k, m, n, false);
                for (x, y) in cpu.iter().zip(&want) {
                    assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()));
                }
            }
        }
    }
}
