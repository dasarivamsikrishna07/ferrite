//! Mixed precision (M8) on the GPU: the f32 ↔ fp16 conversion kernels against the host
//! conversions of `ferrite_cuda::half`, and the fp16-operand, f32-accumulate cuBLAS GEMMs
//! (`cublasGemmEx`, tensor cores) against CPU references. Needs a CUDA GPU.
//!
//! GEMM tolerances, per output element, relative to `S = Σ_l |a_il|·|b_lj|` (the scale of a dot
//! product's rounding error, whatever the summation order):
//!
//! - against the f32 CPU product of the operands *rounded to fp16*: `|d| ≤ 1e-4·S`. The only
//!   difference left is f32 summation order and the tensor cores' accumulation (fp16 × fp16
//!   products are exact in f32);
//! - against the f32 CPU product of the original f32 operands: `|d| ≤ 1.1e-3·S`. Rounding each
//!   operand to fp16 changes each product by a relative `(1 + 2⁻¹¹)² − 1 ≈ 9.8e-4` at most.
#![cfg(feature = "cuda")]

mod common;

use std::rc::Rc;

use common::{compare, cpu_gemm, gemm_abs_scale, randn};
use ferrite_cuda::gemm::{RowMajorGemm, RowMajorGemmAt};
use ferrite_cuda::half::round_to_f16;
use ferrite_cuda::{Blas, Context, CudaError, DeviceBuffer, F16, Kernels, Stream};

fn setup() -> (Rc<Context>, Stream, Kernels) {
    let ctx = Context::new(0).unwrap_or_else(|e| panic!("the cuda feature needs a CUDA GPU: {e}"));
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    (ctx, s, k)
}

fn halves(k: &Kernels, s: &Stream, v: &[f32]) -> DeviceBuffer<F16> {
    let x = DeviceBuffer::from_host(s, v).unwrap();
    let mut h = DeviceBuffer::<F16>::uninit(x.context(), v.len()).unwrap();
    k.to_f16(s, &x, &mut h).unwrap();
    h
}

/// The conversion kernel rounds exactly like the host reference (`F16::from_f32`), including
/// ties, overflow to infinity, subnormals and underflow to zero.
#[test]
fn f32_to_f16_kernel_matches_the_host_rounding() {
    let (_ctx, s, k) = setup();
    let mut v: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        65_504.0,
        65_519.996,
        65_520.0,
        -65_520.0,
        1e5,
        -1e9,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        F16::MIN_POSITIVE,
        2f32.powi(-24),
        2f32.powi(-25),
        1.5 * 2f32.powi(-24),
        1e-9,
        1e-40,
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
    ];
    // random values across the whole fp16 range and beyond, both signs
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..1_000_000 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        let x = f32::from_bits(((st >> 32) as u32 % (48 << 23)) + (98 << 23));
        v.push(if st & 1 == 0 { x } else { -x });
    }
    v.extend(randn(100_000, 0.0, 1.0, 3));
    let h = halves(&k, &s, &v).to_host(&s).unwrap();
    let mut mismatches = 0;
    for (x, got) in v.iter().zip(&h) {
        let want = F16::from_f32(*x);
        if got.to_bits() != want.to_bits() {
            mismatches += 1;
            if mismatches < 10 {
                eprintln!(
                    "{x:e}: gpu {:#06x}, host {:#06x}",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
    assert_eq!(mismatches, 0, "of {} values", v.len());
    // NaN stays NaN
    let n = halves(&k, &s, &[f32::NAN, -f32::NAN]).to_host(&s).unwrap();
    assert!(n.iter().all(|h| h.to_f32().is_nan()), "{n:?}");
    println!(
        "FP16 to_f16: {} values bit-identical to the host rounding",
        v.len()
    );
}

/// fp16 → f32 is exact for all 65,536 bit patterns.
#[test]
fn f16_to_f32_kernel_is_exact() {
    let (ctx, s, k) = setup();
    let all: Vec<F16> = (0..=u16::MAX).map(F16::from_bits).collect();
    let x = DeviceBuffer::from_host(&s, &all).unwrap();
    let mut y = DeviceBuffer::<f32>::uninit(&ctx, all.len()).unwrap();
    k.f16_to_f32(&s, &x, &mut y).unwrap();
    let y = y.to_host(&s).unwrap();
    for (h, got) in all.iter().zip(&y) {
        let want = h.to_f32();
        if want.is_nan() {
            assert!(got.is_nan(), "{:#06x}", h.to_bits());
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{:#06x}", h.to_bits());
        }
    }
    // zeroing an fp16 buffer writes 2-byte zeros (cuMemsetD16), not past the end
    let mut z = DeviceBuffer::from_host(&s, &all[..1001]).unwrap();
    z.fill_zero(&s).unwrap();
    assert!(z.to_host(&s).unwrap().iter().all(|h| h.to_bits() == 0));
    // mismatched lengths are rejected before any launch
    let x = DeviceBuffer::<f32>::from_host(&s, &[1.0; 4]).unwrap();
    let mut h = DeviceBuffer::<F16>::uninit(&ctx, 3).unwrap();
    assert!(matches!(
        k.to_f16(&s, &x, &mut h),
        Err(CudaError::InvalidArgument(_))
    ));
}

/// Max `|got − want| / S` and the number of elements above `tol`.
fn scaled_err(got: &[f32], want: &[f32], scale: &[f32], tol: f64) -> (f64, usize) {
    let mut worst = 0.0f64;
    let mut bad = 0;
    for ((&x, &y), &sc) in got.iter().zip(want).zip(scale) {
        let r = (x as f64 - y as f64).abs() / (sc as f64).max(f64::MIN_POSITIVE);
        worst = worst.max(r);
        if r > tol || x.is_nan() {
            bad += 1;
        }
    }
    (worst, bad)
}

#[test]
fn fp16_gemm_matches_f32_within_fp16_tolerance() {
    let (ctx, s, k) = setup();
    let blas = Blas::new(&s).unwrap();
    // (batch, m, n, k, trans_b, b_batched): the f32 parity cases plus Ember-like layer shapes
    let cases = [
        (1, 1, 1, 1, false, false),
        (1, 7, 13, 5, false, false),
        (1, 33, 65, 17, false, false),
        (1, 128, 256, 64, false, false),
        (1, 255, 129, 511, false, false),
        (1, 37, 50, 23, true, false),
        (1, 64, 1000, 768, true, false),   // tied LM head x · Wᵀ
        (3, 17, 9, 31, false, false),      // shared weight
        (4, 33, 20, 7, false, true),       // per-batch B
        (12, 64, 64, 32, true, true),      // attention Q · Kᵀ per head
        (12, 64, 32, 64, false, true),     // attention P · V per head
        (1, 512, 2304, 768, false, false), // qkv projection of a 768-wide model
        (1, 512, 768, 2048, false, false), // SwiGLU down projection
    ];
    for (i, &(batch, m, n, kk, trans_b, b_batched)) in cases.iter().enumerate() {
        let g = RowMajorGemm {
            batch,
            m,
            n,
            k: kk,
            trans_b,
            b_batched,
        };
        let a = randn(g.a_len().unwrap(), 0.0, 1.0, 300 + 2 * i as u64);
        let b = randn(g.b_len().unwrap(), 0.0, 0.05, 301 + 2 * i as u64);
        let mut c = DeviceBuffer::<f32>::uninit(&ctx, g.c_len().unwrap()).unwrap();
        blas.gemm_f16(&g, &halves(&k, &s, &a), &halves(&k, &s, &b), &mut c)
            .unwrap();
        let got = c.to_host(&s).unwrap();
        let scale = gemm_abs_scale(&g, &a, &b);
        let (ar, br): (Vec<f32>, Vec<f32>) = (
            a.iter().map(|&x| round_to_f16(x)).collect(),
            b.iter().map(|&x| round_to_f16(x)).collect(),
        );
        let (w_rounded, bad_r) = scaled_err(&got, &cpu_gemm(&g, &ar, &br), &scale, 1e-4);
        let (w_exact, bad_e) = scaled_err(&got, &cpu_gemm(&g, &a, &b), &scale, 1.1e-3);
        println!(
            "FP16 gemm {batch}x[{m},{kk}]·[{kk},{n}] trans_b={trans_b} batched={b_batched}: \
             max |d|/S vs rounded-operand f32 {w_rounded:.2e} (tol 1e-4), vs f32 {w_exact:.2e} \
             (tol 1.1e-3)"
        );
        assert_eq!(bad_r, 0, "case {i}: vs the rounded-operand f32 product");
        assert_eq!(bad_e, 0, "case {i}: vs the f32 product");
    }
    // K = 0 is an empty sum, wrong lengths are rejected
    let g = RowMajorGemm {
        batch: 2,
        m: 3,
        n: 4,
        k: 0,
        trans_b: false,
        b_batched: true,
    };
    let mut c = DeviceBuffer::from_host(&s, &[7.0f32; 24]).unwrap();
    let empty = DeviceBuffer::<F16>::uninit(&ctx, 0).unwrap();
    blas.gemm_f16(&g, &empty, &empty, &mut c).unwrap();
    assert!(c.to_host(&s).unwrap().iter().all(|&v| v == 0.0));
    let g = RowMajorGemm { k: 2, ..g };
    assert!(matches!(
        blas.gemm_f16(
            &g,
            &halves(&k, &s, &[1.0; 3]),
            &halves(&k, &s, &[1.0; 16]),
            &mut c
        ),
        Err(CudaError::InvalidArgument(_))
    ));
}

/// `c = aᵀ · b` (weight gradients) with fp16 operands.
#[test]
fn fp16_gemm_at_matches_f32_within_fp16_tolerance() {
    let (ctx, s, k) = setup();
    let blas = Blas::new(&s).unwrap();
    // (batch, m, n, k): a is [k, m], b [k, n], c [m, n]
    for (i, &(batch, m, n, kk)) in [
        (1, 5, 7, 3),
        (1, 768, 2304, 512), // dW of the qkv projection over 512 rows
        (1, 64, 37, 200),
        (12, 64, 64, 64), // per-head
    ]
    .iter()
    .enumerate()
    {
        let g = RowMajorGemmAt { batch, m, n, k: kk };
        let a = randn(g.a_len().unwrap(), 0.0, 1.0, 500 + 2 * i as u64);
        let b = randn(g.b_len().unwrap(), 0.0, 1e-2, 501 + 2 * i as u64);
        let mut c = DeviceBuffer::<f32>::uninit(&ctx, g.c_len().unwrap()).unwrap();
        blas.gemm_at_f16(&g, &halves(&k, &s, &a), &halves(&k, &s, &b), &mut c)
            .unwrap();
        let got = c.to_host(&s).unwrap();
        // CPU reference: transpose each a[p] to [m, k] and multiply
        let mut at = vec![0.0f32; a.len()];
        for p in 0..batch {
            for r in 0..kk {
                for j in 0..m {
                    at[p * m * kk + j * kk + r] = a[p * m * kk + r * m + j];
                }
            }
        }
        let gm = RowMajorGemm {
            batch,
            m,
            n,
            k: kk,
            trans_b: false,
            b_batched: true,
        };
        let scale = gemm_abs_scale(&gm, &at, &b);
        let (w, bad) = scaled_err(&got, &cpu_gemm(&gm, &at, &b), &scale, 1.1e-3);
        println!(
            "FP16 gemm_at {batch}x[{kk},{m}]ᵀ·[{kk},{n}]: max |d|/S vs f32 {w:.2e} (tol 1.1e-3)"
        );
        assert_eq!(bad, 0, "case {i}");
    }
}

/// An operand that overflows fp16 becomes infinity, and the GEMM result is then non-finite:
/// this is the overflow dynamic loss scaling detects (the step is skipped, the scale halved).
#[test]
fn fp16_overflow_reaches_the_gemm_output() {
    let (ctx, s, k) = setup();
    let blas = Blas::new(&s).unwrap();
    let g = RowMajorGemm {
        batch: 1,
        m: 2,
        n: 2,
        k: 2,
        trans_b: false,
        b_batched: false,
    };
    // 7e4 > 65,504: converts to +inf; row 1 is finite
    let a = [7e4f32, 1.0, 1.0, 2.0];
    let b = [1.0f32, 0.0, 0.0, 1.0];
    let mut c = DeviceBuffer::<f32>::uninit(&ctx, 4).unwrap();
    blas.gemm_f16(&g, &halves(&k, &s, &a), &halves(&k, &s, &b), &mut c)
        .unwrap();
    let c = c.to_host(&s).unwrap();
    assert!(!c[0].is_finite(), "{c:?}");
    let e = compare(&c[2..], &[1.0, 2.0], 0.0, 0.0);
    assert_eq!(e.failures, 0, "{c:?}");
}
