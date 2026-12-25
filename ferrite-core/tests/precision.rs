//! Mixed-precision matmuls (M8, `ferrite_core::precision`). On the CPU the setting changes
//! nothing (bit-identical). On a GPU (feature `cuda`), `MatmulPrecision::F16` runs every matmul
//! GEMM, forward and backward, with fp16 operands and f32 accumulation: the results equal the f32
//! products of the fp16-rounded operands to f32 summation error, and the f32 products to fp16
//! rounding (tolerances below); the default stays the f32 path, bit for bit.

use ferrite_core::{MatmulPrecision, Tensor, matmul_precision, with_matmul_precision};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Output and both input gradients of `f(a, b)` with loss `Σ out ⊙ r`.
fn run(a: &Tensor, b: &Tensor, f: &dyn Fn(&Tensor, &Tensor) -> Tensor) -> [Vec<f32>; 3] {
    let (a, b) = (a.detach(), b.detach());
    a.set_requires_grad(true);
    b.set_requires_grad(true);
    let out = f(&a, &b);
    let r = Tensor::randn(out.shape(), 1.0, 99);
    let r = r.to(out.device());
    out.mul(&r).sum().backward();
    [out.to_vec(), a.grad().unwrap(), b.grad().unwrap()]
}

#[test]
fn cpu_matmuls_ignore_the_precision_setting() {
    let a = Tensor::randn(&[3, 5, 7], 1.0, 1);
    let b = Tensor::randn(&[7, 4], 1.0, 2);
    let w = Tensor::randn(&[6, 7], 1.0, 3);
    let f32_mm = run(&a, &b, &|a, b| a.matmul(b));
    let f32_mt = run(&a, &w, &|a, w| a.matmul_t(w));
    with_matmul_precision(MatmulPrecision::F16, || {
        assert_eq!(matmul_precision(), MatmulPrecision::F16);
        let f16_mm = run(&a, &b, &|a, b| a.matmul(b));
        let f16_mt = run(&a, &w, &|a, w| a.matmul_t(w));
        for (x, y) in f32_mm.iter().zip(&f16_mm).chain(f32_mt.iter().zip(&f16_mt)) {
            assert_eq!(bits(x), bits(y));
        }
    });
    assert_eq!(matmul_precision(), MatmulPrecision::F32);
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use ferrite_core::Device;
    use ferrite_cuda::half::round_to_f16;

    const GPU: Device = Device::Cuda(0);

    fn on_gpu(t: &Tensor) -> Tensor {
        t.to(GPU)
    }

    fn rounded(t: &Tensor) -> Tensor {
        Tensor::from_vec(
            t.to_vec().into_iter().map(round_to_f16).collect(),
            t.shape(),
        )
    }

    /// Worst `|got − want| / max|want|` over the tensor.
    fn rel_to_max(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30);
        got.iter()
            .zip(want)
            .map(|(g, w)| {
                assert!(g.is_finite(), "non-finite {g}");
                (g - w).abs() / scale
            })
            .fold(0.0, f32::max)
    }

    type MatOp = fn(&Tensor, &Tensor) -> Tensor;

    fn mm(a: &Tensor, b: &Tensor) -> Tensor {
        a.matmul(b)
    }

    fn mt(a: &Tensor, w: &Tensor) -> Tensor {
        a.matmul_t(w)
    }

    /// (name, a, b, op): the matmul shapes the models use.
    fn cases() -> Vec<(&'static str, Tensor, Tensor, MatOp)> {
        vec![
            (
                "linear [4,33,64]·[64,96]",
                Tensor::randn(&[4, 33, 64], 1.0, 11),
                Tensor::randn(&[64, 96], 0.1, 12),
                mm as MatOp,
            ),
            (
                "batched [6,17,32]·[6,32,17]",
                Tensor::randn(&[6, 17, 32], 1.0, 13),
                Tensor::randn(&[6, 32, 17], 1.0, 14),
                mm as MatOp,
            ),
            (
                "2-D [65,129]·[129,31]",
                Tensor::randn(&[65, 129], 1.0, 15),
                Tensor::randn(&[129, 31], 1.0, 16),
                mm as MatOp,
            ),
            (
                "tied head [2,9,48]·[300,48]ᵀ",
                Tensor::randn(&[2, 9, 48], 1.0, 17),
                Tensor::randn(&[300, 48], 0.05, 18),
                mt as MatOp,
            ),
        ]
    }

    /// Forward and both gradients, F16 on the GPU against the f32 CPU result: within fp16
    /// rounding of the operands (`5e-3 · max|ref|`, about 10× the worst case of 2⁻¹⁰ relative
    /// per product, which sums average down from), and *not* bit-equal to the f32 GPU path (the
    /// switch really changes the GEMMs). The f32 default on the GPU is unchanged by the switch
    /// having been used.
    #[test]
    fn fp16_matmuls_match_f32_within_fp16_tolerance() {
        for (name, a, b, op) in cases() {
            let cpu = run(&a, &b, &op);
            let g32 = run(&on_gpu(&a), &on_gpu(&b), &op);
            let g16 =
                with_matmul_precision(MatmulPrecision::F16, || run(&on_gpu(&a), &on_gpu(&b), &op));
            let g32_again = run(&on_gpu(&a), &on_gpu(&b), &op);
            for (i, what) in ["out", "grad a", "grad b"].iter().enumerate() {
                let e16 = rel_to_max(&g16[i], &cpu[i]);
                let e32 = rel_to_max(&g32[i], &cpu[i]);
                println!("FP16 {name} {what}: fp16 err {e16:.2e}, f32 err {e32:.2e} (rel. to max)");
                assert!(e16 < 5e-3, "{name} {what}: fp16 error {e16}");
                assert!(e32 < 1e-5, "{name} {what}: f32 error {e32}");
                assert_ne!(
                    bits(&g16[i]),
                    bits(&g32[i]),
                    "{name} {what}: fp16 path gave the f32 result"
                );
                assert_eq!(bits(&g32[i]), bits(&g32_again[i]), "{name} {what}");
            }
        }
    }

    /// The forward product equals the f32 product of the fp16-rounded operands up to f32
    /// summation error: the conversion is the only approximation.
    #[test]
    fn fp16_forward_is_the_product_of_rounded_operands() {
        for (name, a, b, op) in cases() {
            let want = op(&rounded(&a), &rounded(&b)).to_vec();
            let got = with_matmul_precision(MatmulPrecision::F16, || {
                op(&on_gpu(&a), &on_gpu(&b)).to_vec()
            });
            let e = rel_to_max(&got, &want);
            println!("FP16 {name}: vs rounded-operand f32 product {e:.2e}");
            assert!(e < 1e-5, "{name}: {e}");
        }
    }

    /// An activation above 65,504 overflows to infinity in an fp16 GEMM (the f32 path is
    /// finite): what loss scaling must avoid in gradients and a model must avoid in activations.
    #[test]
    fn fp16_overflow_gives_infinity() {
        let a = Tensor::from_vec(vec![1e5, 1.0, 2.0, 3.0], &[2, 2]).to(GPU);
        let b = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).to(GPU);
        let f32_out = a.matmul(&b).to_vec();
        assert!(f32_out.iter().all(|x| x.is_finite()));
        let f16_out = with_matmul_precision(MatmulPrecision::F16, || a.matmul(&b).to_vec());
        assert!(f16_out[0].is_infinite(), "{f16_out:?}");
        assert_eq!(&f16_out[2..], &[2.0, 3.0]);
    }
}
