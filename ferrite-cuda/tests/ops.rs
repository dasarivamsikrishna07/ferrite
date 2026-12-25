//! The `ops` kernel wrappers that ferrite-core's autograd does not exercise (its GPU parity tests
//! in ferrite-core/tests/cuda.rs cover the rest): the fused AdamW update, the f64 sum of squares,
//! and the argument validation every wrapper does before launching. Needs a CUDA GPU.
#![cfg(feature = "cuda")]

mod common;

use common::{compare, randn};
use ferrite_cuda::geom::Geom;
use ferrite_cuda::ops::{AdamWStep, BinaryOp, EmbeddingGroups, Targets, sum_scratch_len};
use ferrite_cuda::{Context, DeviceBuffer, Kernels, Stream};

fn setup() -> (Stream, Kernels) {
    let ctx = Context::new(0).unwrap_or_else(|e| panic!("the cuda feature needs a CUDA GPU: {e}"));
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    (s, k)
}

/// Five fused AdamW steps against the same update written out on the CPU (ferrite-nn's
/// `AdamW::step` formula), with weight decay.
#[test]
fn adamw_matches_the_cpu_update() {
    let (s, k) = setup();
    let n = 10_001;
    let mut w = randn(n, 0.0, 1.0, 1);
    let (mut m, mut v) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut dw = DeviceBuffer::from_host(&s, &w).unwrap();
    let mut dm = DeviceBuffer::<f32>::zeros(&s, n).unwrap();
    let mut dv = DeviceBuffer::<f32>::zeros(&s, n).unwrap();
    let (b1, b2, eps, wd, lr) = (0.9f32, 0.95f32, 1e-8f32, 0.1f32, 3e-3f32);
    for t in 1..=5 {
        let g = randn(n, 0.0, 0.5, 100 + t);
        let (bc1, bc2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
        for i in 0..n {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            w[i] -= lr * ((m[i] / bc1) / ((v[i] / bc2).sqrt() + eps) + wd * w[i]);
        }
        let dg = DeviceBuffer::from_host(&s, &g).unwrap();
        let h = AdamWStep {
            lr,
            beta1: b1,
            beta2: b2,
            eps,
            weight_decay: wd,
            bc1,
            bc2,
        };
        k.adamw(&s, &mut dw, &dg, &mut dm, &mut dv, &h).unwrap();
    }
    for (name, got, want) in [
        ("w", dw.to_host(&s).unwrap(), &w),
        ("m", dm.to_host(&s).unwrap(), &m),
        ("v", dv.to_host(&s).unwrap(), &v),
    ] {
        let e = compare(&got, want, 1e-6, 1e-5);
        println!(
            "PARITY adamw {name}: max_abs={:.3e} max_rel={:.3e}",
            e.max_abs, e.max_rel
        );
        assert_eq!(e.failures, 0, "adamw {name}");
    }
}

#[test]
fn sum_of_squares_in_f64() {
    let (s, k) = setup();
    for n in [1usize, 1000, 1 << 20] {
        let x = randn(n, 0.0, 1.0, n as u64);
        let want: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let dx = DeviceBuffer::from_host(&s, &x).unwrap();
        let mut scratch = DeviceBuffer::<f32>::zeros(&s, sum_scratch_len(n)).unwrap();
        let mut out = DeviceBuffer::<f32>::zeros(&s, 1).unwrap();
        k.sum_squares(&s, &dx, &mut scratch, &mut out).unwrap();
        let got = f64::from(out.to_host(&s).unwrap()[0]);
        assert!((got - want).abs() <= 1e-6 * want, "n={n}: {got} vs {want}");
    }
}

#[test]
fn wrappers_reject_bad_arguments() {
    let (s, k) = setup();
    let a = DeviceBuffer::<f32>::zeros(&s, 6).unwrap();
    let b = DeviceBuffer::<f32>::zeros(&s, 3).unwrap();
    let mut out = DeviceBuffer::<f32>::zeros(&s, 5).unwrap();
    // output length disagrees with the broadcast shape
    let geom = Geom::binary(&[2, 3], &[3], &[2, 3]).unwrap();
    assert!(
        k.binary(&s, BinaryOp::Add, &a, &b, &geom, &mut out)
            .is_err()
    );
    // targets outside the vocabulary, and the ignore index is accepted
    assert!(Targets::upload(&s, &[0, 7], 5, None).is_err());
    let t = Targets::upload(&s, &[0, 7], 5, Some(7)).unwrap();
    assert_eq!((t.rows(), t.n_valid(), t.vocab()), (2, 1, 5));
    // embedding ids outside the table
    assert!(EmbeddingGroups::upload(&s, &[1, 9], 4).is_err());
    // softmax rows must divide the buffer
    let mut o6 = DeviceBuffer::<f32>::zeros(&s, 6).unwrap();
    assert!(k.softmax_forward(&s, &a, 4, 1.0, 0, &mut o6).is_err());
}
