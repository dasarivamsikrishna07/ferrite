//! The `ops` kernel wrappers that ferrite-core's autograd does not exercise (its GPU parity tests
//! in ferrite-core/tests/cuda.rs cover the rest): the fused AdamW update, the f64 sums of squares,
//! in-place scaling, max over a dim, and the argument validation every wrapper does before
//! launching. Needs a CUDA GPU.
#![cfg(feature = "cuda")]

mod common;

use common::{compare, randn};
use ferrite_cuda::geom::Geom;
use ferrite_cuda::ops::{
    AdamWStep, BinaryOp, EmbeddingGroups, Targets, f64_values, sum_scratch_len,
};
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

/// Several gradients' Σx² into one f64 buffer, read back with one copy: each slot equals the
/// serial f64 sum to rounding, an empty tensor gives 0, and NaN / infinity come through.
#[test]
fn per_tensor_sums_of_squares_in_one_buffer() {
    let (s, k) = setup();
    let mut inputs: Vec<Vec<f32>> = [1usize, 0, 777, 65_537, 1 << 20]
        .iter()
        .map(|&n| randn(n, 0.0, 1.0, 7 + n as u64))
        .collect();
    let mut with_inf = randn(100, 0.0, 1.0, 3);
    with_inf[17] = f32::INFINITY;
    let mut with_nan = randn(100, 0.0, 1.0, 4);
    with_nan[3] = f32::NAN;
    inputs.push(with_inf);
    inputs.push(with_nan);
    let longest = inputs.iter().map(Vec::len).max().unwrap();
    let mut scratch = DeviceBuffer::<f32>::zeros(&s, sum_scratch_len(longest)).unwrap();
    let mut out = DeviceBuffer::<f32>::zeros(&s, Kernels::f64_slots_len(inputs.len())).unwrap();
    let bufs: Vec<_> = inputs
        .iter()
        .map(|x| DeviceBuffer::from_host(&s, x).unwrap())
        .collect();
    for (slot, b) in bufs.iter().enumerate() {
        k.sum_squares_slot(&s, b, &mut scratch, &mut out, slot)
            .unwrap();
    }
    let got = f64_values(&out.to_host(&s).unwrap());
    assert_eq!(got.len(), inputs.len());
    for (x, &g) in inputs.iter().zip(&got) {
        let want: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if want.is_nan() {
            assert!(g.is_nan(), "n={}: {g} vs NaN", x.len());
        } else if want.is_infinite() {
            assert_eq!(g, want, "n={}", x.len());
        } else {
            assert!(
                (g - want).abs() <= 1e-10 * want.max(1.0),
                "n={}: {g} vs {want}",
                x.len()
            );
        }
    }
    // the slot must fit
    assert!(
        k.sum_squares_slot(&s, &bufs[0], &mut scratch, &mut out, inputs.len())
            .is_err()
    );
}

#[test]
fn scale_in_place_is_the_cpu_product() {
    let (s, k) = setup();
    for n in [0usize, 1, 1000, 65_537] {
        let x = randn(n, 0.0, 2.0, n as u64);
        let mut d = DeviceBuffer::from_host(&s, &x).unwrap();
        k.scale_inplace(&s, &mut d, 0.37).unwrap();
        let want: Vec<f32> = x.iter().map(|v| v * 0.37).collect();
        assert_eq!(d.to_host(&s).unwrap(), want, "n={n}");
    }
}

/// max over a middle dim, against the CPU rule: the first maximum wins ties, the first NaN wins.
#[test]
fn max_dim_matches_the_cpu_rule() {
    let (s, k) = setup();
    let cpu = |x: &[f32], outer: usize, n: usize, inner: usize| {
        let (mut vals, mut idx) = (Vec::new(), Vec::new());
        for o in 0..outer {
            for i in 0..inner {
                let at = |j: usize| x[(o * n + j) * inner + i];
                let (mut best, mut bj) = (at(0), 0u32);
                for j in 1..n {
                    let v = at(j);
                    if !best.is_nan() && (v > best || v.is_nan()) {
                        best = v;
                        bj = j as u32;
                    }
                }
                vals.push(best);
                idx.push(bj);
            }
        }
        (vals, idx)
    };
    for &(outer, n, inner) in &[(1, 1, 1), (3, 5, 1), (2, 7, 3), (4, 1000, 5), (1, 3, 64)] {
        let mut x = randn(outer * n * inner, 0.0, 1.0, (outer * n + inner) as u64);
        // ties (a run of equal values) and NaNs at a few places
        for v in x.iter_mut().step_by(4) {
            *v = 0.5;
        }
        if x.len() > 10 {
            x[7] = f32::NAN;
            x[9] = f32::NAN;
        }
        let (want_v, want_i) = cpu(&x, outer, n, inner);
        let dx = DeviceBuffer::from_host(&s, &x).unwrap();
        let mut vals = DeviceBuffer::<f32>::zeros(&s, outer * inner).unwrap();
        let mut idx = DeviceBuffer::<u32>::zeros(&s, outer * inner).unwrap();
        k.max_dim(&s, &dx, outer, n, inner, &mut vals, &mut idx)
            .unwrap();
        let got_v = vals.to_host(&s).unwrap();
        assert_eq!(idx.to_host(&s).unwrap(), want_i, "[{outer},{n},{inner}]");
        for (g, w) in got_v.iter().zip(&want_v) {
            assert!(g == w || (g.is_nan() && w.is_nan()), "{g} vs {w}");
        }
    }
    // a zero-size reduction with outputs is refused
    let empty = DeviceBuffer::<f32>::zeros(&s, 0).unwrap();
    let mut v2 = DeviceBuffer::<f32>::zeros(&s, 2).unwrap();
    let mut i2 = DeviceBuffer::<u32>::zeros(&s, 2).unwrap();
    assert!(k.max_dim(&s, &empty, 2, 0, 1, &mut v2, &mut i2).is_err());
}
