//! Device tensors on a CUDA GPU (feature `cuda`; needs a GPU): every op with a GPU implementation
//! is run on CPU leaves and on GPU copies of them, and the forward output, the loss and every
//! input gradient are compared. The loss is Σ f(inputs) ⊙ R with a fixed random R, so each output
//! element gets its own upstream gradient (as in gradcheck.rs). Also: transfers, mixed-device
//! graphs, device errors, in-place detection, accumulation and empty tensors on the GPU.
//!
//! Tolerances are stated per case: `|gpu − cpu| ≤ atol + rtol·|cpu|`. Elementwise arithmetic is
//! close to bit-exact (the kernels are compiled without FMA contraction); transcendental
//! functions differ by a few ulp (CUDA's `expf`/`tanhf` vs Rust's); reductions and GEMMs sum in a
//! different order. Each case prints its worst error relative to what it allows.
#![cfg(feature = "cuda")]

use ferrite_core::{AutogradError, Device, DeviceError, Tensor, no_grad};

const GPU: Device = Device::Cuda(0);

/// Worst `|got − want| / (atol + rtol·|want|)`; panics above 1. NaN must match NaN and
/// infinities must be equal.
fn close(what: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() || g.is_nan() {
            assert!(w.is_nan() && g.is_nan(), "{what}[{i}]: gpu {g} vs cpu {w}");
            continue;
        }
        if w.is_infinite() || g.is_infinite() {
            assert_eq!(g, w, "{what}[{i}]");
            continue;
        }
        let allowed = atol + rtol * w.abs();
        let err = (g - w).abs();
        assert!(
            err <= allowed,
            "{what}[{i}]: gpu {g} vs cpu {w} (err {err:e} > {allowed:e})"
        );
        worst = worst.max(err / allowed);
    }
    worst
}

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 1.0, seed)
}

/// Values mapped elementwise (to build inputs in an op's domain).
fn map(t: &Tensor, f: impl Fn(f32) -> f32) -> Tensor {
    Tensor::from_vec(t.to_vec().into_iter().map(f).collect(), t.shape())
}

fn leaf_on(t: &Tensor, device: Device) -> Tensor {
    let x = t.detach();
    x.move_to(device);
    x.set_requires_grad(true);
    x
}

/// Run `f` on CPU and GPU leaves holding `inputs`; compare output, loss and gradients.
fn parity(name: &str, inputs: &[Tensor], atol: f32, rtol: f32, f: &dyn Fn(&[Tensor]) -> Tensor) {
    let cpu: Vec<Tensor> = inputs.iter().map(|t| leaf_on(t, Device::Cpu)).collect();
    let gpu: Vec<Tensor> = inputs.iter().map(|t| leaf_on(t, GPU)).collect();
    for t in &gpu {
        assert_eq!(t.device(), GPU);
    }
    let out_c = f(&cpu);
    let out_g = f(&gpu);
    assert_eq!(out_g.device(), GPU, "{name}: output not on the GPU");
    assert_eq!(out_g.shape(), out_c.shape(), "{name}: output shape");
    let r = randn(out_c.shape(), 7);
    let loss_c = out_c.mul(&r).sum();
    let loss_g = out_g.mul(&r.to(GPU)).sum();
    let mut worst = close(
        &format!("{name}/out"),
        &out_g.to_vec(),
        &out_c.to_vec(),
        atol,
        rtol,
    );
    let scale: f32 = out_c.to_vec().iter().map(|x| x.abs()).sum::<f32>().max(1.0);
    worst = worst.max(close(
        &format!("{name}/loss"),
        &[loss_g.item()],
        &[loss_c.item()],
        atol * scale,
        rtol,
    ));
    loss_c.backward();
    loss_g.backward();
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        let gc = c
            .grad()
            .unwrap_or_else(|| panic!("{name}: no cpu grad {i}"));
        let gg = g
            .grad()
            .unwrap_or_else(|| panic!("{name}: no gpu grad {i}"));
        worst = worst.max(close(&format!("{name}/grad{i}"), &gg, &gc, atol, rtol));
    }
    eprintln!("{name:>34}: worst error / allowed {worst:.3}");
}

#[test]
fn elementwise_ops_with_broadcasting() {
    let shapes: &[(&[usize], &[usize])] = &[
        (&[3, 4], &[3, 4]),
        (&[2, 3, 4], &[4]),
        (&[3, 1], &[1, 4]),
        (&[2, 1, 4], &[3, 1]),
        (&[4], &[2, 3, 4]),
        (&[2, 3, 4], &[1]),
        (&[5, 1, 3, 1], &[1, 2, 1, 6]),
        (&[64, 128, 96], &[96]), // a [B,T,C] + [C] bias at a less toy size
    ];
    for (k, &(sa, sb)) in shapes.iter().enumerate() {
        let a = randn(sa, 10 + k as u64);
        let b = randn(sb, 40 + k as u64);
        let pos = map(&b, |x| x.abs() + 0.5); // keep divisors away from 0
        let ins = [a.clone(), b.clone()];
        parity(&format!("add {sa:?} {sb:?}"), &ins, 1e-6, 1e-6, &|t| {
            t[0].add(&t[1])
        });
        parity(&format!("sub {sa:?} {sb:?}"), &ins, 1e-6, 1e-6, &|t| {
            t[0].sub(&t[1])
        });
        parity(&format!("mul {sa:?} {sb:?}"), &ins, 1e-6, 1e-6, &|t| {
            t[0].mul(&t[1])
        });
        let ins = [a, pos];
        parity(&format!("div {sa:?} {sb:?}"), &ins, 1e-6, 1e-5, &|t| {
            t[0].div(&t[1])
        });
    }
}

/// (name, input, atol, op)
type UnaryCase<'a> = (&'a str, &'a Tensor, f32, &'a dyn Fn(&[Tensor]) -> Tensor);

#[test]
fn unary_ops() {
    let x = randn(&[7, 13], 3);
    let wide = map(&randn(&[1000], 4), |v| 4.0 * v);
    let pos = map(&randn(&[7, 13], 5), |v| v.abs() + 0.1);
    let cases: &[UnaryCase] = &[
        ("exp", &x, 1e-6, &|t| t[0].exp()),
        ("log", &pos, 1e-6, &|t| t[0].log()),
        ("relu", &x, 0.0, &|t| t[0].relu()),
        ("sigmoid", &wide, 1e-6, &|t| t[0].sigmoid()),
        ("tanh", &wide, 1e-6, &|t| t[0].tanh()),
        ("neg", &x, 0.0, &|t| t[0].neg()),
        ("sqrt", &pos, 1e-6, &|t| t[0].sqrt()),
        ("gelu", &wide, 1e-6, &|t| t[0].gelu()),
        ("silu", &wide, 1e-6, &|t| t[0].silu()),
        ("scale", &x, 0.0, &|t| t[0].scale(-0.37)),
    ];
    for &(name, input, atol, f) in cases {
        parity(name, std::slice::from_ref(input), atol, 2e-5, f);
    }
}

#[test]
fn reductions() {
    let x = randn(&[3, 4, 5], 11);
    parity("sum", std::slice::from_ref(&x), 1e-5, 1e-6, &|t| t[0].sum());
    parity("mean", std::slice::from_ref(&x), 1e-6, 1e-6, &|t| {
        t[0].mean()
    });
    let big = randn(&[1 << 20], 12);
    parity("sum 1M", std::slice::from_ref(&big), 1e-3, 1e-6, &|t| {
        t[0].sum()
    });
    for dim in 0..3 {
        for keep in [false, true] {
            let s = std::slice::from_ref(&x);
            parity(&format!("sum_dim {dim} {keep}"), s, 1e-6, 1e-6, &move |t| {
                t[0].sum_dim(dim, keep)
            });
            parity(
                &format!("mean_dim {dim} {keep}"),
                s,
                1e-6,
                1e-6,
                &move |t| t[0].mean_dim(dim, keep),
            );
        }
    }
}

#[test]
fn matmuls_via_cublas() {
    // (a shape, b shape); errors scale with the contraction length, hence the tolerances
    let cases: &[(&[usize], &[usize])] = &[
        (&[5, 7], &[7, 3]),
        (&[1, 1], &[1, 1]),
        (&[2, 5, 7], &[7, 3]),          // shared weight: a Linear on [B, T, C]
        (&[2, 3, 5, 7], &[2, 3, 7, 4]), // batched: attention
        (&[33, 65], &[65, 17]),
        (&[8, 64, 96], &[96, 128]),
    ];
    for (k, &(sa, sb)) in cases.iter().enumerate() {
        let ins = [randn(sa, 60 + k as u64), randn(sb, 70 + k as u64)];
        parity(&format!("matmul {sa:?} {sb:?}"), &ins, 2e-4, 1e-4, &|t| {
            t[0].matmul(&t[1])
        });
    }
    for (k, &(sa, sb)) in [(&[5usize, 7][..], &[6usize, 7][..]), (&[2, 5, 7], &[11, 7])]
        .iter()
        .enumerate()
    {
        let ins = [randn(sa, 80 + k as u64), randn(sb, 90 + k as u64)];
        parity(&format!("matmul_t {sa:?} {sb:?}"), &ins, 2e-4, 1e-4, &|t| {
            t[0].matmul_t(&t[1])
        });
    }
}

#[test]
fn layout_ops() {
    let x = randn(&[2, 3, 4, 5], 21);
    let s = std::slice::from_ref(&x);
    parity("permute", s, 0.0, 0.0, &|t| t[0].permute(&[2, 0, 3, 1]));
    parity("transpose", s, 0.0, 0.0, &|t| t[0].transpose(1, 3));
    parity("reshape", s, 0.0, 0.0, &|t| t[0].reshape(&[6, 20]));
    for dim in 0..4 {
        parity(&format!("narrow {dim}"), s, 0.0, 0.0, &move |t| {
            t[0].narrow(dim, 1, 1)
        });
    }
    let parts = [
        randn(&[2, 3, 4], 22),
        randn(&[2, 1, 4], 23),
        randn(&[2, 5, 4], 24),
    ];
    parity("concat dim 1", &parts, 0.0, 0.0, &|t| {
        Tensor::concat(&[&t[0], &t[1], &t[2]], 1)
    });
    let rows = [randn(&[2, 3], 25), randn(&[4, 3], 26)];
    parity("concat dim 0", &rows, 0.0, 0.0, &|t| {
        Tensor::concat(&[&t[0], &t[1]], 0)
    });
    let kv = randn(&[2, 2, 5, 4], 27);
    parity(
        "repeat_interleave",
        std::slice::from_ref(&kv),
        0.0,
        0.0,
        &|t| t[0].repeat_interleave(1, 3),
    );
}

#[test]
fn softmax_and_norms() {
    let x = randn(&[4, 7], 31);
    parity("softmax", std::slice::from_ref(&x), 1e-7, 1e-5, &|t| {
        t[0].softmax()
    });
    // GPT-2's vocabulary width. Here the CPU kernel is the less exact side: it sums 50,304 terms
    // in one serial f32 loop (error bound ~ n·2⁻²⁴ ≈ 3e-3 relative), the GPU in a tree. So the
    // CPU comparison gets a loose relative bound (the first T4 runs measured up to 3.7e-4) and
    // `wide_softmax_matches_an_f64_reference` holds the GPU to a tight one.
    let wide = map(&randn(&[4, 50304], 32), |v| 3.0 * v);
    parity(
        "softmax [4, 50304]",
        std::slice::from_ref(&wide),
        1e-8,
        1e-3,
        &|t| t[0].softmax(),
    );
    let att = randn(&[2, 3, 9, 9], 33);
    parity(
        "causal_softmax",
        std::slice::from_ref(&att),
        1e-7,
        1e-5,
        &|t| t[0].causal_softmax(0.3),
    );
    for (k, &(rows, c)) in [(6usize, 7usize), (64, 768), (3, 1025)].iter().enumerate() {
        let ins = [
            map(&randn(&[rows, c], 34 + k as u64), |v| 2.0 * v + 0.5),
            map(&randn(&[c], 44 + k as u64), |v| 1.0 + 0.1 * v),
            randn(&[c], 54 + k as u64),
        ];
        parity(
            &format!("layernorm [{rows}, {c}]"),
            &ins,
            2e-5,
            1e-4,
            &|t| t[0].layernorm(&t[1], &t[2], 1e-5),
        );
        parity(
            &format!("rmsnorm [{rows}, {c}]"),
            &ins[..2],
            2e-5,
            1e-4,
            &|t| t[0].rmsnorm(&t[1], 1e-5),
        );
    }
}

/// Softmax over the GPT-2 vocabulary width on the GPU, output and gradient, against the same
/// computation in f64 on the host (§7.1 of docs/guide/07-gpu.md found the CPU's serial sum to be
/// the inexact side at this width).
#[test]
fn wide_softmax_matches_an_f64_reference() {
    let (rows, cols) = (4, 50304);
    let x = map(&randn(&[rows, cols], 32), |v| 3.0 * v);
    let r = randn(&[rows, cols], 7);
    let xg = leaf_on(&x, GPU);
    let y = xg.softmax();
    y.mul(&r.to(GPU)).sum().backward();
    let (xv, rv) = (x.to_vec(), r.to_vec());
    let (mut want_y, mut want_g) = (Vec::new(), Vec::new());
    for row in 0..rows {
        let xs = &xv[row * cols..(row + 1) * cols];
        let rs = &rv[row * cols..(row + 1) * cols];
        let m = xs
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
        let e: Vec<f64> = xs.iter().map(|&v| (f64::from(v) - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let s: Vec<f64> = e.iter().map(|v| v / z).collect();
        let dot: f64 = s.iter().zip(rs).map(|(s, &r)| s * f64::from(r)).sum();
        want_y.extend(s.iter().map(|&v| v as f32));
        want_g.extend(
            s.iter()
                .zip(rs)
                .map(|(s, &r)| (s * (f64::from(r) - dot)) as f32),
        );
    }
    let wy = close("wide softmax vs f64", &y.to_vec(), &want_y, 1e-9, 1e-5);
    let wg = close(
        "wide softmax grad vs f64",
        &xg.grad().unwrap(),
        &want_g,
        5e-8,
        1e-5,
    );
    eprintln!("wide softmax vs f64: worst error / allowed: out {wy:.3}, grad {wg:.3}");
}

#[test]
fn rope() {
    let x = randn(&[2, 3, 5, 8], 41);
    let s = std::slice::from_ref(&x);
    parity("rope", s, 1e-6, 1e-5, &|t| t[0].rope(10000.0, 0));
    parity("rope pos0 3, base 100", s, 1e-6, 1e-5, &|t| {
        t[0].rope(100.0, 3)
    });
}

#[test]
fn embedding_and_cross_entropy() {
    let table = randn(&[11, 6], 51);
    let ids = [3usize, 0, 3, 10, 7, 3, 0, 1];
    parity(
        "embedding (repeated ids)",
        std::slice::from_ref(&table),
        0.0,
        1e-6,
        &|t| t[0].embedding(&ids, &[2, 4]),
    );
    let logits = map(&randn(&[8, 37], 52), |v| 3.0 * v);
    let targets = [0usize, 36, 5, 5, 17, 2, 30, 11];
    parity(
        "cross_entropy",
        std::slice::from_ref(&logits),
        1e-7,
        1e-5,
        &|t| t[0].cross_entropy(&targets),
    );
    let masked = [0usize, usize::MAX, 5, usize::MAX, 17, 2, usize::MAX, 11];
    parity(
        "cross_entropy_masked",
        std::slice::from_ref(&logits),
        1e-7,
        1e-5,
        &|t| t[0].cross_entropy_masked(&masked, usize::MAX),
    );
    let vocab = map(&randn(&[4, 50257], 53), |v| 2.0 * v);
    let tv = [0usize, 50256, 1234, 7];
    parity(
        "cross_entropy [4, 50257]",
        std::slice::from_ref(&vocab),
        1e-9,
        3e-4,
        &|t| t[0].cross_entropy(&tv),
    );
}

#[test]
fn every_row_ignored_gives_nan_loss_and_zero_gradient_on_gpu() {
    let logits = leaf_on(&randn(&[3, 5], 54), GPU);
    let loss = logits.cross_entropy_masked(&[9, 9, 9], 9);
    assert!(loss.item().is_nan());
    loss.backward();
    assert_eq!(logits.grad().unwrap(), vec![0.0; 15]);
}

/// Causal attention exactly as the model builds it, and grouped-query attention with RoPE.
#[test]
fn attention_compositions() {
    let ins = [
        randn(&[2, 2, 6, 4], 61),
        randn(&[2, 2, 6, 4], 62),
        randn(&[2, 2, 6, 4], 63),
    ];
    parity("causal attention", &ins, 1e-5, 1e-4, &|t| {
        t[0].matmul(&t[1].transpose(2, 3))
            .causal_softmax(0.5)
            .matmul(&t[2])
    });
    let gqa = [
        randn(&[1, 4, 5, 6], 64),
        randn(&[1, 2, 5, 6], 65),
        randn(&[1, 2, 5, 6], 66),
    ];
    parity("gqa attention + rope", &gqa, 1e-5, 1e-4, &|t| {
        t[0].rope(10000.0, 0)
            .matmul(
                &t[1]
                    .rope(10000.0, 0)
                    .repeat_interleave(1, 2)
                    .transpose(2, 3),
            )
            .causal_softmax(1.0 / 6f32.sqrt())
            .matmul(&t[2].repeat_interleave(1, 2))
    });
}

/// One parameter used twice (the tied embedding / LM head): both gradients accumulate on the GPU.
#[test]
fn shared_parameter_accumulates() {
    let wte = randn(&[13, 8], 71);
    let ids = [1usize, 4, 4, 12, 0, 7];
    parity(
        "tied embedding + head",
        std::slice::from_ref(&wte),
        1e-5,
        1e-4,
        &|t| t[0].embedding(&ids, &[6]).matmul_t(&t[0]),
    );
}

#[test]
fn backward_twice_accumulates_and_zero_grad_clears() {
    let w = leaf_on(&randn(&[4, 3], 72), GPU);
    let x = randn(&[5, 4], 73).to(GPU);
    for _ in 0..2 {
        x.matmul(&w).gelu().sum().backward();
    }
    let wc = leaf_on(&w, Device::Cpu);
    let xc = x.to(Device::Cpu);
    for _ in 0..2 {
        xc.matmul(&wc).gelu().sum().backward();
    }
    close(
        "2x grad",
        &w.grad().unwrap(),
        &wc.grad().unwrap(),
        1e-5,
        1e-4,
    );
    w.zero_grad();
    assert!(w.grad().is_none());
}

#[test]
fn transfers_round_trip_and_keep_values() {
    let x = randn(&[3, 5], 81);
    let g = x.to(GPU);
    assert_eq!(g.device(), GPU);
    assert_eq!(g.to_vec(), x.to_vec());
    assert_eq!(g.to(Device::Cpu).to_vec(), x.to_vec());
    assert_eq!(g.try_to_vec().unwrap(), x.to_vec());
    // same device: the same tensor
    assert_eq!(g.to(GPU).id(), g.id());
    // detach and requires_grad stay on the device
    assert_eq!(g.detach().device(), GPU);
    assert_eq!(g.detach().requires_grad().device(), GPU);
    // item, set_grad, update_data
    let s = g.sum();
    assert!((s.item() - x.sum().item()).abs() < 1e-5);
    let p = leaf_on(&x, GPU);
    p.set_grad(vec![2.0; 15]);
    assert_eq!(p.grad().unwrap(), vec![2.0; 15]);
    let v0 = p.version();
    p.update_data(|d| d.iter_mut().for_each(|v| *v = 1.5));
    assert_eq!(p.version(), v0 + 1);
    assert_eq!(p.to_vec(), vec![1.5; 15]);
    assert!(format!("{p:?}").contains("device=cuda:0"));
    // moving a leaf moves its gradient
    p.move_to(Device::Cpu);
    assert_eq!(p.device(), Device::Cpu);
    assert_eq!(p.grad().unwrap(), vec![2.0; 15]);
}

/// A CPU parameter used on the GPU (and back): gradients flow through both transfers.
#[test]
fn mixed_device_graph() {
    let x = randn(&[4, 6], 82);
    let w = randn(&[6, 6], 83);
    let run = |dev_mid: Device| {
        let xl = leaf_on(&x, Device::Cpu);
        let wl = leaf_on(&w, Device::Cpu);
        let y = xl.to(dev_mid).matmul(&wl.to(dev_mid)).tanh();
        let loss = y.to(Device::Cpu).mul(&xl).sum();
        assert_eq!(loss.device(), Device::Cpu);
        loss.backward();
        (loss.item(), xl.grad().unwrap(), wl.grad().unwrap())
    };
    let (lc, gxc, gwc) = run(Device::Cpu);
    let (lg, gxg, gwg) = run(GPU);
    close("mixed loss", &[lg], &[lc], 1e-5, 1e-5);
    close("mixed grad x", &gxg, &gxc, 1e-5, 1e-4);
    close("mixed grad w", &gwg, &gwc, 1e-5, 1e-4);
}

#[test]
#[should_panic(expected = "different devices")]
fn mixing_devices_in_an_op_panics() {
    let a = randn(&[2, 2], 1);
    let b = a.to(GPU);
    let _ = a.add(&b);
}

/// The ops that were CPU-only until M7 step 3. Gradients are scattered back with repeated
/// indices, so the sums are exercised; values are copies, so everything is bit-exact.
#[test]
fn max_dim_index_select_and_gather() {
    let cases: [(&[usize], usize); 3] = [(&[5, 7], 1), (&[4, 6, 3], 1), (&[3, 4, 5], 0)];
    for (k, (shape, dim)) in cases.into_iter().enumerate() {
        let x = randn(shape, 200 + k as u64);
        for keep in [false, true] {
            parity(
                &format!("max_dim {shape:?} d{dim} keep={keep}"),
                std::slice::from_ref(&x),
                1e-6,
                1e-6,
                &|t| t[0].max_dim(dim, keep),
            );
        }
        assert_eq!(
            x.to(GPU).argmax_dim(dim),
            x.argmax_dim(dim),
            "argmax {shape:?}"
        );
    }
    // ties and NaN follow the CPU rule (first maximum, first NaN)
    let tied = Tensor::from_vec(
        vec![
            1.0,
            3.0,
            3.0,
            0.0,
            f32::NAN,
            2.0,
            f32::NAN,
            5.0,
            -0.0,
            0.0,
            -1.0,
            0.0,
        ],
        &[3, 4],
    );
    assert_eq!(tied.to(GPU).argmax_dim(1), tied.argmax_dim(1));
    assert_eq!(tied.to(GPU).argmax_dim(0), tied.argmax_dim(0));
    let (g, c) = (
        tied.to(GPU).max_dim(1, false).to_vec(),
        tied.max_dim(1, false).to_vec(),
    );
    assert!(
        g.iter()
            .zip(&c)
            .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
    );

    let x = randn(&[5, 3], 210);
    parity(
        "index_select d0 repeated",
        std::slice::from_ref(&x),
        1e-6,
        1e-6,
        &|t| t[0].index_select(0, &[4, 0, 4, 2, 4]),
    );
    let y = randn(&[2, 6, 3], 211);
    parity(
        "index_select d1",
        std::slice::from_ref(&y),
        1e-6,
        1e-6,
        &|t| t[0].index_select(1, &[5, 1, 1]),
    );
    parity(
        "index_select d2",
        std::slice::from_ref(&y),
        1e-6,
        1e-6,
        &|t| t[0].index_select(2, &[2, 2, 0, 1]),
    );
    let big = randn(&[1000, 64], 212);
    let ids: Vec<usize> = (0..300).map(|i| (i * 37) % 1000).collect();
    parity("index_select [1000,64] d0", &[big], 1e-6, 1e-6, &|t| {
        t[0].index_select(0, &ids)
    });
    let z = randn(&[3, 4], 213);
    parity("gather d1", std::slice::from_ref(&z), 1e-6, 1e-6, &|t| {
        t[0].gather(1, &[3, 3, 0, 1, 2, 2, 0, 0, 1, 3, 3, 3], &[3, 4])
    });
    let w = randn(&[4, 3], 214);
    parity("gather d0 smaller", &[w], 1e-6, 1e-6, &|t| {
        t[0].gather(0, &[3, 0, 3, 1, 1, 2], &[3, 2])
    });
    let v = randn(&[2, 5, 3], 215);
    parity("gather 3-d d1", &[v], 1e-6, 1e-6, &|t| {
        t[0].gather(1, &[4, 4, 0, 1, 1, 1, 2, 3, 4, 0, 0, 0], &[2, 2, 3])
    });
    // empty selections
    let e = randn(&[2, 3], 216).to(GPU);
    assert_eq!(e.index_select(1, &[]).shape(), &[2, 0]);
    assert_eq!(e.gather(0, &[], &[0, 3]).shape(), &[0, 3]);
    assert_eq!(
        Tensor::zeros(&[0, 3]).to(GPU).max_dim(1, false).shape(),
        &[0]
    );
}

#[test]
#[should_panic(expected = "has size 0")]
fn max_over_an_empty_dim_panics_on_gpu() {
    let _ = Tensor::zeros(&[3, 0]).to(GPU).max_dim(1, false);
}

/// The fused AdamW update on a GPU against the same call on the CPU, over several steps with
/// changing gradients and bias corrections: bit-identical.
#[test]
fn fused_adamw_matches_the_cpu_update() {
    use ferrite_core::AdamWHyper;
    let n = 4099;
    let w0 = randn(&[n], 300);
    let wc = w0.detach();
    let wg = w0.to(GPU);
    let (mc, vc) = (Tensor::zeros(&[n]), Tensor::zeros(&[n]));
    let (mg, vg) = (mc.to(GPU), vc.to(GPU));
    for t in 1..=6 {
        let g = randn(&[n], 300 + t).to_vec();
        wc.set_grad(g.clone());
        wg.set_grad(g);
        let h = AdamWHyper {
            lr: 3e-3,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            bc1: 1.0 - 0.9f32.powi(t as i32),
            bc2: 1.0 - 0.95f32.powi(t as i32),
        };
        let before = wg.version();
        wc.adamw_update(&mc, &vc, &h);
        wg.adamw_update(&mg, &vg, &h);
        assert_eq!(wg.version(), before + 1);
    }
    assert_eq!(wg.to_vec(), wc.to_vec(), "weights");
    assert_eq!(mg.to_vec(), mc.to_vec(), "m");
    assert_eq!(vg.to_vec(), vc.to_vec(), "v");
}

#[test]
fn gradient_norms_and_scaling_on_gpu() {
    let shapes: [&[usize]; 4] = [&[1], &[33, 17], &[0, 4], &[1 << 18]];
    let cpu: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| leaf_on(&randn(s, 400 + i as u64), Device::Cpu))
        .collect();
    let gpu: Vec<Tensor> = cpu.iter().map(|t| leaf_on(t, GPU)).collect();
    let no_grad_yet = leaf_on(&randn(&[3], 499), GPU);
    for (c, g) in cpu.iter().zip(&gpu) {
        let gr = randn(c.shape(), c.numel() as u64 + 1).to_vec();
        c.set_grad(gr.clone());
        g.set_grad(gr);
    }
    assert!(gpu[0].has_grad() && !no_grad_yet.has_grad());
    let gl: Vec<&Tensor> = gpu.iter().chain(std::iter::once(&no_grad_yet)).collect();
    let cl: Vec<&Tensor> = cpu.iter().collect();
    let want = ferrite_core::grad_squared_norms(&cl);
    let got = ferrite_core::grad_squared_norms(&gl);
    assert_eq!(got.len(), want.len() + 1);
    assert_eq!(got[want.len()], None, "a tensor without a gradient");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let (g, w) = (g.unwrap(), w.unwrap());
        assert!(
            (g - w).abs() <= 1e-10 * w.max(1.0),
            "tensor {i}: {g} vs {w}"
        );
    }
    // a NaN and an infinity come through as non-finite sums
    let mut bad = gpu[1].grad().unwrap();
    bad[5] = f32::NAN;
    gpu[1].set_grad(bad);
    let mut inf = gpu[3].grad().unwrap();
    inf[0] = f32::INFINITY;
    gpu[3].set_grad(inf);
    let got = ferrite_core::grad_squared_norms(&gl);
    assert!(got[1].unwrap().is_nan() && got[3].unwrap() == f64::INFINITY);
    assert!(got[0].unwrap().is_finite());
    // scaling in place is the CPU product
    let s = 0.123f32;
    cpu[0].scale_grad(s);
    gpu[0].scale_grad(s);
    no_grad_yet.scale_grad(s); // no gradient: a no-op
    assert_eq!(gpu[0].grad().unwrap(), cpu[0].grad().unwrap());
    assert!(!no_grad_yet.has_grad());
}

#[test]
#[should_panic(expected = "data(): the tensor is on cuda:0")]
fn borrowing_device_data_panics() {
    let g = randn(&[2], 1).to(GPU);
    let _ = g.data();
}

#[test]
fn move_to_is_for_leaves() {
    let x = leaf_on(&randn(&[2], 1), GPU);
    let y = x.scale(2.0);
    assert_eq!(y.try_move_to(Device::Cpu), Err(DeviceError::NotLeaf));
    assert!(matches!(
        x.try_to(Device::Cuda(99)),
        Err(DeviceError::Cuda { .. })
    ));
}

#[test]
fn in_place_updates_are_detected_on_gpu() {
    // w's gradient needs x, so changing x after the forward must make backward refuse (as on
    // the CPU, w itself is not saved: no gradient here depends on it)
    let w = leaf_on(&randn(&[3, 3], 91), GPU);
    let x = randn(&[2, 3], 92).to(GPU);
    let loss = x.matmul(&w).sum();
    x.update_data(|d| d[0] += 1.0);
    assert!(matches!(
        loss.try_backward(),
        Err(AutogradError::ModifiedInPlace { op: "matmul", .. })
    ));
}

#[test]
fn no_grad_records_nothing_on_gpu() {
    let w = leaf_on(&randn(&[3, 3], 93), GPU);
    let y = no_grad(|| w.matmul(&w).gelu());
    assert!(!y.is_tracked());
    assert_eq!(y.device(), GPU);
}

#[test]
fn empty_tensors_on_gpu() {
    let c = Tensor::zeros(&[0, 3]);
    let e = c.to(GPU);
    assert_eq!(e.add(&e).shape(), &[0, 3]);
    assert_eq!(e.sum().item(), 0.0);
    // same value as the CPU (0/0)
    assert_eq!(e.mean().item().is_nan(), c.mean().item().is_nan());
    assert_eq!(e.softmax().numel(), 0);
    // k = 0: an empty sum, so zeros
    let a = Tensor::zeros(&[2, 0]).to(GPU);
    let b = Tensor::zeros(&[0, 3]).to(GPU);
    assert_eq!(a.matmul(&b).to_vec(), vec![0.0; 6]);
    // gradients of empty leaves are empty
    let l = leaf_on(&Tensor::zeros(&[0, 4]), GPU);
    l.sum().backward();
    assert_eq!(l.grad().unwrap(), Vec::<f32>::new());
}

/// Running out of device memory inside an op panics with the op, the CUDA error, the size asked
/// for and what the driver had left (2^34 floats = 64 GiB, more than any GPU this runs on).
#[test]
#[should_panic(expected = "requested 17179869184 f32 (65536.0 MiB) on cuda:0")]
fn out_of_memory_in_an_op_says_how_much() {
    let x = Tensor::from_vec(vec![1.0; 1 << 4], &[1 << 4]).to(Device::Cuda(0));
    let _ = x.repeat_interleave(0, 1 << 30);
}
