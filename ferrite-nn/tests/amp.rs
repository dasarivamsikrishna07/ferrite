//! Mixed precision (M8): unscale-and-clip ([`clip_grad_norm_scaled`]) on the CPU, and, with the
//! `cuda` feature on a GPU, fp16 GEMMs on whole models: the tiny GPT-2 and Llama-style PyTorch
//! goldens, and short training runs whose losses are compared with f32 training.
//!
//! Tolerances (fp16 rounds each GEMM operand to 11 significant bits, relative error ≤ 2⁻¹¹):
//!
//! - golden forward loss: within 1e-2 of PyTorch's f32 loss (≈ 0.2% of 5.2); measured values
//!   are printed;
//! - golden gradients: within 2e-2 of each tensor's largest PyTorch value (the f32 GPU path holds
//!   1e-4);
//! - training: every step's loss within 2e-2 (absolute, losses ≈ 3.6) of the f32 GPU run over 30
//!   steps, and the final loss within 1e-2.

use ferrite_core::Tensor;
use ferrite_nn::{LossScaler, clip_grad_norm, clip_grad_norm_scaled};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn leaves(seed: u64) -> Vec<Tensor> {
    [&[6, 5][..], &[11], &[3, 4, 2]]
        .iter()
        .enumerate()
        .map(|(i, s)| Tensor::randn(s, 0.5, seed + i as u64).requires_grad())
        .collect()
}

/// Gradients of a loss scaled by a power of two, unscaled and clipped in one pass, are
/// bit-identical to the unscaled gradients clipped by `clip_grad_norm` (power-of-two scaling is
/// exact), with and without clipping; scale 1 is `clip_grad_norm` itself.
#[test]
fn unscale_and_clip_equals_clip_of_the_unscaled_gradients() {
    for (max_norm, scale) in [(0.5f32, 1024.0f32), (1e9, 65_536.0), (0.5, 1.0), (2.0, 8.0)] {
        let (a, b) = (leaves(1), leaves(1));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let g = Tensor::randn(x.shape(), 1.5, 40 + i as u64).to_vec();
            x.set_grad(g.iter().map(|v| v * scale).collect());
            y.set_grad(g);
        }
        let n_scaled = clip_grad_norm_scaled(&a, max_norm, scale).unwrap();
        let n_plain = clip_grad_norm(&b, max_norm).unwrap();
        assert_eq!(n_scaled.to_bits(), n_plain.to_bits(), "norm, scale {scale}");
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(bits(&x.grad().unwrap()), bits(&y.grad().unwrap()));
        }
    }
}

/// Non-finite scaled gradients (an fp16 overflow) are refused and left untouched, and so is an
/// f32 overflow of the scaled norm.
#[test]
fn unscale_and_clip_refuses_non_finite_gradients() {
    let p = leaves(5);
    for (i, t) in p.iter().enumerate() {
        let mut g = vec![1.0f32; t.numel()];
        if i == 2 {
            g[3] = f32::INFINITY;
        }
        t.set_grad(g);
    }
    let before: Vec<Vec<u32>> = p.iter().map(|t| bits(&t.grad().unwrap())).collect();
    let e = clip_grad_norm_scaled(&p, 1.0, 4096.0).expect_err("infinite gradient");
    assert_eq!(e.params, vec![2]);
    for (t, b) in p.iter().zip(&before) {
        assert_eq!(&bits(&t.grad().unwrap()), b);
    }
    let big = leaves(9);
    for t in &big {
        t.set_grad(vec![3e38; t.numel()]);
    }
    let e = clip_grad_norm_scaled(&big, 1.0, 2.0).expect_err("f32 overflow of the norm");
    assert_eq!(e.params, vec![0, 1, 2]);
    let r = std::panic::catch_unwind(|| clip_grad_norm_scaled(&leaves(1), 1.0, 0.0));
    assert!(r.is_err(), "a zero scale is a bug");
}

#[test]
fn scaler_starts_at_the_pytorch_default() {
    let s = LossScaler::new(
        LossScaler::DEFAULT_INIT,
        LossScaler::DEFAULT_GROWTH_INTERVAL,
    )
    .unwrap();
    assert_eq!(s.scale(), 65_536.0);
    assert_eq!(s.growth_interval(), 2000);
}

#[cfg(feature = "cuda")]
mod gpu {
    use std::path::PathBuf;

    use super::*;
    use ferrite_core::safetensors::SafeTensors;
    use ferrite_core::{Device, MatmulPrecision, with_matmul_precision};
    use ferrite_nn::{AdamW, Arch, Config, Gpt, Module, ScaleChange, cosine_lr};

    const GPU: Device = Device::Cuda(0);

    fn golden(name: &str) -> SafeTensors {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../reference/golden")
            .join(name);
        assert!(p.exists(), "golden file {} is missing", p.display());
        SafeTensors::load(&p).expect("readable golden file")
    }

    const GPT_TINY: Config = Config {
        vocab_size: 37,
        ctx_len: 8,
        n_embd: 16,
        n_head: 2,
        n_layer: 2,
        arch: Arch::GPT2,
    };

    const LLAMA_TINY: Config = Config {
        vocab_size: 37,
        ctx_len: 8,
        n_embd: 16,
        n_head: 4,
        n_layer: 2,
        arch: Arch {
            n_kv_head: Some(2),
            ..Arch::LLAMA
        },
    };

    /// The PyTorch golden model on the GPU with fp16 GEMMs; the loss is scaled by 1024 for the
    /// backward pass and the gradients divided by it, as a training step does.
    fn check_fp16_against_pytorch(file: &str, cfg: Config) {
        let st = golden(file);
        let model = Gpt::new(cfg, 0);
        for (name, t) in model.parameters() {
            let v = st.values(&format!("p.{name}")).unwrap();
            t.update_data(|d| d.copy_from_slice(v));
        }
        model.move_to(GPU);
        let to_ids = |n: &str| {
            st.values(n)
                .unwrap()
                .iter()
                .map(|&x| x as usize)
                .collect::<Vec<_>>()
        };
        let (ids, targets) = (to_ids("in0"), to_ids("in1"));
        let scale = 1024.0f32;
        let loss = with_matmul_precision(MatmulPrecision::F16, || {
            let loss = model.loss(&ids, &targets, 2, 8);
            loss.scale(scale).backward();
            loss.item()
        });
        let want = st.values("out").unwrap()[0];
        let dl = (loss - want).abs();
        let mut worst = 0.0f32;
        for (name, p) in model.parameters() {
            let g: Vec<f32> = p.grad().unwrap().iter().map(|x| x / scale).collect();
            let w = st.values(&format!("grad.p.{name}")).unwrap();
            let m = w.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
            for (a, b) in g.iter().zip(w) {
                assert!(a.is_finite(), "{file} {name}: {a}");
                worst = worst.max((a - b).abs() / m);
            }
        }
        println!(
            "FP16 golden {file}: loss {loss:.6} vs pytorch {want:.6} (|d| {dl:.2e}, tol 1e-2), \
             worst grad err {worst:.2e} rel. to tensor max (tol 2e-2)"
        );
        assert!(dl < 1e-2, "{file}: loss {loss} vs {want}");
        assert!(worst < 2e-2, "{file}: gradient error {worst}");
    }

    #[test]
    fn gpt_tiny_matches_pytorch_with_fp16_gemms() {
        check_fp16_against_pytorch("gpt_tiny.safetensors", GPT_TINY);
    }

    #[test]
    fn llama_tiny_matches_pytorch_with_fp16_gemms() {
        check_fp16_against_pytorch("llama_tiny.safetensors", LLAMA_TINY);
    }

    fn batch(step: u64, cfg: &Config) -> (Vec<usize>, Vec<usize>) {
        let (b, t) = (4, cfg.ctx_len);
        let v = cfg.vocab_size as u64;
        let ids: Vec<usize> = (0..b * (t + 1))
            .map(|i| ((i as u64 * 7 + step * 13 + (i as u64 * i as u64) % 5) % v) as usize)
            .collect();
        ids.chunks(t + 1)
            .flat_map(|c| c[..t].iter().copied().zip(c[1..].iter().copied()))
            .unzip()
    }

    /// `steps` steps on the GPU; with `fp16`, fp16 GEMMs and dynamic loss scaling (initial
    /// scale `init`, doubling after `growth` finite steps). Returns the losses and the scale
    /// used at each step.
    fn train(cfg: Config, fp16: bool, init: f32, growth: u64, steps: u64) -> (Vec<f32>, Vec<f32>) {
        let model = Gpt::new(cfg, 5);
        model.move_to(GPU);
        let params = model.parameter_tensors();
        let mut opt = AdamW::new(&params, 0.1);
        let mut scaler = LossScaler::new(init, growth).unwrap();
        let (mut losses, mut scales) = (Vec::new(), Vec::new());
        let precision = if fp16 {
            MatmulPrecision::F16
        } else {
            MatmulPrecision::F32
        };
        with_matmul_precision(precision, || {
            for step in 0..steps {
                let (x, y) = batch(step, &cfg);
                let loss = model.loss(&x, &y, 4, cfg.ctx_len);
                let s = if fp16 { scaler.scale() } else { 1.0 };
                loss.scale(s).backward();
                let lr = cosine_lr(step, 3, steps, 3e-3, 3e-4);
                match clip_grad_norm_scaled(&params, 1.0, s) {
                    Ok(_) => {
                        opt.step(&params, lr);
                        scaler.update(true);
                    }
                    Err(_) => {
                        assert!(fp16, "f32 training gave non-finite gradients");
                        assert_ne!(scaler.update(false), ScaleChange::AtFloor);
                    }
                }
                params.iter().for_each(|p| p.zero_grad());
                losses.push(loss.item());
                scales.push(s);
            }
        });
        (losses, scales)
    }

    /// fp16 training tracks f32 training step by step on tiny GPT-2 and Llama-style models.
    #[test]
    fn fp16_training_tracks_f32_training() {
        let llama = Config {
            vocab_size: 64,
            ctx_len: 16,
            n_embd: 32,
            n_head: 4,
            n_layer: 2,
            arch: Arch {
                n_kv_head: Some(2),
                ..Arch::LLAMA
            },
        };
        let gpt = Config {
            arch: Arch::GPT2,
            ..llama
        };
        for (name, cfg) in [("llama", llama), ("gpt2", gpt)] {
            let (l32, _) = train(cfg, false, 1.0, 10, 30);
            let (l16, scales) = train(cfg, true, 1024.0, 10, 30);
            let worst = l32
                .iter()
                .zip(&l16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "FP16 training {name}: f32 losses {:.4}..{:.4}, fp16 {:.4}..{:.4}, worst step \
                 |d| {worst:.2e} (tol 2e-2), final |d| {:.2e} (tol 1e-2); scales {scales:?}",
                l32[0],
                l32[29],
                l16[0],
                l16[29],
                (l32[29] - l16[29]).abs()
            );
            assert!(worst < 2e-2, "{name}: {l32:?} vs {l16:?}");
            assert!((l32[29] - l16[29]).abs() < 1e-2, "{name}");
            assert!(
                l16[29] < l16[0] - 0.3,
                "{name}: the fp16 loss must fall: {l16:?}"
            );
            assert!(
                scales.contains(&2048.0),
                "{name}: the scale grows: {scales:?}"
            );
        }
    }

    /// An initial scale far too large overflows fp16 in the backward pass: those steps are
    /// skipped (weights untouched) and the scale halves until the gradients are finite, after
    /// which training proceeds normally.
    #[test]
    fn too_large_a_scale_is_halved_until_finite() {
        let cfg = Config {
            vocab_size: 64,
            ctx_len: 16,
            n_embd: 32,
            n_head: 4,
            n_layer: 2,
            arch: Arch::LLAMA,
        };
        let (losses, scales) = train(cfg, true, LossScaler::MAX_SCALE, 4, 24);
        println!("FP16 overflow recovery: scales {scales:?}, losses {losses:?}");
        let first_kept = scales
            .windows(2)
            .position(|w| w[1] >= w[0])
            .expect("the scale stops halving");
        assert!(
            first_kept >= 1,
            "2^24 must overflow at least once: {scales:?}"
        );
        for w in scales[..=first_kept].windows(2) {
            assert_eq!(w[1], w[0] * 0.5, "{scales:?}");
        }
        assert!(losses.last().unwrap() < &losses[0], "{losses:?}");
    }

    /// The scaled unscale-and-clip gives the same result on the GPU as on the CPU.
    #[test]
    fn unscale_and_clip_on_the_device() {
        let cpu = leaves(21);
        let gpu = leaves(21);
        for t in &gpu {
            t.move_to(GPU);
        }
        for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
            let grad: Vec<f32> = Tensor::randn(c.shape(), 3.0, 60 + i as u64)
                .to_vec()
                .iter()
                .map(|x| x * 512.0)
                .collect();
            c.set_grad(grad.clone());
            g.set_grad(grad);
        }
        let nc = clip_grad_norm_scaled(&cpu, 1.0, 512.0).unwrap();
        let ng = clip_grad_norm_scaled(&gpu, 1.0, 512.0).unwrap();
        assert!(nc > 1.0);
        assert!((nc - ng).abs() <= 1e-6 * nc, "{nc} vs {ng}");
        for (c, g) in cpu.iter().zip(&gpu) {
            for (a, b) in g.grad().unwrap().iter().zip(c.grad().unwrap()) {
                assert!((a - b).abs() <= 1e-6 * b.abs() + 1e-9, "{a} vs {b}");
            }
        }
    }
}
