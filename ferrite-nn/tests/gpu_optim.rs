//! AdamW and global-norm clipping with the parameters on a GPU (feature `cuda`; needs a GPU),
//! against the same optimizer on the CPU:
//!
//! - given identical gradients, the device update is bit-identical to the CPU update over several
//!   steps, including lazily allocated moments, a frozen parameter and per-parameter update
//!   counts;
//! - a whole tiny model trained on both devices stays within rounding of each other (forward and
//!   backward round differently on the GPU, the optimizer does not);
//! - non-finite gradients are refused on the device exactly as on the CPU, changing nothing;
//! - checkpoints: a GPU run's checkpoint loads on the CPU (and the reverse), and resuming on the
//!   GPU is bit-identical to never stopping.
#![cfg(feature = "cuda")]

use ferrite_core::{Device, Tensor};
use ferrite_nn::{AdamW, Arch, Config, Gpt, Module, checkpoint, clip_grad_norm, cosine_lr};

const GPU: Device = Device::Cuda(0);

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn leaves(shapes: &[&[usize]], device: Device) -> Vec<Tensor> {
    shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = Tensor::randn(s, 0.5, 10 + i as u64).requires_grad();
            t.move_to(device);
            t
        })
        .collect()
}

/// Identical parameters and gradients on both devices: weights, moments and update counts stay
/// bit-identical. Parameter 1 is frozen for the first steps (lazy moments, its own bias
/// correction), parameter 2 has no gradient on odd steps.
#[test]
fn device_update_is_bit_identical_given_the_same_gradients() {
    let shapes: [&[usize]; 4] = [&[7, 5], &[13], &[64, 33], &[1]];
    let cpu = leaves(&shapes, Device::Cpu);
    let gpu = leaves(&shapes, GPU);
    for (c, g) in cpu.iter().zip(&gpu) {
        assert_eq!(bits(&c.to_vec()), bits(&g.to_vec()));
    }
    cpu[1].set_requires_grad(false);
    gpu[1].set_requires_grad(false);
    let mut oc = AdamW::new(&cpu, 0.1);
    let mut og = AdamW::new(&gpu, 0.1);
    for step in 0..7u64 {
        if step == 3 {
            cpu[1].set_requires_grad(true);
            gpu[1].set_requires_grad(true);
        }
        for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
            if i == 2 && step % 2 == 1 {
                continue;
            }
            let grad = Tensor::randn(c.shape(), 0.3, 100 * step + i as u64).to_vec();
            c.set_grad(grad.clone());
            g.set_grad(grad);
        }
        // no clipping here: the norm is a sum, which the GPU orders differently
        let nc = clip_grad_norm(&cpu, f32::INFINITY).unwrap();
        let ng = clip_grad_norm(&gpu, f32::INFINITY).unwrap();
        assert!(
            (nc - ng).abs() <= 1e-6 * nc,
            "step {step}: norm {nc} vs {ng}"
        );
        let lr = cosine_lr(step, 2, 7, 1e-2, 1e-3);
        oc.step(&cpu, lr);
        og.step(&gpu, lr);
        for p in cpu.iter().chain(&gpu) {
            p.zero_grad();
        }
        for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
            assert_eq!(
                bits(&g.to_vec()),
                bits(&c.to_vec()),
                "step {step}: param {i}"
            );
            assert_eq!(g.device(), GPU);
        }
    }
    assert_eq!(og.param_steps(), oc.param_steps());
    assert_eq!(oc.param_steps(), &[7, 4, 4, 7]);
    let (mc, mg) = (oc.moments(), og.moments());
    for (i, ((cm, cv), (gm, gv))) in mc.iter().zip(&mg).enumerate() {
        assert_eq!(bits(gm), bits(cm), "m {i}");
        assert_eq!(bits(gv), bits(cv), "v {i}");
    }
}

#[test]
fn clipping_rescales_on_the_device() {
    let shapes: [&[usize]; 3] = [&[40, 40], &[40], &[3, 7]];
    let cpu = leaves(&shapes, Device::Cpu);
    let gpu = leaves(&shapes, GPU);
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        let grad = Tensor::randn(c.shape(), 2.0, 50 + i as u64).to_vec();
        c.set_grad(grad.clone());
        g.set_grad(grad);
    }
    let nc = clip_grad_norm(&cpu, 1.0).unwrap();
    let ng = clip_grad_norm(&gpu, 1.0).unwrap();
    assert!(nc > 1.0, "the test needs clipping to happen ({nc})");
    assert!((nc - ng).abs() <= 1e-6 * nc, "norm {nc} vs {ng}");
    let after = clip_grad_norm(&gpu, f32::INFINITY).unwrap();
    assert!((after - 1.0).abs() < 1e-5, "clipped norm {after}");
    for (c, g) in cpu.iter().zip(&gpu) {
        for (a, b) in g.grad().unwrap().iter().zip(c.grad().unwrap()) {
            assert!((a - b).abs() <= 1e-6 * b.abs() + 1e-9, "{a} vs {b}");
        }
    }
}

#[test]
fn non_finite_gradients_are_refused_on_the_device() {
    let shapes: [&[usize]; 3] = [&[4, 4], &[9], &[2, 3]];
    let gpu = leaves(&shapes, GPU);
    let cpu = leaves(&shapes, Device::Cpu);
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        let mut grad = Tensor::randn(c.shape(), 1.0, 70 + i as u64).to_vec();
        if i == 1 {
            grad[4] = f32::NAN;
        }
        if i == 2 {
            grad[0] = f32::INFINITY;
        }
        c.set_grad(grad.clone());
        g.set_grad(grad);
    }
    let mut og = AdamW::new(&gpu, 0.1);
    let before: Vec<Vec<u32>> = gpu.iter().map(|p| bits(&p.to_vec())).collect();
    let grads_before: Vec<Vec<u32>> = gpu.iter().map(|p| bits(&p.grad().unwrap())).collect();
    let eg = clip_grad_norm(&gpu, 1.0).expect_err("NaN must be reported");
    let ec = clip_grad_norm(&cpu, 1.0).expect_err("NaN must be reported");
    assert_eq!(eg.params, ec.params);
    assert_eq!(eg.params, vec![1, 2]);
    assert!(eg.norm.is_nan());
    let es = og.step_checked(&gpu, 1e-3).expect_err("must refuse");
    assert_eq!(es.params, vec![1, 2]);
    assert_eq!(og.steps_taken(), 0);
    for (i, p) in gpu.iter().enumerate() {
        assert_eq!(bits(&p.to_vec()), before[i], "weights {i} unchanged");
        assert_eq!(
            bits(&p.grad().unwrap()),
            grads_before[i],
            "gradient {i} unchanged"
        );
    }
    // an f32 overflow of the norm with finite values: every live parameter is reported
    let big = leaves(&[&[2]], GPU);
    big[0].set_grad(vec![3e38, 3e38]);
    let e = clip_grad_norm(&big, 1.0).expect_err("overflow");
    assert_eq!(e.params, vec![0]);
}

const TINY: Config = Config {
    vocab_size: 37,
    ctx_len: 16,
    n_embd: 32,
    n_head: 4,
    n_layer: 2,
    arch: Arch {
        n_kv_head: Some(2),
        ..Arch::LLAMA
    },
};

fn batch(step: u64) -> (Vec<usize>, Vec<usize>) {
    let (b, t) = (3, TINY.ctx_len);
    let ids: Vec<usize> = (0..b * (t + 1))
        .map(|i| ((i as u64 * 7 + step * 13 + (i as u64 * i as u64) % 5) % 37) as usize)
        .collect();
    ids.chunks(t + 1)
        .flat_map(|c| c[..t].iter().copied().zip(c[1..].iter().copied()))
        .unzip()
}

/// Steps `from..to` of a tiny run; returns the losses and gradient norms.
fn train(model: &Gpt, opt: &mut AdamW, from: u64, to: u64) -> (Vec<f32>, Vec<f32>) {
    let params = model.parameter_tensors();
    let (mut losses, mut norms) = (Vec::new(), Vec::new());
    for step in from..to {
        let (x, y) = batch(step);
        let loss = model.loss(&x, &y, 3, TINY.ctx_len);
        loss.backward();
        norms.push(clip_grad_norm(&params, 0.5).expect("finite gradients"));
        opt.step(&params, cosine_lr(step, 2, 10, 3e-3, 3e-4));
        params.iter().for_each(|p| p.zero_grad());
        losses.push(loss.item());
    }
    (losses, norms)
}

/// The same tiny Llama-style model trained on both devices for 8 steps: losses, norms and
/// weights agree to rounding, and the loss goes down on the GPU.
#[test]
fn a_tiny_model_trains_the_same_on_both_devices() {
    let mc = Gpt::new(TINY, 5);
    let mg = Gpt::new(TINY, 5);
    mg.move_to(GPU);
    let mut oc = AdamW::new(&mc.parameter_tensors(), 0.1);
    let mut og = AdamW::new(&mg.parameter_tensors(), 0.1);
    let (lc, nc) = train(&mc, &mut oc, 0, 8);
    let (lg, ng) = train(&mg, &mut og, 0, 8);
    eprintln!("cpu losses {lc:?}\ngpu losses {lg:?}");
    for (s, ((a, b), (na, nb))) in lc.iter().zip(&lg).zip(nc.iter().zip(&ng)).enumerate() {
        assert!((a - b).abs() <= 1e-4 * a.abs(), "step {s}: loss {a} vs {b}");
        assert!(
            (na - nb).abs() <= 1e-3 * na.abs(),
            "step {s}: norm {na} vs {nb}"
        );
    }
    assert!(lg[7] < lg[0], "the loss must fall: {lg:?}");
    let mut worst = 0.0f32;
    for ((name, c), (_, g)) in mc.parameters().iter().zip(mg.parameters()) {
        let (cv, gv) = (c.to_vec(), g.to_vec());
        let scale = cv.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
        for (a, b) in cv.iter().zip(&gv) {
            worst = worst.max((a - b).abs() / scale);
        }
        assert!(worst < 1e-3, "{name}: weights drifted {worst}");
    }
    eprintln!("worst weight difference / max |w|: {worst:e}");
    assert_eq!(oc.param_steps(), og.param_steps());
}

fn tmp(name: &str) -> String {
    std::env::temp_dir()
        .join(format!(
            "ferrite_gpu_optim_{name}_{}.safetensors",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

/// Stopping after 5 steps and resuming from the checkpoint on the GPU gives the same weights as
/// running 9 steps straight; the GPU checkpoint also loads into a CPU model (same weights and
/// moments), and a CPU checkpoint resumes on the GPU.
#[test]
fn gpu_checkpoints_resume_bit_identically_and_cross_devices() {
    let straight = Gpt::new(TINY, 9);
    straight.move_to(GPU);
    let mut o1 = AdamW::new(&straight.parameter_tensors(), 0.1);
    let (l_straight, _) = train(&straight, &mut o1, 0, 9);

    let first = Gpt::new(TINY, 9);
    first.move_to(GPU);
    let mut o2 = AdamW::new(&first.parameter_tensors(), 0.1);
    train(&first, &mut o2, 0, 5);
    let path = tmp("resume");
    checkpoint::save(&path, &first, &o2, 5, 0, &[]).unwrap();

    let resumed = Gpt::new(TINY, 1234);
    resumed.move_to(GPU);
    let mut o3 = AdamW::new(&resumed.parameter_tensors(), 0.1);
    let r = checkpoint::load(&path, &resumed, &mut o3).unwrap();
    assert_eq!(r.step, 5);
    let (l_rest, _) = train(&resumed, &mut o3, 5, 9);
    assert_eq!(bits(&l_rest), bits(&l_straight[5..]), "losses after resume");
    for ((n, a), (_, b)) in straight.parameters().iter().zip(resumed.parameters()) {
        assert_eq!(bits(&a.to_vec()), bits(&b.to_vec()), "{n} after resume");
    }

    // the GPU checkpoint on the CPU: the same weights and moments, and training continues
    let on_cpu = Gpt::new(TINY, 77);
    let mut oc = AdamW::new(&on_cpu.parameter_tensors(), 0.1);
    checkpoint::load(&path, &on_cpu, &mut oc).unwrap();
    for ((n, a), (_, b)) in first.parameters().iter().zip(on_cpu.parameters()) {
        assert_eq!(
            bits(&a.to_vec()),
            bits(&b.to_vec()),
            "{n} loaded on the cpu"
        );
    }
    for ((am, av), (bm, bv)) in o2.moments().iter().zip(oc.moments()) {
        assert_eq!(bits(am), bits(&bm));
        assert_eq!(bits(av), bits(&bv));
    }
    let (l_cpu, _) = train(&on_cpu, &mut oc, 5, 9);
    for (a, b) in l_cpu.iter().zip(&l_straight[5..]) {
        assert!(
            (a - b).abs() <= 1e-3 * a.abs(),
            "cpu continuation {a} vs gpu {b}"
        );
    }

    // and a CPU checkpoint resumes on the GPU
    let cpath = tmp("cpu");
    checkpoint::save(&cpath, &on_cpu, &oc, 9, 0, &[]).unwrap();
    let back = Gpt::new(TINY, 3);
    back.move_to(GPU);
    let mut ob = AdamW::new(&back.parameter_tensors(), 0.1);
    checkpoint::load(&cpath, &back, &mut ob).unwrap();
    train(&back, &mut ob, 9, 10);
    assert_eq!(ob.steps_taken(), 10);
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(cpath);
}

/// A model moved back to the CPU after GPU steps keeps training: its moments follow it.
#[test]
fn moments_follow_a_parameter_back_to_the_cpu() {
    let m = Gpt::new(TINY, 11);
    m.move_to(GPU);
    let mut o = AdamW::new(&m.parameter_tensors(), 0.1);
    train(&m, &mut o, 0, 3);
    let moments_gpu = o.moments();
    m.move_to(Device::Cpu);
    let reference = Gpt::new(TINY, 11);
    for ((_, d), (_, s)) in reference.parameters().iter().zip(m.parameters()) {
        d.update_data(|w| w.copy_from_slice(&s.to_vec()));
    }
    let mut o_ref = AdamW::new(&reference.parameter_tensors(), 0.1);
    o_ref.restore(o.steps_taken(), moments_gpu);
    let (la, _) = train(&m, &mut o, 3, 5);
    let (lb, _) = train(&reference, &mut o_ref, 3, 5);
    assert_eq!(bits(&la), bits(&lb));
    for ((n, a), (_, b)) in m.parameters().iter().zip(reference.parameters()) {
        assert_eq!(a.device(), Device::Cpu);
        assert_eq!(bits(&a.to_vec()), bits(&b.to_vec()), "{n}");
    }
}
