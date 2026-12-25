//! One training step of a small GPT on the CPU and on CUDA device 0, timed the same way:
//! `cargo run -p ferrite-nn --features cuda --release --example bench_gpu_step`.
//!
//! A step is forward + loss, backward, gradient clipping and AdamW, exactly as a training loop runs
//! it. With parameters on the GPU all of it runs there (since M7 step 3 `clip_grad_norm` and
//! AdamW have a device path: per-parameter norms read back together, fused AdamW kernels), and
//! the step is also timed without them ("fwd+bwd"). Wall-clock time (`Instant`), after warm-up
//! steps, median of the timed steps. The GPU timings end with a stream synchronisation, so they
//! include the kernels, not just their launches. (`ferrite-train`'s `bench_train_step` example
//! times the trainer's own step, gradient accumulation included, on configurable models.)
//!
//! The first-step losses on both devices are printed side by side as a sanity check.

use std::time::Instant;

use ferrite_core::Device;
use ferrite_nn::{AdamW, Arch, Config, Gpt, Module, clip_grad_norm};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Batch of token ids and next-token targets from a fixed pseudo-random stream.
fn batch(vocab: usize, b: usize, t: usize) -> (Vec<usize>, Vec<usize>) {
    let seq: Vec<usize> = (0..b * (t + 1))
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab)
        .collect();
    let (mut ids, mut tgt) = (Vec::new(), Vec::new());
    for r in 0..b {
        let row = &seq[r * (t + 1)..(r + 1) * (t + 1)];
        ids.extend_from_slice(&row[..t]);
        tgt.extend_from_slice(&row[1..]);
    }
    (ids, tgt)
}

fn sync(device: Device) {
    if let Device::Cuda(i) = device {
        ferrite_core::cuda_synchronize(i).unwrap_or_else(|e| panic!("synchronize: {e}"));
    }
}

struct Timing {
    first_loss: f32,
    fwd_bwd_ms: f64,
    step_ms: f64,
}

fn run(cfg: Config, device: Device, b: usize, t: usize, warmup: usize, steps: usize) -> Timing {
    let model = Gpt::new(cfg, 0);
    model.move_to(device);
    let params = model.parameter_tensors();
    let mut opt = AdamW::new(&params, 0.1);
    let (ids, tgt) = batch(cfg.vocab_size, b, t);
    let mut first_loss = f32::NAN;
    let (mut fb, mut full) = (Vec::new(), Vec::new());
    for i in 0..warmup + steps {
        let t0 = Instant::now();
        let loss = model.loss(&ids, &tgt, b, t);
        loss.backward();
        let l = loss.item();
        sync(device); // waits for the backward kernels
        let t1 = Instant::now();
        clip_grad_norm(&params, 1.0).expect("finite gradients");
        opt.step(&params, 1e-4);
        params.iter().for_each(|p| p.zero_grad());
        sync(device); // waits for the optimizer kernels
        let t2 = Instant::now();
        if i == 0 {
            first_loss = l;
        }
        if i >= warmup {
            fb.push((t1 - t0).as_secs_f64() * 1e3);
            full.push((t2 - t0).as_secs_f64() * 1e3);
        }
    }
    Timing {
        first_loss,
        fwd_bwd_ms: median(fb),
        step_ms: median(full),
    }
}

fn main() {
    let (b, t) = (4, 256);
    let small = Config {
        vocab_size: 50304,
        ctx_len: 256,
        n_embd: 384,
        n_head: 6,
        n_layer: 6,
        arch: Arch::GPT2,
    };
    let llama = Config {
        arch: Arch {
            n_kv_head: Some(2),
            ..Arch::LLAMA
        },
        ..small
    };
    println!("batch {b} x {t} tokens; median of the timed steps after warm-up");
    for (name, cfg) in [("gpt2-arch", small), ("llama-arch", llama)] {
        let params = Gpt::new(cfg, 0).num_params();
        let cpu = run(cfg, Device::Cpu, b, t, 1, 3);
        let gpu = run(cfg, Device::Cuda(0), b, t, 3, 10);
        println!(
            "BENCH {name} ({:.1}M params, {} layers, C={}): first loss cpu {:.6} gpu {:.6}",
            params as f64 / 1e6,
            cfg.n_layer,
            cfg.n_embd,
            cpu.first_loss,
            gpu.first_loss
        );
        println!(
            "BENCH {name} fwd+bwd: cpu {:.1} ms, gpu {:.1} ms ({:.1}x)",
            cpu.fwd_bwd_ms,
            gpu.fwd_bwd_ms,
            cpu.fwd_bwd_ms / gpu.fwd_bwd_ms
        );
        println!(
            "BENCH {name} full step (+clip +AdamW, on the step's device): cpu {:.1} ms, gpu {:.1} ms ({:.1}x)",
            cpu.step_ms,
            gpu.step_ms,
            cpu.step_ms / gpu.step_ms
        );
        let tok = (b * t) as f64;
        println!(
            "BENCH {name} tokens/s (full step): cpu {:.0}, gpu {:.0}",
            tok / (cpu.step_ms / 1e3),
            tok / (gpu.step_ms / 1e3)
        );
    }
}
