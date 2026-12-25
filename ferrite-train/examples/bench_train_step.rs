//! One `ferrite-train` optimizer step, timed: `grad_accum` micro-batches through
//! [`ferrite_train::accumulate`] (forward, loss, backward), global-norm clipping and AdamW, then
//! `zero_grad`, exactly as the trainer runs them. With `--device cuda` everything stays on the GPU
//! (ferrite-nn's device optimizer); the step ends with a stream synchronisation, so the time
//! includes every kernel, not just the launches.
//!
//! ```text
//! cargo run -p ferrite-train --release --features cuda --example bench_train_step -- \
//!     --preset m5 --device cuda [--batch 8] [--accum 4] [--steps 10] [--warmup 3] \
//!     [--precision fp32|fp16]
//! ```
//!
//! `--precision fp16` (M8) runs the step as `ferrite-train train --precision fp16` does: fp16
//! GEMM operands with f32 accumulation on the tensor cores, the loss multiplied by the dynamic
//! loss scale (initial 2¹⁶) before backward, and [`ferrite_nn::clip_grad_norm_scaled`] (unscale
//! and clip in one pass); a step whose gradients overflow is skipped and halves the scale, as in
//! the trainer, and is still timed (it costs the same forward and backward).
//!
//! Presets (all Llama-style: RMSNorm, RoPE, SwiGLU, no biases):
//!
//! | preset | layers | width | heads / kv | ctx | vocab | batch × accum |
//! |---|---|---|---|---|---|---|
//! | `m5`   | 6  | 256 | 8 / 4  | 256 | 4,096  | 8 × 4 |
//! | `30m`  | 8  | 512 | 8 / 4  | 512 | 16,384 | 8 × 1 |
//! | `100m` | 12 | 768 | 12 / 4 | 512 | 16,384 | 8 × 1 |
//!
//! Any of `--layers --width --heads --kv-heads --ctx --vocab` overrides the preset. Prints one
//! `BENCH key=value ...` line: parameter count, first loss, median and mean step time, tokens/s,
//! and on a GPU the device memory in use (`total − free` after the run: Ferrite caches freed
//! buffers, so this is the run's high-water mark plus the CUDA context). A configuration that
//! does not fit fails with a CUDA out-of-memory panic, and the process exits non-zero.
//!
//! Achieved FLOP/s are model FLOPs per second at the median step time:
//! `tflops_6n` counts `6 · params` FLOPs per token (the usual estimate, attention scores not
//! counted), `tflops_attn` adds the attention score and value products, `12 · layers · ctx ·
//! width` per token (PaLM appendix B). Neither counts recomputation (there is none) or the
//! optimizer.

use std::time::Instant;

use ferrite_core::{
    Device, MatmulPrecision, cuda_memory_info, cuda_synchronize, set_matmul_precision,
};
use ferrite_nn::{AdamW, Arch, Config, Gpt, LossScaler, Module, clip_grad_norm_scaled, cosine_lr};
use ferrite_train::accumulate_scaled;

struct Args {
    cfg: Config,
    batch: usize,
    accum: usize,
    steps: usize,
    warmup: usize,
    device: Device,
    preset: String,
    precision: MatmulPrecision,
}

fn parse() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| {
        argv.iter()
            .position(|a| a == k)
            .and_then(|i| argv.get(i + 1))
            .cloned()
    };
    let num = |k: &str, d: usize| -> Result<usize, String> {
        get(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{k} {v:?}")))
    };
    let preset = get("--preset").unwrap_or_else(|| "m5".into());
    // (layers, width, heads, kv heads, ctx, vocab, batch, accum)
    let p = match preset.as_str() {
        "m5" => (6, 256, 8, 4, 256, 4096, 8, 4),
        "30m" => (8, 512, 8, 4, 512, 16384, 8, 1),
        "100m" => (12, 768, 12, 4, 512, 16384, 8, 1),
        o => return Err(format!("unknown preset {o:?} (m5, 30m, 100m)")),
    };
    let heads = num("--heads", p.2)?;
    let kv = num("--kv-heads", p.3)?;
    let cfg = Config {
        vocab_size: num("--vocab", p.5)?,
        ctx_len: num("--ctx", p.4)?,
        n_embd: num("--width", p.1)?,
        n_head: heads,
        n_layer: num("--layers", p.0)?,
        arch: Arch {
            n_kv_head: (kv != heads).then_some(kv),
            ..Arch::LLAMA
        },
    };
    let device = match get("--device").as_deref() {
        None | Some("cuda") => Device::Cuda(0),
        Some("cpu") => Device::Cpu,
        Some(o) => return Err(format!("--device {o:?} (cpu or cuda)")),
    };
    let precision = match get("--precision").as_deref() {
        None | Some("fp32") => MatmulPrecision::F32,
        Some("fp16") => MatmulPrecision::F16,
        Some(o) => return Err(format!("--precision {o:?} (fp32 or fp16)")),
    };
    Ok(Args {
        precision,
        cfg,
        batch: num("--batch", p.6)?,
        accum: num("--accum", p.7)?,
        steps: num("--steps", 10)?,
        warmup: num("--warmup", 3)?,
        device,
        preset,
    })
}

/// `accum` micro-batches of `b` rows from a fixed pseudo-random token stream (different per step).
fn micro(
    step: usize,
    vocab: usize,
    b: usize,
    t: usize,
    accum: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    (0..accum)
        .map(|m| {
            let base = (step * accum + m) * b * (t + 1);
            let seq: Vec<usize> = (0..b * (t + 1))
                .map(|i| ((base + i).wrapping_mul(2_654_435_761) >> 7) % vocab)
                .collect();
            let (mut ids, mut tgt) = (Vec::new(), Vec::new());
            for r in 0..b {
                let row = &seq[r * (t + 1)..(r + 1) * (t + 1)];
                ids.extend_from_slice(&row[..t]);
                tgt.extend_from_slice(&row[1..]);
            }
            (ids, tgt)
        })
        .collect()
}

fn sync(device: Device) {
    if let Device::Cuda(i) = device {
        cuda_synchronize(i).unwrap_or_else(|e| panic!("synchronize: {e}"));
    }
}

fn main() {
    let a = parse().unwrap_or_else(|e| {
        eprintln!("bench_train_step: {e}");
        std::process::exit(2)
    });
    let (cfg, b, t, accum) = (a.cfg, a.batch, a.cfg.ctx_len, a.accum);
    let model = Gpt::new(cfg, 0);
    model.move_to(a.device);
    let params = model.parameter_tensors();
    let mut opt = AdamW::new(&params, 0.1);
    let total = a.warmup + a.steps;
    let mut times = Vec::new();
    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    let fp16 = a.precision == MatmulPrecision::F16;
    set_matmul_precision(a.precision);
    let mut scaler = LossScaler::new(
        LossScaler::DEFAULT_INIT,
        LossScaler::DEFAULT_GROWTH_INTERVAL,
    )
    .unwrap_or_else(|e| panic!("loss scaler: {e}"));
    let mut overflows = 0usize;
    sync(a.device);
    for step in 0..total {
        let batches = micro(step, cfg.vocab_size, b, t, accum);
        let t0 = Instant::now();
        let s = if fp16 { scaler.scale() } else { 1.0 };
        let loss = accumulate_scaled(&model, &batches, b, t, s);
        match clip_grad_norm_scaled(&params, 1.0, s) {
            Ok(_) => {
                opt.step(&params, cosine_lr(step as u64, 2, total as u64, 1e-3, 1e-4));
                scaler.update(true);
            }
            Err(e) if fp16 => {
                overflows += 1;
                scaler.update(false);
                eprintln!("step {step}: fp16 overflow at loss scale {s} ({e}), step skipped");
            }
            Err(e) => panic!("non-finite gradients in f32: {e}"),
        }
        params.iter().for_each(|p| p.zero_grad());
        sync(a.device);
        let dt = t0.elapsed().as_secs_f64();
        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;
        if step >= a.warmup {
            times.push(dt);
        }
    }
    let mean = times.iter().sum::<f64>() / times.len().max(1) as f64;
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
    let tokens = (b * accum * t) as f64;
    let flops_6n = 6.0 * model.num_params() as f64 * tokens;
    let flops_attn = 12.0 * (cfg.n_layer * cfg.ctx_len * cfg.n_embd) as f64 * tokens;
    let tflops = |f: f64| f / median / 1e12;
    let amp = if fp16 {
        format!(" loss_scale={} overflow_steps={overflows}", scaler.scale())
    } else {
        String::new()
    };
    let mem = match a.device {
        Device::Cuda(i) => cuda_memory_info(i)
            .map(|(free, total)| format!(" gpu_mem_used_mib={}", (total - free) >> 20))
            .unwrap_or_default(),
        Device::Cpu => String::new(),
    };
    println!(
        "BENCH preset={} device={} precision={} params={} layers={} width={} heads={} kv_heads={} ctx={t} vocab={} batch={b} accum={accum} tokens_per_step={} first_loss={first_loss:.4} last_loss={last_loss:.4} step_ms_median={:.1} step_ms_mean={:.1} tokens_per_s={:.0} tflops_6n={:.2} tflops_attn={:.2}{mem}{amp}",
        a.preset,
        a.device,
        a.precision,
        model.num_params(),
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.kv_heads(),
        cfg.vocab_size,
        tokens,
        median * 1e3,
        mean * 1e3,
        tokens / median,
        tflops(flops_6n),
        tflops(flops_6n + flops_attn)
    );
}
