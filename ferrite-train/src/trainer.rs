//! The training loop: gradient accumulation, warmup + cosine LR, clipping, non-finite-step
//! skipping, fixed-set validation, atomic checkpoints and bit-identical resume.
//!
//! # Run directory
//!
//! | file               | contents                                                                |
//! |--------------------|-------------------------------------------------------------------------|
//! | `ckpt.safetensors` | weights + AdamW moments + step + sampler state + run identity (latest)  |
//! | `best.safetensors` | weights with the lowest validation loss so far (written atomically)    |
//! | `log.csv`          | `step,lr,train_loss,val_loss,grad_norm,tokens_per_s,elapsed_s`          |
//! | `samples.txt`      | a generated sample at every checkpoint                                  |
//! | `run.txt`          | the resolved config (a valid config file), parameter count, dataset    |
//!
//! # Resume
//!
//! If `ckpt.safetensors` exists the run continues from it. It must have been written with the
//! same trajectory settings ([`crate::config::TRAJECTORY_KEYS`], plus the precision keys of an
//! fp16 run: [`TrainConfig::trajectory`]) and the same dataset (manifest
//! fingerprint); otherwise the command fails with the differing values. Because the sampler is a
//! pure function of `(data_seed, step, row)` and the checkpoint holds the weights, both AdamW
//! moments, the Adam step counters, the skipped steps, the loss scaler (fp16), the best
//! validation loss and the partial log-window sums, a run killed at any point and resumed
//! produces the same weights and the same logged losses as one that never stopped (the
//! `resume_is_bit_identical` test compares the checkpoint files byte for byte). `tokens_per_s` and `elapsed_s` are wall-clock and differ.
//!
//! # Gradient accumulation
//!
//! Each optimizer step runs `grad_accum` micro-batches of `batch_size` rows; micro-batch `m`
//! takes sampler rows `m * batch_size ..`, so the step sees the same windows whatever
//! `grad_accum` is. Each micro-batch loss is scaled by `1 / grad_accum` before `backward`
//! (gradients accumulate in the leaves), which makes the summed gradient the gradient of the
//! mean loss over all `batch_size * grad_accum` rows. The logged train loss is the mean of the
//! micro-batch losses.
//!
//! # Device
//!
//! `device = cuda` (a build with `--features cuda`) puts the model, its gradients and the AdamW
//! moments on the GPU; each step's token ids are uploaded with the forward pass, and clipping
//! and the optimizer run there too (ferrite-nn's device path), so a step reads back only the
//! per-parameter gradient norms and the loss. Evaluation runs on the GPU. Checkpoints and
//! `best.safetensors` are written from host copies in the same format, so a run started on one
//! device resumes on the other (`device` is not a trajectory key; resuming on the same device
//! is bit-identical, on the other it continues within rounding). Samples are generated on the
//! CPU (the KV cache is CPU-only): the model is copied to the host for the sample and back.
//!
//! # Several GPUs
//!
//! `devices = cuda:0,cuda:1` trains one replica per GPU, each on its own thread, with the
//! gradients all-reduced before clipping and AdamW ([`crate::ddp`]). A step's `grad_accum`
//! micro-batches are split evenly between the devices (so `grad_accum` must be a multiple of
//! their number), which keeps the step's rows, and so the run's trajectory, the same on any
//! device count: a checkpoint written by a two-GPU run resumes on one GPU (or the CPU) and the
//! reverse, and continues within f32 summation-order rounding. Evaluation, samples and
//! checkpoints run on the first device; before each checkpoint the replicas are checked to be
//! bit-identical. `log.csv` is unchanged.
//!
//! # Precision
//!
//! `precision = fp16` (milestone M8) runs every GPU matmul with fp16 operands and f32
//! accumulation on the tensor cores (`ferrite_core::precision`, set for the whole run including
//! evaluation); parameters, gradients, the AdamW moments and activations stay f32. Each step:
//!
//! 1. the micro-batch losses are multiplied by the dynamic loss scale `S` (and `1 / grad_accum`)
//!    before `backward`, so small gradients survive their rounding to fp16;
//! 2. [`ferrite_nn::clip_grad_norm_scaled`] computes the norm of the scaled gradients; if it is
//!    finite it unscales (`1 / S`) and clips them in one pass and AdamW steps;
//! 3. otherwise the step is **skipped** (nothing changes, as for any non-finite step) and `S`
//!    halves; after `loss_scale_growth` finite steps in a row `S` doubles
//!    ([`ferrite_nn::LossScaler`]).
//!
//! An overflow skip is recorded in the skipped-step list but does not count toward `max_skips`
//! unless `S` is already at its floor of 1 (then the non-finite gradient is not an fp16 overflow
//! the scaler can fix). `log.csv` gains a `loss_scale` column (the scale after the row's step),
//! and the checkpoint stores the scaler state, so an fp16 run resumes bit-identically. `precision`
//! and the two loss-scale keys are part of an fp16 run's trajectory
//! ([`TrainConfig::trajectory`]): an fp32 checkpoint does not resume as fp16 or the reverse. On
//! the CPU the matmuls stay f32 and only the loss scaling runs (useful for testing the
//! bookkeeping).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ferrite_core::{Device, DeviceError, MatmulPrecision, Tensor, no_grad, set_matmul_precision};
use ferrite_data::sampler::splitmix64;
use ferrite_data::{Dataset, Sampler, SamplerState, Which};
use ferrite_nn::{
    AdamW, Gpt, LossScaler, Module, ScaleChange, checkpoint, clip_grad_norm_scaled, cosine_lr,
};

use crate::config::{MODEL_KEYS, TrainConfig};
use crate::ddp::{ReplicaSpec, Replicas, StepArgs};

/// Metadata keys written into checkpoints and best.safetensors.
pub mod meta {
    pub const TRAJECTORY: &str = "ferrite_train.trajectory";
    pub const MODEL: &str = "ferrite_train.model";
    pub const VOCAB: &str = "ferrite_train.vocab_size";
    pub const DATASET: &str = "ferrite_train.dataset";
    pub const DATA_DIR: &str = "ferrite_train.data_dir";
    pub const TOKENIZER: &str = "ferrite_train.tokenizer_sha256";
    pub const SAMPLER: &str = "ferrite_train.sampler";
    pub const BEST_VAL: &str = "ferrite_train.best_val";
    pub const SKIPPED: &str = "ferrite_train.skipped_steps";
    pub const WINDOW: &str = "ferrite_train.log_window";
    pub const STEP: &str = "ferrite_train.step";
    pub const VAL_LOSS: &str = "ferrite_train.val_loss";
    /// fp16 runs: the dynamic loss scaler's state ([`ferrite_nn::LossScaler::encode`]).
    pub const LOSS_SCALER: &str = "ferrite_train.loss_scaler";
}

pub const LOG_HEADER: &str = "step,lr,train_loss,val_loss,grad_norm,tokens_per_s,elapsed_s";
const VAL_SEED_SALT: u64 = 0xD1B5_4A32_D192_ED03;

/// What a finished (or stopped) run reports.
#[derive(Clone, Debug)]
pub struct Summary {
    pub start_step: u64,
    pub end_step: u64,
    pub best_val: f32,
    pub skipped: Vec<u64>,
    pub params: usize,
    /// Training tokens per second over this process's steps, wall-clock, including the time
    /// spent on evaluation, checkpoints and samples.
    pub tokens_per_s: f64,
    /// `true` if `stop_after` ended the run early.
    pub stopped: bool,
    /// fp16 runs: the loss scale at the end.
    pub loss_scale: Option<f32>,
}

/// One optimizer step's forward/backward over `micro` micro-batches, gradients accumulated in
/// the parameters (the caller zeroes them). Returns the mean micro-batch loss.
///
/// Each loss is scaled by `1 / micro.len()` before backward, so the accumulated gradient is the
/// gradient of the mean over all rows (micro-batches must have equal row counts).
///
/// With the model on a GPU the losses are summed there (the same f32 additions in the same
/// order) and read back once, so the host never waits for a forward pass before queueing the
/// next micro-batch.
pub fn accumulate(model: &Gpt, micro: &[(Vec<usize>, Vec<usize>)], b: usize, t: usize) -> f32 {
    accumulate_scaled(model, micro, b, t, 1.0)
}

/// [`accumulate`] with each micro-batch loss also multiplied by `loss_scale` before backward
/// (dynamic loss scaling for fp16 GEMMs): the accumulated gradients are `loss_scale` times the
/// gradient of the mean loss. The returned mean loss is unscaled. `loss_scale = 1` is
/// [`accumulate`], bit for bit.
pub fn accumulate_scaled(
    model: &Gpt,
    micro: &[(Vec<usize>, Vec<usize>)],
    b: usize,
    t: usize,
    loss_scale: f32,
) -> f32 {
    accumulate_share(model, micro, b, t, loss_scale, micro.len()) / micro.len() as f32
}

/// One data-parallel replica's part of [`accumulate_scaled`]: forward and backward over
/// `micro`, its share of a step of `total` micro-batches (over all replicas), each loss
/// multiplied by `loss_scale / total` before backward (by exactly the factor
/// [`accumulate_scaled`] uses for a step of `total` micro-batches on one device). Returns the
/// *sum* of the share's unscaled losses; `accumulate_scaled` is this with `total =
/// micro.len()`, divided by `total`.
pub fn accumulate_share(
    model: &Gpt,
    micro: &[(Vec<usize>, Vec<usize>)],
    b: usize,
    t: usize,
    loss_scale: f32,
    total: usize,
) -> f32 {
    let n = total;
    let mut sum = 0.0f32;
    let mut on_gpu: Option<Tensor> = None;
    for (x, y) in micro {
        let loss = model.loss(x, y, b, t);
        if loss.device().is_cuda() {
            on_gpu = Some(match on_gpu.take() {
                None => loss.detach(),
                Some(s) => no_grad(|| s.add(&loss)),
            });
        } else {
            sum += loss.item();
        }
        if loss_scale != 1.0 {
            loss.scale(loss_scale / n as f32).backward();
        } else if n == 1 {
            loss.backward();
        } else {
            loss.scale(1.0 / n as f32).backward();
        }
    }
    if let Some(s) = on_gpu {
        sum = s.item();
    }
    sum
}

/// Put `model` on `device`, with an error that says how to get CUDA support when it is missing.
pub fn place(model: &impl Module, device: Device) -> Result<(), String> {
    model.try_move_to(device).map_err(|e| match e {
        DeviceError::NotCompiled { .. } => format!(
            "device = {device}: this ferrite-train was built without CUDA support; build it with \
             `cargo build --release -p ferrite-train --features cuda` (needs the CUDA toolkit \
             and an NVIDIA driver)"
        ),
        e => format!("device = {device}: {e}"),
    })
}

/// Run `f` with `model` on the CPU and then put it back on `device` (KV-cache generation, used
/// for the checkpoint samples, is CPU-only). On the CPU this is just `f()`.
pub fn on_cpu<R>(model: &impl Module, device: Device, f: impl FnOnce() -> R) -> Result<R, String> {
    if !device.is_cuda() {
        return Ok(f());
    }
    model
        .try_move_to(Device::Cpu)
        .map_err(|e| format!("copying the model to the CPU for a sample: {e}"))?;
    let r = f();
    place(model, device)?;
    Ok(r)
}

fn err<E: std::fmt::Display>(ctx: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{ctx}: {e}")
}

fn join_u64(v: &[u64]) -> String {
    v.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
}

/// Resolve the checkpoint/run file paths.
pub struct RunFiles {
    pub dir: PathBuf,
}

impl RunFiles {
    pub fn path(&self, name: &str) -> String {
        self.dir.join(name).to_string_lossy().into_owned()
    }
}

/// Restores this thread's matmul precision when dropped (the run sets it for its duration).
struct PrecisionScope(MatmulPrecision);

impl Drop for PrecisionScope {
    fn drop(&mut self) {
        set_matmul_precision(self.0);
    }
}

/// Train according to `cfg` (resuming from `cfg.out/ckpt.safetensors` if present).
/// `say` receives console lines.
pub fn train(cfg: &TrainConfig, mut say: impl FnMut(&str)) -> Result<Summary, String> {
    cfg.validate_training()?;
    let fp16 = cfg.precision == MatmulPrecision::F16;
    let mut scaler: Option<LossScaler> = if fp16 { Some(cfg.loss_scaler()?) } else { None };
    let _precision = PrecisionScope(set_matmul_precision(cfg.precision));
    let ds = Dataset::open(&cfg.data).map_err(|e| e.0)?;
    if cfg.verify_data {
        let t = Instant::now();
        ds.verify().map_err(|e| e.0)?;
        say(&format!(
            "dataset verified ({} train + {} val tokens, sha256 of every shard) in {:.1}s",
            ds.manifest.train.tokens,
            ds.manifest.val.tokens,
            t.elapsed().as_secs_f64()
        ));
    }
    let tok = ds.tokenizer().map_err(|e| e.0)?;
    let vocab = ds.manifest.vocab_size;
    let mcfg = cfg.model_config(vocab)?;
    let (b, t, accum) = (cfg.batch_size, cfg.ctx_len, cfg.grad_accum);
    let window = t + 1;
    let train_sampler = Sampler::new(
        &ds.split(Which::Train).shard_tokens(),
        window,
        cfg.data_seed,
    )
    .map_err(|e| format!("train split: {}", e.0))?;
    let val_sampler = Sampler::new(
        &ds.split(Which::Val).shard_tokens(),
        window,
        splitmix64(cfg.data_seed ^ VAL_SEED_SALT),
    )
    .map_err(|e| format!("validation split: {}", e.0))?;

    let files = RunFiles {
        dir: PathBuf::from(&cfg.out),
    };
    fs::create_dir_all(&files.dir).map_err(err(&cfg.out))?;
    let ckpt_path = files.path("ckpt.safetensors");

    // one replica per device; this thread drives the first (all of a single-device run)
    let devices = cfg.train_devices()?;
    let device = devices[0];
    let device_list = devices
        .iter()
        .map(Device::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let model = Gpt::new(mcfg, cfg.seed);
    place(&model, device)?;
    let params: Vec<Tensor> = model.parameters().into_iter().map(|(_, p)| p).collect();
    let mut opt = AdamW::new(&params, cfg.weight_decay);

    let trajectory = cfg.trajectory();
    let model_spec = cfg.render(MODEL_KEYS);
    let dataset_fp = ds.manifest.fingerprint();
    let data_dir = fs::canonicalize(&cfg.data)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| cfg.data.clone());
    let vocab_s = vocab.to_string();

    // ---- resume ----
    let mut start = 0u64;
    let mut best_val = f32::INFINITY;
    let mut skipped: Vec<u64> = Vec::new();
    let mut win = (0.0f32, 0u32); // train-loss sum and count since the last log row
    let mut elapsed_before = 0.0f64;
    let mut resumed = false;
    if Path::new(&ckpt_path).exists() {
        let st =
            ferrite_core::safetensors::SafeTensors::load(&ckpt_path).map_err(err(&ckpt_path))?;
        let get = |k: &str| st.metadata.get(k).cloned().unwrap_or_default();
        let saved = get(meta::TRAJECTORY);
        if saved != trajectory {
            let diff: Vec<String> = trajectory
                .lines()
                .filter(|l| !saved.lines().any(|s| s == *l))
                .map(|l| {
                    let k = l.split('=').next().unwrap_or("");
                    let old = saved
                        .lines()
                        .find(|s| s.split('=').next() == Some(k))
                        .unwrap_or("(missing)");
                    format!("  {k}: checkpoint {old:?}, now {l:?}")
                })
                .collect();
            return Err(format!(
                "{ckpt_path} was written with different training settings, so resuming would not \
                 continue the same run:\n{}\nUse the original settings, or a new `out` directory.",
                diff.join("\n")
            ));
        }
        if get(meta::DATASET) != dataset_fp {
            return Err(format!(
                "{ckpt_path} was trained on a different dataset (fingerprint {}), this one is {}",
                get(meta::DATASET),
                dataset_fp
            ));
        }
        drop(st);
        let r = checkpoint::load(&ckpt_path, &model, &mut opt).map_err(err(&ckpt_path))?;
        let m = |k: &str| {
            r.metadata
                .iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        let sampler = SamplerState::decode(&m(meta::SAMPLER)).map_err(|e| e.0)?;
        if sampler.seed != cfg.data_seed || sampler.step != r.step {
            return Err(format!(
                "{ckpt_path}: sampler state {sampler:?} does not match step {} / data_seed {}",
                r.step, cfg.data_seed
            ));
        }
        best_val = m(meta::BEST_VAL).parse().unwrap_or(f32::INFINITY);
        skipped = m(meta::SKIPPED)
            .split(',')
            .filter_map(|s| s.parse().ok())
            .collect();
        if let Some((s, c)) = m(meta::WINDOW).split_once(':') {
            win = (
                f32::from_bits(s.parse().unwrap_or(0)),
                c.parse().unwrap_or(0),
            );
        }
        if let Some(sc) = scaler.as_mut() {
            sc.restore(&m(meta::LOSS_SCALER))
                .map_err(|e| format!("{ckpt_path}: {e}"))?;
        }
        start = r.step;
        resumed = true;
        say(&format!("resumed from {ckpt_path} at step {start}"));
    }
    if start >= cfg.steps {
        say(&format!(
            "already finished {} steps; use a new `out` directory to train again",
            cfg.steps
        ));
        return Ok(Summary {
            start_step: start,
            end_step: start,
            best_val,
            skipped,
            params: model.num_params(),
            tokens_per_s: 0.0,
            stopped: false,
            loss_scale: scaler.as_ref().map(LossScaler::scale),
        });
    }

    // ---- the other replicas (data parallelism): built like this one, checked bit-identical ----
    let mut replicas = if devices.len() > 1 {
        let spec = ReplicaSpec {
            model: mcfg,
            seed: cfg.seed,
            weight_decay: cfg.weight_decay,
            precision: cfg.precision,
            resume: resumed.then(|| ckpt_path.clone()),
        };
        let r = Replicas::start(&devices, &spec)?;
        r.check_in_sync(&params, &opt)?;
        Some(r)
    } else {
        None
    };

    // ---- log files ----
    let log_path = files.path("log.csv");
    let samples_path = files.path("samples.txt");
    let header = if fp16 {
        format!("{LOG_HEADER},loss_scale")
    } else {
        LOG_HEADER.to_string()
    };
    // the loss-scale column of an fp16 row (nothing for fp32)
    let scale_col = |sc: &Option<LossScaler>| match sc {
        Some(s) => format!(",{}", s.scale()),
        None => String::new(),
    };
    if start == 0 {
        fs::write(&log_path, format!("{header}\n")).map_err(err(&log_path))?;
        fs::write(&samples_path, "").map_err(err(&samples_path))?;
        let run = format!(
            "# ferrite-train run: the resolved config (a valid config file)\n{}\n# params: {}\n# model: {}\n# dataset: {} ({} train / {} val tokens, vocab {vocab}, fingerprint {dataset_fp})\n# effective batch: {} rows x {t} tokens = {} tokens/step\n",
            cfg.render_all(),
            model.num_params(),
            mcfg.describe(),
            data_dir,
            ds.manifest.train.tokens,
            ds.manifest.val.tokens,
            b * accum,
            b * accum * t
        );
        fs::write(files.path("run.txt"), run).map_err(err("run.txt"))?;
    } else {
        // keep rows up to the checkpoint step; later rows are recomputed
        let old = fs::read_to_string(&log_path).unwrap_or_else(|_| format!("{header}\n"));
        let mut kept = String::new();
        for (i, l) in old.lines().enumerate() {
            let step = l.split(',').next().and_then(|s| s.parse::<u64>().ok());
            if i == 0 || step.is_some_and(|s| s <= start) {
                kept.push_str(l);
                kept.push('\n');
                if let Some(e) = l.split(',').nth(6).and_then(|s| s.parse::<f64>().ok()) {
                    elapsed_before = e;
                }
            }
        }
        fs::write(&log_path, kept).map_err(err(&log_path))?;
        let samples = fs::read_to_string(&samples_path).unwrap_or_default();
        let cut = samples
            .match_indices("===== step ")
            .find(|&(i, _)| {
                samples[i + 11..]
                    .split(' ')
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .is_some_and(|s| s > start)
            })
            .map_or(samples.len(), |(i, _)| i);
        fs::write(&samples_path, &samples[..cut]).map_err(err(&samples_path))?;
    }
    let mut log = OpenOptions::new()
        .append(true)
        .open(&log_path)
        .map_err(err(&log_path))?;

    // the fixed validation set: the same windows at every evaluation
    let val_data = ds.split(Which::Val);
    let val_set: Vec<(Vec<usize>, Vec<usize>)> = (0..cfg.eval_iters as u64)
        .map(|i| val_sampler.batch(val_data, i, 0, b))
        .collect::<Result<_, _>>()
        .map_err(|e| e.0)?;
    let eval = || {
        no_grad(|| {
            if device.is_cuda() {
                // sum on the device (the same f32 additions in order), one copy back
                let mut sum: Option<Tensor> = None;
                for (x, y) in &val_set {
                    let l = model.loss(x, y, b, t);
                    sum = Some(match sum.take() {
                        None => l,
                        Some(s) => s.add(&l),
                    });
                }
                return sum.map_or(0.0, |s| s.item()) / val_set.len() as f32;
            }
            val_set
                .iter()
                .map(|(x, y)| model.loss(x, y, b, t).item())
                .sum::<f32>()
                / val_set.len() as f32
        })
    };
    let prompt: Vec<usize> = {
        let mut p: Vec<usize> = tok
            .encode_ordinary(&cfg.sample_prompt)
            .into_iter()
            .map(|i| i as usize)
            .collect();
        if p.is_empty() {
            p.push(ds.manifest.eos_id.unwrap_or(0) as usize);
        }
        p
    };
    let sample = |n: usize| -> Result<String, String> {
        let ids = on_cpu(&model, device, || model.generate(&prompt, n, 0.8, 40, 7))?;
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        Ok(tok
            .decode(&ids)
            .unwrap_or_else(|e| format!("(decode failed: {e})")))
    };

    say(&format!(
        "model {:.3}M params ({}), vocab {vocab}; batch {b} x {accum} accum x {t} ctx = {} tokens/step; {} train / {} val tokens; on {}{}, {} threads{}",
        model.num_params() as f64 / 1e6,
        mcfg.describe(),
        b * accum * t,
        ds.manifest.train.tokens,
        ds.manifest.val.tokens,
        device_list,
        if devices.len() > 1 {
            format!(
                " (data parallel: {} replicas, {} micro-batch(es) of {b} rows each per step)",
                devices.len(),
                accum / devices.len()
            )
        } else {
            String::new()
        },
        rayon::current_num_threads(),
        match &scaler {
            Some(sc) => format!(
                "; precision fp16 (fp16 GEMM operands, f32 accumulation{}), loss scale {} growing every {} steps",
                if device.is_cuda() {
                    ""
                } else {
                    "; on the CPU the matmuls stay f32"
                },
                sc.scale(),
                sc.growth_interval()
            ),
            None => String::new(),
        }
    ));

    let t0 = Instant::now();
    let elapsed = |t0: &Instant| elapsed_before + t0.elapsed().as_secs_f64();
    let mut last_log = (start, Instant::now());
    let mut last_log_step = start;
    let train_data = ds.split(Which::Train);
    let lr_at = |s: u64| cosine_lr(s, cfg.warmup, cfg.steps, cfg.lr, cfg.min_lr);
    let save_best = |val: f32, step: u64| -> Result<(), String> {
        let p = files.path("best.safetensors");
        model
            .save(
                &p,
                &[
                    (meta::MODEL, &model_spec),
                    (meta::VOCAB, &vocab_s),
                    (meta::DATA_DIR, &data_dir),
                    (meta::TOKENIZER, &ds.manifest.tokenizer_sha256),
                    (meta::STEP, &step.to_string()),
                    (meta::VAL_LOSS, &val.to_string()),
                ],
            )
            .map_err(err(&p))
    };

    if start == 0 {
        let v = eval();
        writeln!(
            log,
            "0,{:.4e},,{v:.5},,,{:.1}{}",
            lr_at(0),
            elapsed(&t0),
            scale_col(&scaler)
        )
        .map_err(err("log.csv"))?;
        log.flush().map_err(err("log.csv"))?;
        say(&format!("step     0/{}  val {v:.4}", cfg.steps));
        if v < best_val {
            best_val = v;
            save_best(v, 0)?;
        }
    }

    let mut gnorm = f32::NAN;
    let mut allreduce_s = 0.0f64; // data parallel: all-reduce time since the last log row
    let mut consecutive = 0u64;
    let mut stopped = false;
    let mut end = start;
    for step in start..cfg.steps {
        let lr = lr_at(step);
        let micro: Vec<(Vec<usize>, Vec<usize>)> = (0..accum as u64)
            .map(|m| train_sampler.batch(train_data, step, m * b as u64, b))
            .collect::<Result<_, _>>()
            .map_err(|e| e.0)?;
        let loss_scale = scaler.as_ref().map_or(1.0, LossScaler::scale);
        let poison = cfg.debug_nan_at.contains(&(step + 1));
        let max_norm = if cfg.clip > 0.0 {
            cfg.clip
        } else {
            f32::INFINITY
        };
        let (loss, clipped) = match replicas.as_mut() {
            None => {
                let loss = accumulate_scaled(&model, &micro, b, t, loss_scale);
                if poison && let Some(mut g) = params[0].grad() {
                    g[0] = f32::NAN;
                    params[0].set_grad(g);
                }
                let clipped = clip_grad_norm_scaled(&params, max_norm, loss_scale);
                if clipped.is_ok() {
                    opt.step(&params, lr);
                }
                params.iter().for_each(|p| p.zero_grad());
                (loss, clipped)
            }
            Some(r) => {
                // every replica: its share, all-reduce, clip, AdamW, zero_grad
                let args = StepArgs {
                    batch_size: b,
                    ctx_len: t,
                    loss_scale,
                    max_norm,
                    lr,
                    poison,
                    sync: false,
                };
                let o = r
                    .step(&model, &params, &mut opt, &micro, &args)
                    .map_err(|e| format!("step {}: {e}", step + 1))?;
                if step == start {
                    say(&format!(
                        "data parallel: {} gradient values all-reduced over {} replicas ({}), {:.1} ms at the first step",
                        o.sync.elements,
                        r.size(),
                        o.sync.transport,
                        o.sync.exchange_s * 1e3
                    ));
                }
                allreduce_s += o.sync.exchange_s;
                (o.loss, o.clip)
            }
        };
        match clipped {
            Ok(n) => {
                gnorm = n;
                consecutive = 0;
                win = (win.0 + loss, win.1 + 1);
                if let Some(sc) = scaler.as_mut() {
                    sc.update(true);
                }
            }
            Err(e) => {
                skipped.push(step + 1);
                // fp16: halve the scale; a halving means the overflow was the scale's doing
                let change = scaler.as_mut().map(|sc| sc.update(false));
                if change == Some(ScaleChange::Halved) {
                    say(&format!(
                        "step {}: skipped, fp16 overflow at loss scale {loss_scale} ({e}); loss \
                         scale now {}; {} skipped so far",
                        step + 1,
                        scaler.as_ref().map_or(1.0, LossScaler::scale),
                        skipped.len()
                    ));
                } else {
                    consecutive += 1;
                    say(&format!(
                        "step {}: skipped, {e} (loss {loss}); {} skipped so far",
                        step + 1,
                        skipped.len()
                    ));
                    if cfg.max_skips > 0 && consecutive >= cfg.max_skips {
                        return Err(format!(
                            "aborting: {consecutive} consecutive steps had non-finite gradients \
                             (max_skips {}); skipped steps: {}. The last checkpoint is still the \
                             last good state.",
                            cfg.max_skips,
                            join_u64(&skipped)
                        ));
                    }
                }
            }
        }

        let done = step + 1;
        end = done;
        let is_eval = done % cfg.eval_interval == 0 || done == cfg.steps;
        if done % cfg.log_interval == 0 || is_eval {
            let val = if is_eval { Some(eval()) } else { None };
            let now = Instant::now();
            let secs = now.duration_since(last_log.1).as_secs_f64();
            let tok_s = ((done - last_log.0) as usize * b * accum * t) as f64 / secs.max(1e-9);
            last_log = (done, now);
            let train_loss = win.0 / win.1 as f32; // NaN if every step since the last row was skipped
            win = (0.0, 0);
            let val_s = val.map(|v| format!("{v:.5}")).unwrap_or_default();
            writeln!(
                log,
                "{done},{lr:.4e},{train_loss:.5},{val_s},{gnorm:.4},{tok_s:.1},{:.1}{}",
                elapsed(&t0),
                scale_col(&scaler)
            )
            .map_err(err("log.csv"))?;
            log.flush().map_err(err("log.csv"))?;
            let steps_since = (done - last_log_step) as f64;
            last_log_step = done;
            say(&format!(
                "step {done:>5}/{}  train {train_loss:.4}{}  lr {lr:.2e}  |g| {gnorm:.2}  {tok_s:.0} tok/s{}{}",
                cfg.steps,
                val.map(|v| format!("  val {v:.4}")).unwrap_or_default(),
                scaler
                    .as_ref()
                    .map(|sc| format!("  scale {}", sc.scale()))
                    .unwrap_or_default(),
                if replicas.is_some() {
                    format!(
                        "  all-reduce {:.1} ms/step",
                        allreduce_s * 1e3 / steps_since
                    )
                } else {
                    String::new()
                }
            ));
            allreduce_s = 0.0;
            if let Some(v) = val
                && v < best_val
            {
                best_val = v;
                save_best(v, done)?;
            }
        }
        if done % cfg.ckpt_interval == 0 || done == cfg.steps {
            let mut extra_vals = vec![
                (meta::TRAJECTORY, trajectory.clone()),
                (meta::MODEL, model_spec.clone()),
                (meta::VOCAB, vocab_s.clone()),
                (meta::DATASET, dataset_fp.clone()),
                (meta::DATA_DIR, data_dir.clone()),
                (meta::TOKENIZER, ds.manifest.tokenizer_sha256.clone()),
                (
                    meta::SAMPLER,
                    SamplerState {
                        seed: cfg.data_seed,
                        step: done,
                    }
                    .encode(),
                ),
                (meta::BEST_VAL, best_val.to_string()),
                (meta::SKIPPED, join_u64(&skipped)),
                (meta::WINDOW, format!("{}:{}", win.0.to_bits(), win.1)),
            ];
            if let Some(sc) = &scaler {
                extra_vals.push((meta::LOSS_SCALER, sc.encode()));
            }
            let extra: Vec<(&str, &str)> =
                extra_vals.iter().map(|(k, v)| (*k, v.as_str())).collect();
            if let Some(r) = &replicas {
                // what this replica saves is what every replica holds
                r.check_in_sync(&params, &opt)
                    .map_err(|e| format!("step {done}: {e}"))?;
            }
            checkpoint::save(&ckpt_path, &model, &opt, done, cfg.data_seed, &extra)
                .map_err(err(&ckpt_path))?;
            if cfg.sample_tokens > 0 {
                let s = sample(cfg.sample_tokens)?;
                let mut f = OpenOptions::new()
                    .append(true)
                    .open(&samples_path)
                    .map_err(err(&samples_path))?;
                writeln!(f, "===== step {done} (best val {best_val:.4}) =====\n{s}\n")
                    .map_err(err(&samples_path))?;
            }
        }
        if cfg.stop_after > 0 && done == cfg.stop_after && done < cfg.steps {
            say(&format!("stop_after {done}: stopping as if killed"));
            stopped = true;
            break;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    Ok(Summary {
        start_step: start,
        end_step: end,
        best_val,
        skipped,
        params: model.num_params(),
        tokens_per_s: ((end - start) as usize * b * accum * t) as f64 / secs.max(1e-9),
        stopped,
        loss_scale: scaler.as_ref().map(LossScaler::scale),
    })
}
