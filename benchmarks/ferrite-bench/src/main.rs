//! Ferrite side of the M6 benchmarks. Flags: see `bench_common`.
//!
//! - `sgemm`: `Tensor::matmul` of two n×n f32 tensors (no autograd graph: neither input tracks
//!   gradients).
//! - `forward`: `Gpt::forward` (logits `[B·T, V]`) under `no_grad`.
//! - `train`: zero grads, forward, cross-entropy, backward, AdamW step (Ferrite's own AdamW, which
//!   decays matrices only).
use std::hint::black_box;

use anyhow::{Context, Result, bail};
use bench_common::{Args, ModelCfg, OptimCfg, Report, randn, read_batch, time_reps};
use ferrite_core::{Tensor, no_grad};
use ferrite_nn::{AdamW, Arch, Config, Gpt, Module};
use serde_json::json;

fn main() -> Result<()> {
    let args = Args::from_env()?;
    let out = args.path("out")?;
    let warmup = args.usize_or("warmup", 3)?;
    let reps = args.usize_or("reps", 10)?;
    let mut rep = Report::new("ferrite", "cpu", &args);
    rep.set("threads", json!(rayon::current_num_threads()));
    let times = match args.str_or("bench", "") {
        "sgemm" => sgemm(&args, &mut rep, warmup, reps)?,
        "forward" => forward(&args, &mut rep, warmup, reps)?,
        "train" => train(&args, &mut rep, warmup, reps)?,
        other => bail!("unknown --bench {other:?} (sgemm, forward, train)"),
    };
    rep.finish(&out, warmup, &times)
}

fn sgemm(args: &Args, rep: &mut Report, warmup: usize, reps: usize) -> Result<Vec<f64>> {
    let n = args.usize_or("n", 1024)?;
    let a = Tensor::from_vec(randn(n * n, 1.0, 1), &[n, n]);
    let b = Tensor::from_vec(randn(n * n, 1.0, 2), &[n, n]);
    rep.set("params", json!({"m": n, "k": n, "n": n, "dtype": "f32"}));
    rep.set("flops_per_rep", json!(2.0 * (n as f64).powi(3)));
    rep.set("weights", json!("random-per-framework"));
    no_grad(|| {
        time_reps(warmup, reps, || {
            black_box(a.matmul(&b));
            Ok(())
        })
    })
}

fn load_model(args: &Args, rep: &mut Report) -> Result<(ModelCfg, Gpt)> {
    let mc = ModelCfg::from_args(args)?;
    let cfg = Config {
        vocab_size: mc.vocab,
        ctx_len: mc.ctx,
        n_embd: mc.n_embd,
        n_head: mc.n_head,
        n_layer: mc.n_layer,
        arch: Arch::GPT2,
    };
    if cfg.num_params() != mc.num_params() {
        bail!(
            "parameter count mismatch: Ferrite {} vs benchmark spec {}",
            cfg.num_params(),
            mc.num_params()
        );
    }
    let model = Gpt::new(cfg, 0);
    let weights = args.path("weights")?;
    model
        .load_weights(&weights.to_string_lossy())
        .with_context(|| format!("loading {}", weights.display()))?;
    rep.set("params", mc.to_json());
    rep.set("weights", json!("shared-safetensors"));
    Ok((mc, model))
}

fn ids(v: &[u32]) -> Vec<usize> {
    v.iter().map(|&t| t as usize).collect()
}

fn forward(args: &Args, rep: &mut Report, warmup: usize, reps: usize) -> Result<Vec<f64>> {
    let (mc, model) = load_model(args, rep)?;
    let batch = read_batch(&args.path("batch")?, &mc)?;
    let (x, y) = (ids(&batch.inputs), ids(&batch.targets));
    let (b, t) = (mc.batch, mc.seq);
    // sanity values, untimed: loss of the shared weights on the shared batch, first logits
    no_grad(|| {
        let logits = model.forward(&x, b, t);
        let head: Vec<f32> = logits.data()[..8].to_vec();
        let loss = logits.cross_entropy(&y).item();
        rep.set("forward_loss", json!(loss));
        rep.set("logits_head", json!(head));
    });
    no_grad(|| {
        time_reps(warmup, reps, || {
            black_box(model.forward(&x, b, t));
            Ok(())
        })
    })
}

fn train(args: &Args, rep: &mut Report, warmup: usize, reps: usize) -> Result<Vec<f64>> {
    let (mc, model) = load_model(args, rep)?;
    let oc = OptimCfg::from_args(args)?;
    let batch = read_batch(&args.path("batch")?, &mc)?;
    let (x, y) = (ids(&batch.inputs), ids(&batch.targets));
    let (b, t) = (mc.batch, mc.seq);
    let params = model.parameter_tensors();
    let mut opt = AdamW::new(&params, oc.weight_decay as f32);
    opt.beta1 = oc.beta1 as f32;
    opt.beta2 = oc.beta2 as f32;
    opt.eps = oc.eps as f32;
    rep.set("optimizer", oc.to_json());
    rep.set("weight_decay_scope", json!("ndim>=2"));
    let mut losses = Vec::new();
    let times = time_reps(warmup, reps, || {
        for p in &params {
            p.zero_grad();
        }
        let loss = model.loss(&x, &y, b, t);
        losses.push(loss.item());
        loss.backward();
        opt.step(&params, oc.lr as f32);
        Ok(())
    })?;
    rep.set("losses", json!(losses));
    rep.set("tokens_per_rep", json!(b * t));
    Ok(times)
}
