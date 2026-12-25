//! Candle side of the M6 benchmarks (CPU device, default features: pure-Rust `gemm` matmul).
//! Flags: see `bench_common`.
//!
//! The model is written out by hand on `candle_core::Tensor` so its arithmetic matches Ferrite's
//! GPT-2 exactly (`[in, out]` Linear weights, fused q|k|v, tied head, GELU-tanh, LayerNorm eps
//! 1e-5). Two paths, as a Candle user would write them:
//!
//! - `forward` (inference) uses Candle's fused CPU kernels `candle_nn::ops::layer_norm` and
//!   `softmax_last_dim` (what `candle_nn::LayerNorm` picks for contiguous input).
//! - `train` cannot: those fused ops are applied with `apply_op*_no_bwd` and record no gradient.
//!   It uses the differentiable compositions (`candle_nn::ops::softmax`, LayerNorm from
//!   mean/sub/sqr/div), which is also what `candle_nn::LayerNorm` falls back to.
//!
//! AdamW is `candle_nn::AdamW` (decoupled decay: θ·(1 − lr·λ) − lr·m̂/(√v̂ + ε), the same update as
//! Ferrite's), as two optimizers so that only matrices are decayed.
use std::collections::HashMap;
use std::hint::black_box;

use anyhow::{Context, Result, bail};
use bench_common::{Args, ModelCfg, OptimCfg, Report, randn, read_batch, time_reps};
use candle_core::{D, DType, Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use serde_json::json;

const EPS: f64 = 1e-5;

fn main() -> Result<()> {
    let args = Args::from_env()?;
    let out = args.path("out")?;
    let warmup = args.usize_or("warmup", 3)?;
    let reps = args.usize_or("reps", 10)?;
    let mut rep = Report::new("candle", "cpu", &args);
    rep.set("threads", json!(candle_core::utils::get_num_threads()));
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
    let dev = Device::Cpu;
    let a = Tensor::from_vec(randn(n * n, 1.0, 1), (n, n), &dev)?;
    let b = Tensor::from_vec(randn(n * n, 1.0, 2), (n, n), &dev)?;
    rep.set("params", json!({"m": n, "k": n, "n": n, "dtype": "f32"}));
    rep.set("flops_per_rep", json!(2.0 * (n as f64).powi(3)));
    rep.set("weights", json!("random-per-framework"));
    time_reps(warmup, reps, || {
        black_box(a.matmul(&b)?);
        Ok(())
    })
}

/// `y = x @ w + b`, `w` `[in, out]`.
struct Lin {
    w: Tensor,
    b: Tensor,
}

impl Lin {
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.matmul(&self.w)?.broadcast_add(&self.b)?)
    }
}

struct Ln {
    w: Tensor,
    b: Tensor,
}

impl Ln {
    fn fwd(&self, x: &Tensor, fused: bool) -> Result<Tensor> {
        if fused {
            return Ok(candle_nn::ops::layer_norm(x, &self.w, &self.b, EPS as f32)?);
        }
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let xn = xc.broadcast_div(&(var + EPS)?.sqrt()?)?;
        Ok(xn.broadcast_mul(&self.w)?.broadcast_add(&self.b)?)
    }
}

struct Block {
    ln1: Ln,
    qkv: Lin,
    proj: Lin,
    ln2: Ln,
    fc: Lin,
    mproj: Lin,
}

struct Gpt {
    cfg: ModelCfg,
    wte: Tensor,
    wpe: Tensor,
    blocks: Vec<Block>,
    lnf: Ln,
    /// `[T, T]` additive causal mask: 0 on and below the diagonal, −∞ above.
    mask: Tensor,
}

impl Gpt {
    /// Build from named tensors (plain tensors for inference, `Var` tensors for training);
    /// every shape is checked.
    fn new(cfg: ModelCfg, map: &HashMap<String, Tensor>) -> Result<Gpt> {
        let (v, c) = (cfg.vocab, cfg.n_embd);
        let get = |name: &str, shape: &[usize]| -> Result<Tensor> {
            let t = map
                .get(name)
                .with_context(|| format!("weights file has no tensor {name}"))?;
            if t.dims() != shape {
                bail!("{name}: file {:?}, model {shape:?}", t.dims());
            }
            if t.dtype() != DType::F32 {
                bail!("{name}: dtype {:?}, expected f32", t.dtype());
            }
            Ok(t.clone())
        };
        let lin = |p: &str, i: usize, o: usize| -> Result<Lin> {
            Ok(Lin {
                w: get(&format!("{p}.w"), &[i, o])?,
                b: get(&format!("{p}.b"), &[o])?,
            })
        };
        let ln = |p: &str| -> Result<Ln> {
            Ok(Ln {
                w: get(&format!("{p}.w"), &[c])?,
                b: get(&format!("{p}.b"), &[c])?,
            })
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("h{i}");
            blocks.push(Block {
                ln1: ln(&format!("{p}.ln1"))?,
                qkv: lin(&format!("{p}.attn.qkv"), c, 3 * c)?,
                proj: lin(&format!("{p}.attn.proj"), c, c)?,
                ln2: ln(&format!("{p}.ln2"))?,
                fc: lin(&format!("{p}.mlp.fc"), c, 4 * c)?,
                mproj: lin(&format!("{p}.mlp.proj"), 4 * c, c)?,
            });
        }
        let expected = 2 + 12 * cfg.n_layer + 2; // wte, wpe, 12 per block, lnf
        if map.len() != expected {
            bail!("weights file has {} tensors, the model uses {expected}", map.len());
        }
        let t = cfg.seq;
        let mask: Vec<f32> = (0..t * t)
            .map(|k| if k % t > k / t { f32::NEG_INFINITY } else { 0.0 })
            .collect();
        Ok(Gpt {
            cfg,
            wte: get("wte", &[v, c])?,
            wpe: get("wpe", &[cfg.ctx, c])?,
            blocks,
            lnf: ln("lnf")?,
            mask: Tensor::from_vec(mask, (t, t), &Device::Cpu)?,
        })
    }

    /// Logits `[B·T, V]` for ids `[B·T]` (u32).
    fn forward(&self, ids: &Tensor, fused: bool) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, t, c, h) = (cfg.batch, cfg.seq, cfg.n_embd, cfg.n_head);
        let d = c / h;
        let scale = 1.0 / (d as f64).sqrt();
        let x = self.wte.index_select(ids, 0)?.reshape((b, t, c))?;
        let mut x = x.broadcast_add(&self.wpe.narrow(0, 0, t)?)?.reshape((b * t, c))?;
        for blk in &self.blocks {
            // attention: [B·T, 3C] -> [B,T,3,H,D] -> [3,B,H,T,D]
            let qkv = blk
                .qkv
                .fwd(&blk.ln1.fwd(&x, fused)?)?
                .reshape((b, t, 3, h, d))?
                .permute((2, 0, 3, 1, 4))?
                .contiguous()?;
            let (q, k, v) = (qkv.get(0)?, qkv.get(1)?, qkv.get(2)?);
            let att = (q.matmul(&k.t()?)? * scale)?.broadcast_add(&self.mask)?;
            let att = if fused {
                candle_nn::ops::softmax_last_dim(&att)?
            } else {
                candle_nn::ops::softmax(&att, D::Minus1)?
            };
            let y = att.matmul(&v)?.transpose(1, 2)?.reshape((b * t, c))?;
            x = (x + blk.proj.fwd(&y)?)?;
            let m = blk.mproj.fwd(&blk.fc.fwd(&blk.ln2.fwd(&x, fused)?)?.gelu()?)?;
            x = (x + m)?;
        }
        let x = self.lnf.fwd(&x, fused)?;
        Ok(x.matmul(&self.wte.t()?)?)
    }
}

fn load(args: &Args, rep: &mut Report) -> Result<(ModelCfg, HashMap<String, Tensor>)> {
    let cfg = ModelCfg::from_args(args)?;
    let path = args.path("weights")?;
    let map = candle_core::safetensors::load(&path, &Device::Cpu)
        .with_context(|| format!("loading {}", path.display()))?;
    rep.set("params", cfg.to_json());
    rep.set("weights", json!("shared-safetensors"));
    Ok((cfg, map))
}

fn batch_tensors(args: &Args, cfg: &ModelCfg) -> Result<(Tensor, Tensor)> {
    let batch = read_batch(&args.path("batch")?, cfg)?;
    let n = cfg.batch * cfg.seq;
    Ok((
        Tensor::from_vec(batch.inputs, (n,), &Device::Cpu)?,
        Tensor::from_vec(batch.targets, (n,), &Device::Cpu)?,
    ))
}

fn forward(args: &Args, rep: &mut Report, warmup: usize, reps: usize) -> Result<Vec<f64>> {
    let (cfg, map) = load(args, rep)?;
    let model = Gpt::new(cfg, &map)?;
    let (x, y) = batch_tensors(args, &cfg)?;
    // sanity values, untimed
    let logits = model.forward(&x, true)?;
    let head: Vec<f32> = logits.flatten_all()?.narrow(0, 0, 8)?.to_vec1()?;
    let loss = candle_nn::loss::cross_entropy(&logits, &y)?.to_scalar::<f32>()?;
    rep.set("forward_loss", json!(loss));
    rep.set("logits_head", json!(head));
    rep.note("forward uses Candle's fused CPU layer_norm and softmax_last_dim kernels");
    time_reps(warmup, reps, || {
        black_box(model.forward(&x, true)?);
        Ok(())
    })
}

fn train(args: &Args, rep: &mut Report, warmup: usize, reps: usize) -> Result<Vec<f64>> {
    let (cfg, map) = load(args, rep)?;
    let oc = OptimCfg::from_args(args)?;
    let mut decay = Vec::new();
    let mut no_decay = Vec::new();
    let mut tracked = HashMap::new();
    for (name, t) in &map {
        let var = Var::from_tensor(t)?;
        tracked.insert(name.clone(), var.as_tensor().clone());
        if t.rank() >= 2 {
            decay.push(var);
        } else {
            no_decay.push(var);
        }
    }
    let model = Gpt::new(cfg, &tracked)?;
    let (x, y) = batch_tensors(args, &cfg)?;
    let p = |wd: f64| ParamsAdamW {
        lr: oc.lr,
        beta1: oc.beta1,
        beta2: oc.beta2,
        eps: oc.eps,
        weight_decay: wd,
    };
    let mut opt_decay = AdamW::new(decay, p(oc.weight_decay))?;
    let mut opt_no_decay = AdamW::new(no_decay, p(0.0))?;
    rep.set("optimizer", oc.to_json());
    rep.set("weight_decay_scope", json!("ndim>=2"));
    rep.note("train uses differentiable softmax/LayerNorm compositions (Candle's fused CPU ops have no backward)");
    let mut losses = Vec::new();
    let times = time_reps(warmup, reps, || {
        let logits = model.forward(&x, false)?;
        let loss = candle_nn::loss::cross_entropy(&logits, &y)?;
        losses.push(loss.to_scalar::<f32>()?);
        let grads = loss.backward()?;
        opt_decay.step(&grads)?;
        opt_no_decay.step(&grads)?;
        Ok(())
    })?;
    rep.set("losses", json!(losses));
    rep.set("tokens_per_rep", json!(cfg.batch * cfg.seq));
    Ok(times)
}
