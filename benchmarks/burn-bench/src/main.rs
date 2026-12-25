//! Burn 0.22 side of the M6 benchmarks. Flags: see `bench_common`, plus
//! `--backend flex|ndarray` (default `flex`).
//!
//! # Backends
//!
//! Burn 0.22 picks the backend at runtime through its `Device`: `Device::flex()` (Flex, Burn's
//! pure-Rust CPU backend, `gemm` crate matmul) or `Device::ndarray()` (NdArray, deprecated in
//! 0.22 in favour of Flex, `matrixmultiply` matmul). Both are compiled in; `--backend` chooses.
//! Training wraps the same device with `device.autodiff()`. Both backends are eager (each op runs
//! to completion on the calling thread / rayon pool before it returns); every timed closure still
//! ends with `Device::sync()`, which is a no-op for eager backends, so the timing stays correct
//! even if a lazy backend were swapped in.
//!
//! # Threads
//!
//! - Flex (`rayon` feature): element-wise/reduction kernels use rayon's global pool, and large
//!   matmuls call `gemm` with `Parallelism::Rayon(0)`, i.e. `rayon::current_num_threads()` of the
//!   same global pool. `RAYON_NUM_THREADS` controls everything. Matmuls below 192³
//!   multiply-adds run single-threaded (batched ones parallelise over the batch instead).
//! - NdArray (`multi-threads`): rayon's global pool (`RAYON_NUM_THREADS`) for its parallel loops,
//!   including batched matmul, which runs one `matrixmultiply` GEMM per batch entry in parallel.
//!   Each `matrixmultiply` GEMM additionally uses its own thread pool sized by
//!   `MATMUL_NUM_THREADS` (default: physical cores) and capped at 4 threads (matrixmultiply
//!   0.3.11 `MAX_THREADS = 4`). So a single 2-D SGEMM on NdArray uses at most 4 threads.
//! - `OMP_NUM_THREADS` is irrelevant: no BLAS/OpenMP is compiled in.
//!
//! # Model
//!
//! Written out on Burn tensors so the arithmetic is op-for-op the spec (same as Ferrite/Candle):
//! `burn::tensor::module::linear` (`y = x @ W + b`, `W` `[in, out]`, the op `burn_nn::Linear`
//! uses), `burn::tensor::module::layer_norm` (biased variance, eps 1e-5), explicit attention
//! (`q·kᵀ/√D`, additive −∞ causal mask, `softmax` over the last dim, `·v`), GELU-tanh written
//! out, tied head `x · wteᵀ`, and cross-entropy as `log_softmax` + `gather` + mean. Burn's fused
//! `burn::tensor::module::attention` is deliberately not used, so attention matches the spec's
//! (and the PyTorch "math" path's) operations.
//!
//! # Weights
//!
//! The shared safetensors file is parsed by hand (8-byte header length, JSON header, raw
//! little-endian f32 data) and each tensor becomes a `Param::from_tensor` leaf of a
//! `#[derive(Module)]` tree whose field layout mirrors the file's names. This avoids Burn's
//! store/recorder machinery, whose name remapping and Linear-layout handling would be one more
//! thing to get exactly right without being able to run it; the hand path checks every name,
//! shape and dtype itself. `Param::from_tensor` marks a leaf `require_grad` when it is created on
//! an autodiff device, which is all the train benchmark needs.
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use bench_common::{Args, ModelCfg, OptimCfg, Report, randn, read_batch, time_reps};
use burn::module::{Module, Param, ParamGroup, ParamId};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::module::{embedding, layer_norm, linear};
use burn::tensor::{Device, Int, Tensor, TensorData};
use serde_json::{Value, json};

const LN_EPS: f64 = 1e-5;

fn main() -> Result<()> {
    let args = Args::from_env()?;
    let out = args.path("out")?;
    let warmup = args.usize_or("warmup", 3)?;
    let reps = args.usize_or("reps", 10)?;
    let backend = args.str_or("backend", "flex").to_string();
    let device = base_device(&backend)?;
    let mut rep = Report::new("burn", &backend, &args);
    rep.set("threads", json!(rayon::current_num_threads()));
    threads_note(&backend, &mut rep);
    let times = match args.str_or("bench", "") {
        "sgemm" => sgemm(&args, &mut rep, warmup, reps, &device)?,
        "forward" => forward(&args, &mut rep, warmup, reps, &device)?,
        "train" => train(&args, &mut rep, warmup, reps, &device)?,
        other => bail!("unknown --bench {other:?} (sgemm, forward, train)"),
    };
    rep.finish(&out, warmup, &times)
}

/// The inference (non-autodiff) device for `--backend`.
#[allow(deprecated)] // `Device::ndarray` is deprecated in Burn 0.22; benchmarking it is the point
fn base_device(backend: &str) -> Result<Device> {
    match backend {
        "flex" => Ok(Device::flex()),
        "ndarray" => Ok(Device::ndarray()),
        other => bail!("unknown --backend {other:?} (flex, ndarray)"),
    }
}

fn threads_note(backend: &str, rep: &mut Report) {
    let rayon_n = rayon::current_num_threads();
    match backend {
        "flex" => rep.note(format!(
            "threads: Flex runs element-wise ops and gemm (Parallelism::Rayon(0)) on rayon's global \
             pool = {rayon_n} threads (RAYON_NUM_THREADS); matmuls under 192^3 MACs are \
             single-threaded"
        )),
        _ => {
            // mirrors matrixmultiply 0.3.11 `threading.rs`
            let mm = match std::env::var("MATMUL_NUM_THREADS") {
                Ok(s) if !s.is_empty() => match s.parse::<usize>() {
                    Ok(n) => format!("{} (MATMUL_NUM_THREADS={n}, capped at 4)", n.clamp(1, 4)),
                    Err(_) => format!("1 (MATMUL_NUM_THREADS={s:?} does not parse)"),
                },
                _ => "min(physical cores, 4) (MATMUL_NUM_THREADS unset)".to_string(),
            };
            rep.note(format!(
                "threads: NdArray parallel loops (incl. batched matmul over the batch) use rayon's \
                 global pool = {rayon_n} threads (RAYON_NUM_THREADS); each matrixmultiply GEMM uses \
                 its own pool of {mm} threads (matrixmultiply 0.3 MAX_THREADS = 4), so a single 2-D \
                 SGEMM uses at most 4 threads"
            ));
        }
    }
    rep.note("OMP_NUM_THREADS has no effect: no BLAS/OpenMP is compiled into either Burn backend");
}

/// Wait for the device. Flex and NdArray are eager, so this returns at once, but it keeps the
/// timed closures honest for any backend that queues work.
fn sync(device: &Device) -> Result<()> {
    device
        .sync()
        .map_err(|e| anyhow!("Burn device sync failed: {e}"))
}

fn sgemm(
    args: &Args,
    rep: &mut Report,
    warmup: usize,
    reps: usize,
    device: &Device,
) -> Result<Vec<f64>> {
    let n = args.usize_or("n", 1024)?;
    let a = Tensor::<2>::from_data(TensorData::new(randn(n * n, 1.0, 1), [n, n]), device);
    let b = Tensor::<2>::from_data(TensorData::new(randn(n * n, 1.0, 2), [n, n]), device);
    rep.set("params", json!({"m": n, "k": n, "n": n, "dtype": "f32"}));
    rep.set("flops_per_rep", json!(2.0 * (n as f64).powi(3)));
    rep.set("weights", json!("random-per-framework"));
    // Not an autodiff device: no graph is recorded. Cloning a tensor only bumps a refcount.
    time_reps(warmup, reps, || {
        let c = a.clone().matmul(b.clone());
        sync(device)?;
        black_box(c);
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------
// Weights file
// ---------------------------------------------------------------------------------------------

/// A parsed safetensors file: the raw bytes plus, per tensor, (dtype, shape, byte range).
struct SafeTensors {
    source: String,
    data: Vec<u8>,
    entries: HashMap<String, (String, Vec<usize>, usize, usize)>,
    used: HashSet<String>,
}

impl SafeTensors {
    fn open(path: &Path) -> Result<SafeTensors> {
        let source = path.display().to_string();
        let bytes = std::fs::read(path).with_context(|| format!("reading {source}"))?;
        if bytes.len() < 8 {
            bail!("{source} is too short to be a safetensors file");
        }
        let mut len8 = [0u8; 8];
        len8.copy_from_slice(&bytes[..8]);
        let header_len = usize::try_from(u64::from_le_bytes(len8))
            .with_context(|| format!("{source}: header length does not fit in usize"))?;
        let header_end = 8usize
            .checked_add(header_len)
            .filter(|&e| e <= bytes.len())
            .with_context(|| format!("{source}: header length {header_len} exceeds the file"))?;
        let header: Value = serde_json::from_slice(&bytes[8..header_end])
            .with_context(|| format!("{source}: header is not valid JSON"))?;
        let obj = header
            .as_object()
            .with_context(|| format!("{source}: header is not a JSON object"))?;
        let data_len = bytes.len() - header_end;
        let mut entries = HashMap::new();
        for (name, info) in obj {
            if name == "__metadata__" {
                continue;
            }
            let bad = || anyhow!("{source}: malformed header entry for tensor {name}");
            let dtype = info.get("dtype").and_then(Value::as_str).ok_or_else(bad)?;
            let shape = info
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(bad)?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(bad))
                .collect::<Result<Vec<usize>>>()?;
            let offs = info
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(bad)?;
            if offs.len() != 2 {
                return Err(bad());
            }
            let start = offs[0].as_u64().ok_or_else(bad)? as usize;
            let end = offs[1].as_u64().ok_or_else(bad)? as usize;
            if start > end || end > data_len {
                bail!("{source}: tensor {name} has data offsets {start}..{end} outside the data");
            }
            entries.insert(name.clone(), (dtype.to_string(), shape, start, end));
        }
        let mut bytes = bytes;
        let data = bytes.split_off(header_end);
        Ok(SafeTensors {
            source,
            data,
            entries,
            used: HashSet::new(),
        })
    }

    /// The values of tensor `name`, which must be f32 with exactly `shape`.
    fn f32s(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let src = &self.source;
        let (dtype, file_shape, start, end) = self
            .entries
            .get(name)
            .with_context(|| format!("{src} has no tensor {name}"))?;
        if file_shape.as_slice() != shape {
            bail!("{name}: shape in {src} is {file_shape:?}, the model needs {shape:?}");
        }
        if dtype != "F32" {
            bail!("{name}: dtype in {src} is {dtype}, expected F32");
        }
        let numel: usize = shape.iter().product();
        if end - start != numel * 4 {
            bail!(
                "{name}: {} bytes in {src} for shape {shape:?}, expected {}",
                end - start,
                numel * 4
            );
        }
        let vals = self.data[*start..*end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.used.insert(name.to_string());
        Ok(vals)
    }

    /// A trainable parameter on `device` holding tensor `name`.
    fn param<const D: usize>(
        &mut self,
        name: &str,
        shape: [usize; D],
        device: &Device,
    ) -> Result<Param<Tensor<D>>> {
        let vals = self.f32s(name, &shape)?;
        let t = Tensor::<D>::from_data(TensorData::new(vals, shape), device);
        // On an autodiff device this marks the leaf require_grad; on a plain device it is a
        // detached constant.
        Ok(Param::from_tensor(t))
    }

    /// Error on tensors the model did not consume (optimizer state, `opt.*`, is ignored, as in
    /// Ferrite's loader).
    fn check_all_used(&self) -> Result<()> {
        let mut extra: Vec<&str> = self
            .entries
            .keys()
            .filter(|k| !k.starts_with("opt.") && !self.used.contains(*k))
            .map(String::as_str)
            .collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            bail!("{} has tensors the model does not use: {extra:?}", self.source);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

/// `y = x @ w + b`, `w` `[in, out]`.
#[derive(Module, Debug)]
struct Lin {
    w: Param<Tensor<2>>,
    b: Param<Tensor<1>>,
}

impl Lin {
    fn load(st: &mut SafeTensors, p: &str, i: usize, o: usize, dev: &Device) -> Result<Lin> {
        Ok(Lin {
            w: st.param(&format!("{p}.w"), [i, o], dev)?,
            b: st.param(&format!("{p}.b"), [o], dev)?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        linear(x, self.w.val(), Some(self.b.val()))
    }
}

/// LayerNorm over the last dim, weight + bias, eps 1e-5.
#[derive(Module, Debug)]
struct Ln {
    w: Param<Tensor<1>>,
    b: Param<Tensor<1>>,
}

impl Ln {
    fn load(st: &mut SafeTensors, p: &str, c: usize, dev: &Device) -> Result<Ln> {
        Ok(Ln {
            w: st.param(&format!("{p}.w"), [c], dev)?,
            b: st.param(&format!("{p}.b"), [c], dev)?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        layer_norm(x, self.w.val(), Some(self.b.val()), LN_EPS)
    }
}

#[derive(Module, Debug)]
struct Block {
    ln1: Ln,
    qkv: Lin,
    proj: Lin,
    ln2: Ln,
    fc: Lin,
    mlp_proj: Lin,
}

#[derive(Module, Debug)]
struct Gpt {
    wte: Param<Tensor<2>>,
    wpe: Param<Tensor<2>>,
    h: Vec<Block>,
    lnf: Ln,
}

/// GELU, tanh approximation: `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`. Written out (Burn's
/// `gelu_approximate` is the same formula but cubes via `powf_scalar(3.0)`; plain multiplies
/// avoid depending on how each backend handles `powf` of negative bases).
fn gelu_tanh(x: Tensor<3>) -> Tensor<3> {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2/pi)
    let x3 = x.clone().mul(x.clone()).mul(x.clone());
    let inner = x.clone().add(x3.mul_scalar(0.044715f32)).mul_scalar(SQRT_2_OVER_PI);
    x.mul(inner.tanh().add_scalar(1.0f32)).mul_scalar(0.5f32)
}

/// `[1, 1, T, T]` additive causal mask: 0 where key position j <= query position i, −∞ above.
fn causal_mask(t: usize, device: &Device) -> Tensor<4> {
    let mut m = vec![0.0f32; t * t];
    for i in 0..t {
        for j in (i + 1)..t {
            m[i * t + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::<4>::from_data(TensorData::new(m, [1, 1, t, t]), device)
}

impl Block {
    fn forward(&self, x: Tensor<3>, mask: &Tensor<4>, cfg: &ModelCfg) -> Tensor<3> {
        let x = x.clone().add(self.attn(self.ln1.forward(x), mask, cfg));
        let h = gelu_tanh(self.fc.forward(self.ln2.forward(x.clone())));
        x.add(self.mlp_proj.forward(h))
    }

    fn attn(&self, x: Tensor<3>, mask: &Tensor<4>, cfg: &ModelCfg) -> Tensor<3> {
        let [b, t, c] = x.dims();
        let (nh, hd) = (cfg.n_head, cfg.head_dim());
        let qkv = self.qkv.forward(x); // [B, T, 3C]: q | k | v, each head-major [H, D]
        let heads = |i: usize| {
            qkv.clone()
                .narrow(2, i * c, c)
                .reshape([b, t, nh, hd])
                .swap_dims(1, 2) // [B, H, T, D]
        };
        let (q, k, v) = (heads(0), heads(1), heads(2));
        let scale = 1.0 / (hd as f32).sqrt();
        let att = q.matmul(k.transpose()).mul_scalar(scale).add(mask.clone()); // [B, H, T, T]
        let att = softmax(att, 3);
        let y = att.matmul(v).swap_dims(1, 2).reshape([b, t, c]); // [B, T, C], head-major
        self.proj.forward(y)
    }
}

impl Gpt {
    fn load(st: &mut SafeTensors, cfg: &ModelCfg, dev: &Device) -> Result<Gpt> {
        let c = cfg.n_embd;
        let mut h = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("h{i}");
            h.push(Block {
                ln1: Ln::load(st, &format!("{p}.ln1"), c, dev)?,
                qkv: Lin::load(st, &format!("{p}.attn.qkv"), c, 3 * c, dev)?,
                proj: Lin::load(st, &format!("{p}.attn.proj"), c, c, dev)?,
                ln2: Ln::load(st, &format!("{p}.ln2"), c, dev)?,
                fc: Lin::load(st, &format!("{p}.mlp.fc"), c, 4 * c, dev)?,
                mlp_proj: Lin::load(st, &format!("{p}.mlp.proj"), 4 * c, c, dev)?,
            });
        }
        Ok(Gpt {
            wte: st.param("wte", [cfg.vocab, c], dev)?,
            wpe: st.param("wpe", [cfg.ctx, c], dev)?,
            h,
            lnf: Ln::load(st, "lnf", c, dev)?,
        })
    }

    /// Logits `[B·T, V]` for token ids `[B, T]`.
    fn forward(&self, idx: Tensor<2, Int>, mask: &Tensor<4>, cfg: &ModelCfg) -> Tensor<2> {
        let [b, t] = idx.dims();
        let c = cfg.n_embd;
        let wte = self.wte.val();
        let pos = self.wpe.val().narrow(0, 0, t).reshape([1, t, c]);
        let mut x = embedding(wte.clone(), idx).add(pos); // [B, T, C]
        for blk in &self.h {
            x = blk.forward(x, mask, cfg);
        }
        let x = self.lnf.forward(x).reshape([b * t, c]);
        x.matmul(wte.transpose()) // tied head
    }

    /// Parameters that get no weight decay: biases and LayerNorm weights/biases (ndim < 2).
    fn no_decay_ids(&self) -> Vec<ParamId> {
        let mut ids = vec![self.lnf.w.id, self.lnf.b.id];
        for blk in &self.h {
            ids.extend([blk.ln1.w.id, blk.ln1.b.id, blk.ln2.w.id, blk.ln2.b.id]);
            ids.extend([blk.qkv.b.id, blk.proj.b.id, blk.fc.b.id, blk.mlp_proj.b.id]);
        }
        ids
    }
}

/// Mean cross-entropy over all rows: `−mean(log_softmax(logits)[row, target])`. Written out:
/// plain log-softmax + gather, no smoothing, no weighting, no padding mask.
fn cross_entropy(logits: Tensor<2>, targets: Tensor<2, Int>) -> Tensor<1> {
    log_softmax(logits, 1).gather(1, targets).mean().neg()
}

fn load_model(args: &Args, rep: &mut Report, device: &Device) -> Result<(ModelCfg, Gpt)> {
    let mc = ModelCfg::from_args(args)?;
    let path = args.path("weights")?;
    let mut st = SafeTensors::open(&path)?;
    let model = Gpt::load(&mut st, &mc, device)
        .with_context(|| format!("loading {}", path.display()))?;
    st.check_all_used()?;
    if model.num_params() != mc.num_params() {
        bail!(
            "parameter count mismatch: Burn model {} vs benchmark spec {}",
            model.num_params(),
            mc.num_params()
        );
    }
    rep.set("params", mc.to_json());
    rep.set("weights", json!("shared-safetensors"));
    rep.note(
        "model written on Burn tensors: tensor::module::linear / layer_norm / embedding, explicit \
         attention (matmul, 1/sqrt(D) scale, additive -inf causal mask, softmax), GELU-tanh and \
         cross-entropy (log_softmax + gather + mean) written out; Burn's fused attention op and \
         burn_nn loss modules are not used",
    );
    Ok((mc, model))
}

/// Input ids `[B, T]` and targets `[B·T, 1]` as Burn Int tensors (the device's Int dtype: i32
/// on Flex, i64 on NdArray; `from_data` converts).
fn batch_tensors(
    args: &Args,
    mc: &ModelCfg,
    device: &Device,
) -> Result<(Tensor<2, Int>, Tensor<2, Int>)> {
    let batch = read_batch(&args.path("batch")?, mc)?;
    let (b, t) = (mc.batch, mc.seq);
    let to_i64 = |v: &[u32]| v.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>();
    let x = Tensor::<2, Int>::from_data(TensorData::new(to_i64(&batch.inputs), [b, t]), device);
    let y = Tensor::<2, Int>::from_data(TensorData::new(to_i64(&batch.targets), [b * t, 1]), device);
    Ok((x, y))
}

fn forward(
    args: &Args,
    rep: &mut Report,
    warmup: usize,
    reps: usize,
    device: &Device,
) -> Result<Vec<f64>> {
    let (mc, model) = load_model(args, rep, device)?;
    let (x, y) = batch_tensors(args, &mc, device)?;
    let mask = causal_mask(mc.seq, device);
    // sanity values, untimed: loss of the shared weights on the shared batch, first logits
    let logits = model.forward(x.clone(), &mask, &mc);
    let numel = mc.batch * mc.seq * mc.vocab;
    let head: Vec<f32> = logits
        .clone()
        .reshape([numel])
        .narrow(0, 0, numel.min(8))
        .try_into_vec_as::<f32>()
        .map_err(|e| anyhow!("reading logits: {e}"))?;
    let loss: f32 = cross_entropy(logits, y)
        .try_into_scalar::<f32>()
        .map_err(|e| anyhow!("reading forward loss: {e}"))?;
    rep.set("forward_loss", json!(loss));
    rep.set("logits_head", json!(head));
    // Inference device (no autodiff): no graph is recorded.
    time_reps(warmup, reps, || {
        let logits = model.forward(x.clone(), &mask, &mc);
        sync(device)?;
        black_box(logits);
        Ok(())
    })
}

fn train(
    args: &Args,
    rep: &mut Report,
    warmup: usize,
    reps: usize,
    base: &Device,
) -> Result<Vec<f64>> {
    let device = base.clone().autodiff();
    let (mc, model) = load_model(args, rep, &device)?;
    let oc = OptimCfg::from_args(args)?;
    let (x, y) = batch_tensors(args, &mc, &device)?;
    let mask = causal_mask(mc.seq, &device);
    // Burn's AdamW: m̂/(√v̂ + ε) with bias correction, decoupled decay w·(1 − lr·λ) — the same
    // update as Ferrite's w − lr·(m̂/(√v̂ + ε) + λw). The default group (all params) decays; a
    // later group (which takes precedence) holds the biases and LayerNorm params with λ = 0.
    let adamw = |wd: f64| {
        AdamWConfig::new()
            .with_beta_1(oc.beta1 as f32)
            .with_beta_2(oc.beta2 as f32)
            .with_epsilon(oc.eps as f32)
            .with_weight_decay(wd as f32)
    };
    let mut opt = adamw(oc.weight_decay).init().with_group(
        ParamGroup::from_ids(model.no_decay_ids()),
        adamw(0.0).build(),
        None,
    );
    rep.set("optimizer", oc.to_json());
    rep.set("weight_decay_scope", json!("ndim>=2"));
    rep.note(
        "AdamW is burn::optim::AdamW (ModuleOptimizer); weight decay on matrices only via \
         ModuleOptimizer::with_group(ParamGroup::from_ids(biases + LayerNorm), AdamW with \
         weight_decay 0); update w·(1 − lr·λ) − lr·m̂/(√v̂ + ε), algebraically Ferrite's update \
         (Burn keeps betas/eps in f32 and forms lr·λ in f64)",
    );
    rep.note(
        "train: autodiff has no LayerNorm/softmax backward kernels, so under device.autodiff() \
         both run as Burn's default decompositions (mean/sub/mul/sqrt/div; max/sub/exp/sum/div) \
         on the backend's primitive ops; linear and embedding have dedicated autodiff ops",
    );
    let mut slot = Some(model);
    let mut losses = Vec::new();
    let times = time_reps(warmup, reps, || {
        let model = slot.take().context("model lost after a failed step")?;
        let loss = cross_entropy(model.forward(x.clone(), &mask, &mc), y.clone());
        losses.push(
            loss.clone()
                .try_into_scalar::<f32>()
                .map_err(|e| anyhow!("reading training loss: {e}"))?,
        );
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let model = opt.step(oc.lr, model, grads);
        sync(&device)?;
        slot = Some(model);
        Ok(())
    })?;
    rep.set("losses", json!(losses));
    rep.set("tokens_per_rep", json!(mc.batch * mc.seq));
    Ok(times)
}
