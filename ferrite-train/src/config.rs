//! Training configuration: a `key = value` file and/or `--key value` flags.
//!
//! The config file is one `key = value` per line; `#` starts a comment. Unquoted values are
//! trimmed and end at `#`. A value may be double-quoted (`sample_prompt = "Once upon a time"`)
//! and is then taken exactly as written, spaces included (`sample_prompt = "def "` keeps its
//! trailing space), with five escapes: `\"`, `\\`, `\n`, `\t`, `\r`. Any other backslash is
//! literal, so a Windows path reads unchanged unless it is quoted *and* contains one of those
//! pairs (write it unquoted, with `\\`, or with `/`). Anything after the closing quote other than
//! a comment is an error. [`TrainConfig::render_all`] (the run directory's `run.txt`) quotes and
//! escapes each value that needs it, so `run.txt` reads back to the same config.
//!
//! Flags use the same keys with `--` and either `_` or `-` (`--n-layer 4`, `--n_layer=4`); a
//! boolean flag alone means true (`--llama`), and `--no-bias` is `--bias false`. Flags override
//! the file.
//!
//! Every key, its default and meaning is in [`KEYS`] (printed by `ferrite-train help`).
//!
//! `ferrite-train finetune` (LoRA supervised fine-tuning, see [`crate::finetune`]) reads the same
//! file format: the model shape comes from `base`, the optimizer, schedule, batch and logging
//! keys mean what they mean for `train`, `ctx_len` is the length of each prompt+response row, and
//! the `sft_*` / `lora_*` keys configure the data and the adapters.

use ferrite_core::{Device, MatmulPrecision};
use ferrite_nn::{Arch, Config, Mlp, Norm, Pos};

/// (key, default, help)
pub const KEYS: &[(&str, &str, &str)] = &[
    (
        "data",
        "",
        "dataset directory (built by `ferrite-train tokenize`)",
    ),
    (
        "out",
        "runs/train",
        "run directory: ckpt.safetensors, best.safetensors, log.csv, samples.txt, run.txt",
    ),
    ("n_layer", "4", "transformer blocks"),
    ("n_head", "4", "attention heads"),
    (
        "n_kv_head",
        "0",
        "key/value heads for grouped-query attention (0 = n_head)",
    ),
    ("n_embd", "128", "model width"),
    (
        "ctx_len",
        "128",
        "context length T (training windows are T + 1 tokens)",
    ),
    (
        "llama",
        "false",
        "Llama-style: RMSNorm, RoPE, SwiGLU, no Linear biases (individual switches override)",
    ),
    ("norm", "", "layer | rms"),
    ("pos", "", "learned | rope"),
    ("mlp", "", "gelu | swiglu"),
    ("bias", "", "true | false: biases in the Linear layers"),
    (
        "mlp_hidden",
        "0",
        "MLP hidden width (0 = default: 4C for GELU, 8*round(C/3) for SwiGLU)",
    ),
    ("lr", "1e-3", "peak learning rate"),
    (
        "min_lr",
        "1e-4",
        "final learning rate of the cosine schedule",
    ),
    ("warmup", "100", "linear warmup steps"),
    (
        "weight_decay",
        "0.1",
        "AdamW decoupled weight decay (matrices only)",
    ),
    (
        "clip",
        "1.0",
        "global gradient-norm clip (0 = no clipping; non-finite steps are still skipped)",
    ),
    ("batch_size", "16", "micro-batch rows per forward/backward"),
    (
        "grad_accum",
        "1",
        "micro-batches per optimizer step (effective batch = batch_size * grad_accum)",
    ),
    (
        "steps",
        "1000",
        "optimizer steps (also the length of the cosine schedule)",
    ),
    (
        "eval_interval",
        "100",
        "validation every N steps (also at step 0 and at the end)",
    ),
    (
        "eval_iters",
        "20",
        "validation batches of batch_size rows (a fixed set, the same every eval)",
    ),
    (
        "ckpt_interval",
        "250",
        "checkpoint + sample every N steps (and at the end)",
    ),
    ("log_interval", "10", "log.csv / console row every N steps"),
    ("seed", "1337", "weight initialisation seed"),
    (
        "data_seed",
        "0",
        "sampler seed (which windows each step trains on)",
    ),
    (
        "max_skips",
        "10",
        "abort after N consecutive non-finite-gradient steps (0 = never)",
    ),
    (
        "sample_prompt",
        "Once upon a time",
        "prompt for the sample written at each checkpoint",
    ),
    (
        "sample_tokens",
        "64",
        "tokens per checkpoint sample (0 = no samples)",
    ),
    ("threads", "0", "rayon threads (0 = all cores)"),
    (
        "device",
        "cpu",
        "cpu | cuda | cuda:N: where the model, gradients, optimizer state and batches live (cuda needs a build with --features cuda); checkpoints resume on either",
    ),
    (
        "devices",
        "",
        "train only: data parallelism over several GPUs, e.g. cuda:0,cuda:1 (overrides device; grad_accum micro-batches are split evenly, so it must be a multiple of the device count); checkpoints resume on any device count; cpu,cpu runs CPU replicas for testing (no speed-up)",
    ),
    (
        "precision",
        "fp32",
        "fp32 | fp16: fp16 runs the GPU matmuls with fp16 operands and f32 accumulation (tensor cores) plus dynamic loss scaling; weights, optimizer state and activations stay f32 (train only; on the CPU the matmuls stay f32)",
    ),
    (
        "loss_scale_init",
        "65536",
        "fp16: initial loss scale (a power of two in [1, 2^24])",
    ),
    (
        "loss_scale_growth",
        "2000",
        "fp16: double the loss scale after this many consecutive finite steps (it halves, and the step is skipped, on an overflow)",
    ),
    (
        "verify_data",
        "true",
        "hash every shard against the manifest before training",
    ),
    (
        "stop_after",
        "0",
        "testing aid: exit after this many steps, as if killed (0 = off)",
    ),
    (
        "debug_nan_at",
        "",
        "testing aid: poison a gradient with NaN at these steps (1-based, comma-separated)",
    ),
    (
        "base",
        "",
        "finetune: base model (a ferrite-train ckpt/best.safetensors, or a Hugging Face GPT-2 model.safetensors with `tokenizer`)",
    ),
    (
        "sft_data",
        "",
        "finetune: training examples, JSON lines {\"prompt\": ..., \"response\": ...}",
    ),
    (
        "sft_val",
        "",
        "finetune: validation examples (same format; empty = evaluate on the training examples)",
    ),
    (
        "tokenizer",
        "",
        "finetune: tokenizer (file or GPT-2 dir); empty = the base checkpoint's dataset tokenizer",
    ),
    ("lora_rank", "8", "finetune: LoRA rank r"),
    (
        "lora_alpha",
        "16",
        "finetune: LoRA alpha (update scaled by alpha/r, or alpha/sqrt(r) with lora_rslora)",
    ),
    (
        "lora_dropout",
        "0",
        "finetune: dropout on the adapter input during training, in [0, 1)",
    ),
    (
        "lora_rslora",
        "false",
        "finetune: rank-stabilised scaling alpha/sqrt(r)",
    ),
    (
        "lora_targets",
        "q,v",
        "finetune: adapted layers: q,k,v,qkv,o,fc,gate,up,down or groups attn,mlp,all",
    ),
];

/// Keys that change the training trajectory: a checkpoint only resumes under the same values.
pub const TRAJECTORY_KEYS: &[&str] = &[
    "n_layer",
    "n_head",
    "n_kv_head",
    "n_embd",
    "ctx_len",
    "llama",
    "norm",
    "pos",
    "mlp",
    "bias",
    "mlp_hidden",
    "lr",
    "min_lr",
    "warmup",
    "weight_decay",
    "clip",
    "batch_size",
    "grad_accum",
    "steps",
    "seed",
    "data_seed",
    "debug_nan_at",
];

/// Keys that define the model shape (stored in checkpoints so `generate` can rebuild it).
pub const MODEL_KEYS: &[&str] = &[
    "n_layer",
    "n_head",
    "n_kv_head",
    "n_embd",
    "ctx_len",
    "llama",
    "norm",
    "pos",
    "mlp",
    "bias",
    "mlp_hidden",
];

#[derive(Clone, Debug, PartialEq)]
pub struct TrainConfig {
    pub data: String,
    pub out: String,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub ctx_len: usize,
    pub llama: bool,
    pub norm: Option<Norm>,
    pub pos: Option<Pos>,
    pub mlp: Option<Mlp>,
    pub bias: Option<bool>,
    pub mlp_hidden: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: u64,
    pub weight_decay: f32,
    pub clip: f32,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub steps: u64,
    pub eval_interval: u64,
    pub eval_iters: usize,
    pub ckpt_interval: u64,
    pub log_interval: u64,
    pub seed: u64,
    pub data_seed: u64,
    pub max_skips: u64,
    pub sample_prompt: String,
    pub sample_tokens: usize,
    pub threads: usize,
    pub device: Device,
    /// `train` data parallelism: one replica per device (empty: one replica on `device`).
    pub devices: Vec<Device>,
    pub precision: MatmulPrecision,
    pub loss_scale_init: f32,
    pub loss_scale_growth: u64,
    pub verify_data: bool,
    pub stop_after: u64,
    pub debug_nan_at: Vec<u64>,
    pub base: String,
    pub sft_data: String,
    pub sft_val: String,
    pub tokenizer: String,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_dropout: f32,
    pub lora_rslora: bool,
    pub lora_targets: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        let mut c = TrainConfig {
            data: String::new(),
            out: String::new(),
            n_layer: 0,
            n_head: 0,
            n_kv_head: 0,
            n_embd: 0,
            ctx_len: 0,
            llama: false,
            norm: None,
            pos: None,
            mlp: None,
            bias: None,
            mlp_hidden: 0,
            lr: 0.0,
            min_lr: 0.0,
            warmup: 0,
            weight_decay: 0.0,
            clip: 0.0,
            batch_size: 0,
            grad_accum: 0,
            steps: 0,
            eval_interval: 0,
            eval_iters: 0,
            ckpt_interval: 0,
            log_interval: 0,
            seed: 0,
            data_seed: 0,
            max_skips: 0,
            sample_prompt: String::new(),
            sample_tokens: 0,
            threads: 0,
            device: Device::Cpu,
            devices: Vec::new(),
            precision: MatmulPrecision::F32,
            loss_scale_init: 0.0,
            loss_scale_growth: 0,
            verify_data: true,
            stop_after: 0,
            debug_nan_at: Vec::new(),
            base: String::new(),
            sft_data: String::new(),
            sft_val: String::new(),
            tokenizer: String::new(),
            lora_rank: 0,
            lora_alpha: 0.0,
            lora_dropout: 0.0,
            lora_rslora: false,
            lora_targets: String::new(),
        };
        for (k, d, _) in KEYS {
            // the defaults in KEYS are valid by construction (unit test `defaults_parse`)
            let _ = c.set(k, d);
        }
        c
    }
}

/// Keys whose value is free text, set verbatim (no trimming) by [`TrainConfig::set`].
pub const TEXT_KEYS: &[&str] = &[
    "data",
    "out",
    "sample_prompt",
    "base",
    "sft_data",
    "sft_val",
    "tokenizer",
];

/// The value of a config-file line after `=`: a quoted value unescaped (see the module docs),
/// otherwise the text before any `#`, trimmed.
fn parse_value(v: &str) -> Result<String, String> {
    let v = v.trim_start();
    let Some(rest) = v.strip_prefix('"') else {
        return Ok(v.split('#').next().unwrap_or("").trim().to_string());
    };
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                let tail = chars.as_str().trim();
                if !(tail.is_empty() || tail.starts_with('#')) {
                    return Err(format!(
                        "unexpected text {tail:?} after the closing quote (use \\\" for a quote \
                         inside the value)"
                    ));
                }
                return Ok(out);
            }
            '\\' => {
                let next = chars.as_str().chars().next();
                let esc = match next {
                    Some('"') => Some('"'),
                    Some('\\') => Some('\\'),
                    Some('n') => Some('\n'),
                    Some('t') => Some('\t'),
                    Some('r') => Some('\r'),
                    _ => None,
                };
                match esc {
                    Some(c) => {
                        out.push(c);
                        chars.next();
                    }
                    // not an escape: a literal backslash (Windows paths)
                    None => out.push('\\'),
                }
            }
            c => out.push(c),
        }
    }
    Err("unterminated quote".to_string())
}

/// `v` as it appears in a config file: bare when that reads back unchanged, otherwise quoted
/// with `\`, `"` and control characters escaped (the inverse of `parse_value`).
fn quote_value(v: &str) -> String {
    let bare = !v.is_empty()
        && v.trim() == v
        && !v.starts_with('"')
        && !v.contains(['#', ' '])
        && !v.chars().any(char::is_control);
    if bare {
        return v.to_string();
    }
    let mut out = String::with_capacity(v.len() + 2);
    out.push('"');
    for ch in v.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn canon(key: &str) -> String {
    key.trim().replace('-', "_")
}

/// `cpu`, `cuda` (device 0) or `cuda:N`.
fn parse_device(v: &str) -> Result<Device, String> {
    match v {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda(0)),
        o => o
            .strip_prefix("cuda:")
            .and_then(|n| n.parse().ok())
            .map(Device::Cuda)
            .ok_or_else(|| format!("device = {o:?}: expected cpu, cuda or cuda:N")),
    }
}

/// A comma-separated device list (`cuda:0,cuda:1`); empty means none.
fn parse_devices(v: &str) -> Result<Vec<Device>, String> {
    v.split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(|d| parse_device(d).map_err(|e| format!("devices: {e}")))
        .collect()
}

fn parse_bool(v: &str) -> Result<bool, String> {
    match v {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        o => Err(format!("{o:?} is not a boolean (true/false)")),
    }
}

impl TrainConfig {
    /// Set one key from its text value.
    ///
    /// Number, boolean and choice values are trimmed. Free-text values (paths, `sample_prompt`,
    /// see [`TEXT_KEYS`]) are kept exactly as given: `"def "` stays `"def "`.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let key = canon(key);
        let v = if TEXT_KEYS.contains(&key.as_str()) {
            value
        } else {
            value.trim()
        };
        fn num<T: std::str::FromStr>(k: &str, v: &str) -> Result<T, String> {
            v.parse()
                .map_err(|_| format!("{k} = {v:?}: expected a number"))
        }
        match key.as_str() {
            "data" => self.data = v.into(),
            "out" => self.out = v.into(),
            "n_layer" => self.n_layer = num(&key, v)?,
            "n_head" => self.n_head = num(&key, v)?,
            "n_kv_head" => self.n_kv_head = num(&key, v)?,
            "n_embd" => self.n_embd = num(&key, v)?,
            "ctx_len" => self.ctx_len = num(&key, v)?,
            "llama" => self.llama = parse_bool(v).map_err(|e| format!("llama: {e}"))?,
            "norm" => {
                self.norm = match v {
                    "" => None,
                    "layer" => Some(Norm::LayerNorm),
                    "rms" => Some(Norm::RmsNorm),
                    o => return Err(format!("norm = {o:?}: expected layer or rms")),
                }
            }
            "pos" => {
                self.pos = match v {
                    "" => None,
                    "learned" => Some(Pos::Learned),
                    "rope" => Some(Pos::Rope),
                    o => return Err(format!("pos = {o:?}: expected learned or rope")),
                }
            }
            "mlp" => {
                self.mlp = match v {
                    "" => None,
                    "gelu" => Some(Mlp::Gelu),
                    "swiglu" => Some(Mlp::SwiGlu),
                    o => return Err(format!("mlp = {o:?}: expected gelu or swiglu")),
                }
            }
            "bias" => {
                self.bias = match v {
                    "" => None,
                    o => Some(parse_bool(o).map_err(|e| format!("bias: {e}"))?),
                }
            }
            "mlp_hidden" => self.mlp_hidden = num(&key, v)?,
            "lr" => self.lr = num(&key, v)?,
            "min_lr" => self.min_lr = num(&key, v)?,
            "warmup" => self.warmup = num(&key, v)?,
            "weight_decay" => self.weight_decay = num(&key, v)?,
            "clip" => self.clip = num(&key, v)?,
            "batch_size" => self.batch_size = num(&key, v)?,
            "grad_accum" => self.grad_accum = num(&key, v)?,
            "steps" => self.steps = num(&key, v)?,
            "eval_interval" => self.eval_interval = num(&key, v)?,
            "eval_iters" => self.eval_iters = num(&key, v)?,
            "ckpt_interval" => self.ckpt_interval = num(&key, v)?,
            "log_interval" => self.log_interval = num(&key, v)?,
            "seed" => self.seed = num(&key, v)?,
            "data_seed" => self.data_seed = num(&key, v)?,
            "max_skips" => self.max_skips = num(&key, v)?,
            "sample_prompt" => self.sample_prompt = v.into(),
            "sample_tokens" => self.sample_tokens = num(&key, v)?,
            "threads" => self.threads = num(&key, v)?,
            "device" => self.device = parse_device(v)?,
            "devices" => self.devices = parse_devices(v)?,
            "precision" => {
                self.precision = match v {
                    "fp32" | "f32" => MatmulPrecision::F32,
                    "fp16" | "f16" => MatmulPrecision::F16,
                    o => return Err(format!("precision = {o:?}: expected fp32 or fp16")),
                }
            }
            "loss_scale_init" => self.loss_scale_init = num(&key, v)?,
            "loss_scale_growth" => self.loss_scale_growth = num(&key, v)?,
            "verify_data" => {
                self.verify_data = parse_bool(v).map_err(|e| format!("verify_data: {e}"))?
            }
            "stop_after" => self.stop_after = num(&key, v)?,
            "debug_nan_at" => {
                self.debug_nan_at = v
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| num::<u64>("debug_nan_at", s))
                    .collect::<Result<_, _>>()?
            }
            "base" => self.base = v.into(),
            "sft_data" => self.sft_data = v.into(),
            "sft_val" => self.sft_val = v.into(),
            "tokenizer" => self.tokenizer = v.into(),
            "lora_rank" => self.lora_rank = num(&key, v)?,
            "lora_alpha" => self.lora_alpha = num(&key, v)?,
            "lora_dropout" => self.lora_dropout = num(&key, v)?,
            "lora_rslora" => {
                self.lora_rslora = parse_bool(v).map_err(|e| format!("lora_rslora: {e}"))?
            }
            "lora_targets" => self.lora_targets = v.into(),
            other => {
                let known: Vec<&str> = KEYS.iter().map(|k| k.0).collect();
                return Err(format!(
                    "unknown config key {other:?}; known keys: {}",
                    known.join(", ")
                ));
            }
        }
        Ok(())
    }

    /// The current value of a key, as text (inverse of [`TrainConfig::set`]).
    pub fn get(&self, key: &str) -> String {
        let opt = |o: Option<&str>| o.unwrap_or("").to_string();
        match canon(key).as_str() {
            "data" => self.data.clone(),
            "out" => self.out.clone(),
            "n_layer" => self.n_layer.to_string(),
            "n_head" => self.n_head.to_string(),
            "n_kv_head" => self.n_kv_head.to_string(),
            "n_embd" => self.n_embd.to_string(),
            "ctx_len" => self.ctx_len.to_string(),
            "llama" => self.llama.to_string(),
            "norm" => opt(self.norm.map(|n| match n {
                Norm::LayerNorm => "layer",
                Norm::RmsNorm => "rms",
            })),
            "pos" => opt(self.pos.map(|p| match p {
                Pos::Learned => "learned",
                Pos::Rope => "rope",
            })),
            "mlp" => opt(self.mlp.map(|m| match m {
                Mlp::Gelu => "gelu",
                Mlp::SwiGlu => "swiglu",
            })),
            "bias" => self.bias.map(|b| b.to_string()).unwrap_or_default(),
            "mlp_hidden" => self.mlp_hidden.to_string(),
            // `{:?}` prints the shortest text that parses back to the same f32
            "lr" => format!("{:?}", self.lr),
            "min_lr" => format!("{:?}", self.min_lr),
            "warmup" => self.warmup.to_string(),
            "weight_decay" => format!("{:?}", self.weight_decay),
            "clip" => format!("{:?}", self.clip),
            "batch_size" => self.batch_size.to_string(),
            "grad_accum" => self.grad_accum.to_string(),
            "steps" => self.steps.to_string(),
            "eval_interval" => self.eval_interval.to_string(),
            "eval_iters" => self.eval_iters.to_string(),
            "ckpt_interval" => self.ckpt_interval.to_string(),
            "log_interval" => self.log_interval.to_string(),
            "seed" => self.seed.to_string(),
            "data_seed" => self.data_seed.to_string(),
            "max_skips" => self.max_skips.to_string(),
            "sample_prompt" => self.sample_prompt.clone(),
            "sample_tokens" => self.sample_tokens.to_string(),
            "threads" => self.threads.to_string(),
            "device" => self.device.to_string(),
            "devices" => self
                .devices
                .iter()
                .map(Device::to_string)
                .collect::<Vec<_>>()
                .join(","),
            "precision" => self.precision.to_string(),
            "loss_scale_init" => format!("{:?}", self.loss_scale_init),
            "loss_scale_growth" => self.loss_scale_growth.to_string(),
            "verify_data" => self.verify_data.to_string(),
            "stop_after" => self.stop_after.to_string(),
            "debug_nan_at" => self
                .debug_nan_at
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(","),
            "base" => self.base.clone(),
            "sft_data" => self.sft_data.clone(),
            "sft_val" => self.sft_val.clone(),
            "tokenizer" => self.tokenizer.clone(),
            "lora_rank" => self.lora_rank.to_string(),
            "lora_alpha" => format!("{:?}", self.lora_alpha),
            "lora_dropout" => format!("{:?}", self.lora_dropout),
            "lora_rslora" => self.lora_rslora.to_string(),
            "lora_targets" => self.lora_targets.clone(),
            _ => String::new(),
        }
    }

    /// Apply a config file's text (`key = value` lines).
    pub fn apply_file_text(&mut self, text: &str, source: &str) -> Result<(), String> {
        for (i, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| {
                format!("{source}:{}: expected `key = value`, got {line:?}", i + 1)
            })?;
            let v = parse_value(v).map_err(|e| format!("{source}:{}: {e}", i + 1))?;
            self.set(k, &v)
                .map_err(|e| format!("{source}:{}: {e}", i + 1))?;
        }
        Ok(())
    }

    /// Apply `--key value` flags. Returns an error on unknown keys or missing values.
    pub fn apply_flags(&mut self, flags: &[String]) -> Result<(), String> {
        let bool_keys = ["llama", "verify_data", "bias", "lora_rslora"];
        let mut i = 0;
        while i < flags.len() {
            let f = &flags[i];
            let Some(body) = f.strip_prefix("--") else {
                return Err(format!(
                    "unexpected argument {f:?} (flags look like --key value)"
                ));
            };
            if let Some((k, v)) = body.split_once('=') {
                self.set(k, v)?;
                i += 1;
                continue;
            }
            let k = canon(body);
            if k == "no_bias" {
                self.bias = Some(false);
                i += 1;
                continue;
            }
            if k == "config" {
                i += 2; // handled by the caller
                continue;
            }
            if bool_keys.contains(&k.as_str()) {
                match flags.get(i + 1).map(String::as_str) {
                    Some(v) if parse_bool(v).is_ok() => {
                        self.set(&k, v)?;
                        i += 2;
                    }
                    _ => {
                        self.set(&k, "true")?;
                        i += 1;
                    }
                }
                continue;
            }
            let v = flags
                .get(i + 1)
                .ok_or_else(|| format!("--{body} needs a value"))?;
            self.set(&k, v)?;
            i += 2;
        }
        Ok(())
    }

    /// `key=value` lines for the given keys (stable order): checkpoint identity strings.
    pub fn render(&self, keys: &[&str]) -> String {
        keys.iter()
            .map(|k| format!("{k}={}\n", self.get(k)))
            .collect()
    }

    /// All keys, as a config file.
    pub fn render_all(&self) -> String {
        KEYS.iter()
            .map(|(k, _, _)| format!("{k} = {}\n", quote_value(&self.get(k))))
            .collect()
    }

    /// The architecture switches this config selects.
    pub fn arch(&self) -> Arch {
        let mut a = if self.llama { Arch::LLAMA } else { Arch::GPT2 };
        if let Some(n) = self.norm {
            a.norm = n;
        }
        if let Some(p) = self.pos {
            a.pos = p;
        }
        if let Some(m) = self.mlp {
            a.mlp = m;
        }
        if let Some(b) = self.bias {
            a.bias = b;
        }
        a.n_kv_head =
            (self.n_kv_head != 0 && self.n_kv_head != self.n_head).then_some(self.n_kv_head);
        a.mlp_hidden = (self.mlp_hidden != 0).then_some(self.mlp_hidden);
        a
    }

    /// The model config for a vocabulary, validated without panicking.
    pub fn model_config(&self, vocab_size: usize) -> Result<Config, String> {
        let cfg = Config {
            vocab_size,
            ctx_len: self.ctx_len,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_layer: self.n_layer,
            arch: self.arch(),
        };
        if cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.n_head == 0 || cfg.ctx_len == 0 {
            return Err("n_layer, n_embd, n_head and ctx_len must all be positive".into());
        }
        if vocab_size == 0 {
            return Err("vocabulary is empty".into());
        }
        if !cfg.n_embd.is_multiple_of(cfg.n_head) {
            return Err(format!(
                "n_embd {} must be a multiple of n_head {}",
                cfg.n_embd, cfg.n_head
            ));
        }
        let kv = cfg.kv_heads();
        if kv == 0 || !cfg.n_head.is_multiple_of(kv) {
            return Err(format!(
                "n_head {} must be a multiple of n_kv_head {kv}",
                cfg.n_head
            ));
        }
        if cfg.arch.pos == Pos::Rope && !cfg.head_dim().is_multiple_of(2) {
            return Err(format!(
                "RoPE needs an even head size; n_embd / n_head = {}",
                cfg.head_dim()
            ));
        }
        Ok(cfg)
    }

    /// Checks of the training settings (the model is checked by [`TrainConfig::model_config`]).
    pub fn validate_training(&self) -> Result<(), String> {
        if self.data.is_empty() {
            return Err("no dataset: set data = <dir> (built by `ferrite-train tokenize`)".into());
        }
        if self.precision == MatmulPrecision::F16 {
            self.loss_scaler()?;
        }
        self.validate_optimization()
    }

    /// The devices a `train` run uses, one replica each: `devices`, or `device` alone when
    /// `devices` is empty. More than one is data parallelism ([`crate::ddp`]): every device must
    /// be a different GPU, and the `grad_accum` micro-batches of a step are split evenly
    /// between them, so the step (and the run's trajectory) is the same on any device count.
    /// `cpu` may repeat (`cpu,cpu`): CPU replicas share the same cores, so that is for testing
    /// the data-parallel code paths without GPUs, not a speed-up.
    pub fn train_devices(&self) -> Result<Vec<Device>, String> {
        if self.devices.len() <= 1 {
            return Ok(vec![self.devices.first().copied().unwrap_or(self.device)]);
        }
        let n = self.devices.len();
        let list = self.get("devices");
        let cuda = self.devices.iter().filter(|d| d.is_cuda()).count();
        if cuda != 0 && cuda != n {
            return Err(format!(
                "devices = {list}: replicas must be all on GPUs (cuda:N) or all on the CPU"
            ));
        }
        for (i, d) in self.devices.iter().enumerate() {
            if d.is_cuda() && self.devices[..i].contains(d) {
                return Err(format!(
                    "devices = {list}: {d} is listed twice; use one replica per GPU"
                ));
            }
        }
        if !self.grad_accum.is_multiple_of(n) {
            return Err(format!(
                "devices = {list}: grad_accum = {} micro-batches cannot be split evenly over {n} devices; set grad_accum to a multiple of {n} (for the same tokens per step, divide batch_size by the same factor, e.g. batch_size {} x grad_accum {})",
                self.grad_accum,
                (self.batch_size / n).max(1),
                self.grad_accum * n
            ));
        }
        Ok(self.devices.clone())
    }

    /// The dynamic loss scaler of an fp16 run (`loss_scale_init`, `loss_scale_growth`).
    pub fn loss_scaler(&self) -> Result<ferrite_nn::LossScaler, String> {
        ferrite_nn::LossScaler::new(self.loss_scale_init, self.loss_scale_growth)
            .map_err(|e| format!("loss_scale_init / loss_scale_growth: {e}"))
    }

    /// The trajectory identity of a `train` run: [`TRAJECTORY_KEYS`], plus `precision` and the
    /// loss-scaling keys for an fp16 run. An fp32 run renders exactly as before these keys
    /// existed, so checkpoints written before M8 still resume; switching a run between fp32
    /// and fp16 is refused like any other trajectory change.
    pub fn trajectory(&self) -> String {
        let mut t = self.render(TRAJECTORY_KEYS);
        if self.precision == MatmulPrecision::F16 {
            t.push_str(&self.render(&["precision", "loss_scale_init", "loss_scale_growth"]));
        }
        t
    }

    /// Checks of the `finetune` settings: base model, examples, the LoRA keys and the shared
    /// optimizer / schedule / batch keys.
    pub fn validate_finetune(&self) -> Result<(), String> {
        if self.base.is_empty() {
            return Err("no base model: set base = <ckpt.safetensors | model.safetensors>".into());
        }
        if self.sft_data.is_empty() {
            return Err("no training examples: set sft_data = <file.jsonl>".into());
        }
        if self.ctx_len == 0 {
            return Err("ctx_len (the row length) must be at least 1".into());
        }
        self.lora_config().validate()?;
        if self.devices.len() > 1 {
            return Err(format!(
                "devices = {}: finetune runs on one device (data parallelism is implemented for `train`); use device = cuda:N",
                self.get("devices")
            ));
        }
        if self.precision != MatmulPrecision::F32 {
            return Err(format!(
                "precision = {}: finetune runs in fp32 only (mixed precision is implemented for                  `train`)",
                self.precision
            ));
        }
        self.validate_optimization()
    }

    /// The adapters `finetune` attaches (init seed = `seed`).
    pub fn lora_config(&self) -> ferrite_nn::LoraConfig {
        ferrite_nn::LoraConfig {
            rank: self.lora_rank,
            alpha: self.lora_alpha,
            dropout: self.lora_dropout,
            rslora: self.lora_rslora,
            targets: self.lora_targets.clone(),
            seed: self.seed,
        }
    }

    fn validate_optimization(&self) -> Result<(), String> {
        if self.out.is_empty() {
            return Err("out (run directory) must not be empty".into());
        }
        let pos = [
            ("batch_size", self.batch_size as u64),
            ("grad_accum", self.grad_accum as u64),
            ("steps", self.steps),
            ("eval_interval", self.eval_interval),
            ("eval_iters", self.eval_iters as u64),
            ("ckpt_interval", self.ckpt_interval),
            ("log_interval", self.log_interval),
        ];
        for (k, v) in pos {
            if v == 0 {
                return Err(format!("{k} must be at least 1"));
            }
        }
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(format!("lr {} must be a positive number", self.lr));
        }
        if !(self.min_lr.is_finite() && self.min_lr >= 0.0 && self.min_lr <= self.lr) {
            return Err(format!("min_lr {} must be in [0, lr]", self.min_lr));
        }
        if !(self.clip.is_finite() && self.clip >= 0.0) {
            return Err(format!("clip {} must be >= 0", self.clip));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(format!("weight_decay {} must be >= 0", self.weight_decay));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_parse() {
        let mut c = TrainConfig::default();
        for (k, d, _) in KEYS {
            c.set(k, d)
                .unwrap_or_else(|e| panic!("default of {k}: {e}"));
            assert_eq!(c.get(k), {
                let mut c2 = c.clone();
                c2.set(k, &c.get(k)).unwrap();
                c2.get(k)
            });
        }
        assert_eq!(c.n_layer, 4);
        assert_eq!(c.sample_prompt, "Once upon a time");
    }

    #[test]
    fn file_then_flags() {
        let mut c = TrainConfig::default();
        c.apply_file_text(
            "# comment\nn_layer = 6\nsample_prompt = \"a # b\"\nlr = 3e-4 # peak\nllama = true\n",
            "test.cfg",
        )
        .unwrap();
        assert_eq!((c.n_layer, c.lr, c.llama), (6, 3e-4, true));
        assert_eq!(c.sample_prompt, "a # b");
        let flags: Vec<String> = [
            "--n-layer",
            "8",
            "--no-bias",
            "--llama",
            "false",
            "--lr=1e-3",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        c.apply_flags(&flags).unwrap();
        assert_eq!(
            (c.n_layer, c.bias, c.llama, c.lr),
            (8, Some(false), false, 1e-3)
        );
        assert!(c.apply_flags(&["--nope".into(), "1".into()]).is_err());
        assert!(c.apply_file_text("n_layer 4\n", "x").is_err());
    }

    #[test]
    fn render_round_trips() {
        let mut c = TrainConfig::default();
        c.apply_flags(&["--llama".into(), "--lr".into(), "0.0003".into()])
            .unwrap();
        let mut d = TrainConfig::default();
        d.apply_file_text(&c.render_all(), "rendered").unwrap();
        assert_eq!(c, d);
    }

    #[test]
    fn quoted_values_keep_their_spaces_and_escapes() {
        let mut c = TrainConfig::default();
        c.apply_file_text(
            "sample_prompt = \"def \"  # trailing space kept\ndata = C:\\runs\\tiny\n",
            "q.cfg",
        )
        .unwrap();
        assert_eq!(c.sample_prompt, "def ");
        assert_eq!(c.data, "C:\\runs\\tiny"); // unquoted: backslashes literal
        c.apply_file_text(
            "sample_prompt = \"  say \\\"hi\\\"\\n\\tx \\\\ \\q\"\n",
            "q.cfg",
        )
        .unwrap();
        assert_eq!(c.sample_prompt, "  say \"hi\"\n\tx \\ \\q");
        // flags are verbatim too
        c.apply_flags(&["--sample-prompt".into(), " def f(): ".into()])
            .unwrap();
        assert_eq!(c.sample_prompt, " def f(): ");
        assert!(c.apply_file_text("sample_prompt = \"x\" y\n", "q").is_err());
        assert!(c.apply_file_text("sample_prompt = \"x\n", "q").is_err());
        // numbers are still trimmed
        c.set("n_layer", " 6 ").unwrap();
        assert_eq!(c.n_layer, 6);
    }

    #[test]
    fn run_txt_round_trips_awkward_values() {
        for prompt in [
            "def ",
            " leading",
            "",
            "a # b",
            "quote \" inside",
            "\"starts with a quote",
            "back\\slash \\n not a newline",
            "line one\nline two\r\n\tindented",
            "plain",
        ] {
            let c = TrainConfig {
                sample_prompt: prompt.to_string(),
                data: "C:\\data dir\\tiny".to_string(),
                ..TrainConfig::default()
            };
            let text = c.render_all();
            let mut d = TrainConfig::default();
            d.apply_file_text(&text, "run.txt")
                .unwrap_or_else(|e| panic!("{prompt:?}: {e}\n{text}"));
            assert_eq!(d.sample_prompt, prompt, "{text}");
            assert_eq!(c, d);
        }
    }

    #[test]
    fn finetune_keys_parse_and_validate() {
        let mut c = TrainConfig::default();
        assert_eq!(c.lora_rank, 8);
        assert_eq!(c.lora_targets, "q,v");
        assert!(c.validate_finetune().unwrap_err().contains("base"));
        c.apply_flags(&[
            "--base".into(),
            "b.safetensors".into(),
            "--sft-data".into(),
            "d.jsonl".into(),
            "--lora-rslora".into(),
            "--lora-targets".into(),
            "all".into(),
        ])
        .unwrap();
        assert!(c.lora_rslora);
        assert!(c.validate_finetune().is_ok());
        assert_eq!(c.lora_config().scaling(), 16.0 / 8f32.sqrt());
        c.lora_targets = "q,bogus".into();
        assert!(c.validate_finetune().unwrap_err().contains("bogus"));
        c.lora_targets = "q".into();
        c.lora_dropout = 1.0;
        assert!(c.validate_finetune().is_err());
    }

    #[test]
    fn device_key() {
        let mut c = TrainConfig::default();
        assert_eq!(c.device, Device::Cpu);
        for (text, want) in [
            ("cpu", Device::Cpu),
            ("cuda", Device::Cuda(0)),
            ("cuda:1", Device::Cuda(1)),
        ] {
            c.set("device", text).unwrap();
            assert_eq!(c.device, want);
            let mut d = TrainConfig::default();
            d.set("device", &c.get("device")).unwrap();
            assert_eq!(d.device, want, "{text} round-trips");
        }
        c.apply_flags(&["--device".into(), "cuda".into()]).unwrap();
        assert_eq!(c.device, Device::Cuda(0));
        assert!(c.set("device", "tpu").is_err());
        assert!(c.set("device", "cuda:x").is_err());
        // the device is not part of a run's identity: a checkpoint resumes on either
        assert!(!TRAJECTORY_KEYS.contains(&"device"));
        assert!(!MODEL_KEYS.contains(&"device"));
    }

    #[test]
    fn devices_key() {
        let mut c = TrainConfig::default();
        assert!(c.devices.is_empty());
        assert_eq!(c.train_devices().unwrap(), vec![Device::Cpu]);
        c.device = Device::Cuda(1);
        assert_eq!(c.train_devices().unwrap(), vec![Device::Cuda(1)]);
        c.apply_flags(&["--devices".into(), "cuda:0, cuda:1".into()])
            .unwrap();
        assert_eq!(c.devices, vec![Device::Cuda(0), Device::Cuda(1)]);
        assert_eq!(c.get("devices"), "cuda:0,cuda:1");
        let mut d = TrainConfig::default();
        d.set("devices", &c.get("devices")).unwrap();
        assert_eq!(d.devices, c.devices, "round-trips");
        // grad_accum must split evenly
        c.grad_accum = 3;
        let e = c.train_devices().unwrap_err();
        assert!(e.contains("multiple of 2"), "{e}");
        c.grad_accum = 4;
        assert_eq!(c.train_devices().unwrap(), c.devices);
        // one listed device is that device
        c.set("devices", "cuda:1").unwrap();
        assert_eq!(c.train_devices().unwrap(), vec![Device::Cuda(1)]);
        // one replica per GPU, GPUs only
        c.set("devices", "cuda:0,cuda:0").unwrap();
        assert!(c.train_devices().unwrap_err().contains("listed twice"));
        c.set("devices", "cpu,cuda:0").unwrap();
        assert!(c.train_devices().unwrap_err().contains("all on GPUs"));
        // CPU replicas (for tests) may repeat
        c.set("devices", "cpu,cpu").unwrap();
        assert_eq!(c.train_devices().unwrap(), vec![Device::Cpu, Device::Cpu]);
        assert!(
            c.set("devices", "cuda:0,tpu")
                .unwrap_err()
                .contains("devices")
        );
        c.set("devices", "").unwrap();
        assert!(c.devices.is_empty());
        // finetune stays on one device
        c.set("devices", "cuda:0,cuda:1").unwrap();
        c.base = "b".into();
        c.sft_data = "s".into();
        c.ctx_len = 8;
        assert!(c.validate_finetune().unwrap_err().contains("one device"));
        // like device, not part of a run's identity: checkpoints resume on any device count
        assert!(!TRAJECTORY_KEYS.contains(&"devices"));
        assert!(!MODEL_KEYS.contains(&"devices"));
        assert!(c.render_all().contains("devices = cuda:0,cuda:1\n"));
    }

    #[test]
    fn precision_keys() {
        let mut c = TrainConfig::default();
        assert_eq!(c.precision, MatmulPrecision::F32);
        assert_eq!((c.loss_scale_init, c.loss_scale_growth), (65536.0, 2000));
        let fp32_trajectory = c.trajectory();
        assert_eq!(
            fp32_trajectory,
            c.render(TRAJECTORY_KEYS),
            "fp32 renders as before M8"
        );
        assert!(!fp32_trajectory.contains("precision"));
        c.apply_flags(&["--precision".into(), "fp16".into()])
            .unwrap();
        assert_eq!(c.precision, MatmulPrecision::F16);
        assert_eq!(c.get("precision"), "fp16");
        let t = c.trajectory();
        assert!(t.contains("precision=fp16\n"), "{t}");
        assert!(t.contains("loss_scale_init=65536.0\n"), "{t}");
        c.set("precision", "f32").unwrap();
        assert_eq!(c.precision, MatmulPrecision::F32);
        assert!(
            c.set("precision", "bf16")
                .unwrap_err()
                .contains("fp32 or fp16")
        );
        // an invalid scale is refused when the run would use it
        c.data = "d".into();
        c.precision = MatmulPrecision::F16;
        c.loss_scale_init = 3.0;
        assert!(c.validate_training().unwrap_err().contains("power of two"));
        c.loss_scale_init = 1024.0;
        c.loss_scale_growth = 0;
        assert!(c.validate_training().unwrap_err().contains("at least 1"));
        c.loss_scale_growth = 10;
        assert!(c.validate_training().is_ok());
        assert_eq!(c.loss_scaler().unwrap().scale(), 1024.0);
        // fp32 ignores the scaler keys
        c.precision = MatmulPrecision::F32;
        c.loss_scale_init = 3.0;
        assert!(c.validate_training().is_ok());
        // finetune refuses fp16
        c.base = "b".into();
        c.sft_data = "s".into();
        c.precision = MatmulPrecision::F16;
        assert!(c.validate_finetune().unwrap_err().contains("fp32 only"));
        // not trajectory or model keys by themselves (see `trajectory`)
        for k in ["precision", "loss_scale_init", "loss_scale_growth"] {
            assert!(!TRAJECTORY_KEYS.contains(&k) && !MODEL_KEYS.contains(&k));
        }
    }

    #[test]
    fn bad_model_is_an_error_not_a_panic() {
        let mut c = TrainConfig {
            n_embd: 130,
            ..TrainConfig::default()
        };
        assert!(
            c.model_config(100)
                .unwrap_err()
                .contains("multiple of n_head")
        );
        c.n_embd = 128;
        c.n_kv_head = 3;
        assert!(c.model_config(100).unwrap_err().contains("n_kv_head"));
        c.n_kv_head = 0;
        assert!(c.model_config(100).is_ok());
    }
}
