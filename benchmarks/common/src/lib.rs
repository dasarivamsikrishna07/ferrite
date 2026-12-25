//! Shared pieces of the M6 framework benchmarks: command-line parsing, the benchmark model
//! configuration, the token batch file, the timing loop and the JSON report.
//!
//! Every benchmark binary (Ferrite, Candle, Burn) and `pytorch_bench.py` take the same flags and
//! write the same report shape, so `run_all.py` can treat them identically. Statistics (median,
//! p10, p90) are computed once, in the driver, from the raw per-repetition times written here.
//!
//! Flags (all `--key value`):
//!
//! | flag | meaning |
//! |---|---|
//! | `--bench` | `sgemm`, `forward` or `train` |
//! | `--n` | SGEMM size (n×n by n×n) |
//! | `--weights` | safetensors file with the shared model weights (Ferrite names, `[in, out]` Linear weights) |
//! | `--batch` | token batch file: `batch · (seq + 1)` little-endian u32 |
//! | `--warmup`, `--reps` | untimed and timed repetitions |
//! | `--out` | report path (JSON) |
//! | `--vocab --ctx --n-embd --n-head --n-layer --batch-size --seq` | model and batch shape |
//! | `--lr --beta1 --beta2 --eps --weight-decay` | AdamW settings |

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value, json};

/// Parsed `--key value` arguments.
#[derive(Debug, Clone, Default)]
pub struct Args {
    map: HashMap<String, String>,
}

impl Args {
    /// Parse the process arguments.
    pub fn from_env() -> Result<Args> {
        Args::parse(std::env::args().skip(1))
    }

    /// Parse `--key value` pairs; every flag needs a value.
    pub fn parse(it: impl IntoIterator<Item = String>) -> Result<Args> {
        let mut map = HashMap::new();
        let mut it = it.into_iter();
        while let Some(k) = it.next() {
            let key = k
                .strip_prefix("--")
                .ok_or_else(|| anyhow!("expected a --flag, got {k:?}"))?
                .to_string();
            let v = it.next().ok_or_else(|| anyhow!("--{key} needs a value"))?;
            map.insert(key, v);
        }
        Ok(Args { map })
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(String::as_str)
    }

    pub fn str_or<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.get(key).unwrap_or(default)
    }

    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v.parse().with_context(|| format!("--{key} {v:?} is not an integer")),
        }
    }

    pub fn f64_or(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v.parse().with_context(|| format!("--{key} {v:?} is not a number")),
        }
    }

    pub fn path(&self, key: &str) -> Result<PathBuf> {
        self.get(key)
            .map(PathBuf::from)
            .ok_or_else(|| anyhow!("--{key} is required"))
    }
}

/// The benchmark model (GPT-2 style: pre-LayerNorm, GELU-tanh MLP with hidden 4C, learned
/// positions, biases everywhere, output head tied to the token embedding) and batch shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelCfg {
    pub vocab: usize,
    pub ctx: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub batch: usize,
    pub seq: usize,
}

impl ModelCfg {
    /// The M5 configuration: 6 layers, width 256, 8 heads, context 256, vocab 4096, batch 8.
    pub const M5: ModelCfg = ModelCfg {
        vocab: 4096,
        ctx: 256,
        n_embd: 256,
        n_head: 8,
        n_layer: 6,
        batch: 8,
        seq: 256,
    };

    pub fn from_args(a: &Args) -> Result<ModelCfg> {
        let d = ModelCfg::M5;
        let c = ModelCfg {
            vocab: a.usize_or("vocab", d.vocab)?,
            ctx: a.usize_or("ctx", d.ctx)?,
            n_embd: a.usize_or("n-embd", d.n_embd)?,
            n_head: a.usize_or("n-head", d.n_head)?,
            n_layer: a.usize_or("n-layer", d.n_layer)?,
            batch: a.usize_or("batch-size", d.batch)?,
            seq: a.usize_or("seq", d.seq)?,
        };
        if c.n_head == 0 || c.n_embd % c.n_head != 0 {
            bail!("n_embd {} must divide by n_head {}", c.n_embd, c.n_head);
        }
        if c.seq == 0 || c.seq > c.ctx {
            bail!("seq {} must be in 1..={}", c.seq, c.ctx);
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Parameter count (tied head: the head adds no parameters).
    pub fn num_params(&self) -> usize {
        let (v, t, c, l) = (self.vocab, self.ctx, self.n_embd, self.n_layer);
        let per_block = 2 * c + (c * 3 * c + 3 * c) + (c * c + c) + 2 * c + (c * 4 * c + 4 * c) + (4 * c * c + c);
        v * c + t * c + l * per_block + 2 * c
    }

    pub fn to_json(&self) -> Value {
        json!({
            "arch": "gpt2: pre-LayerNorm (eps 1e-5), GELU-tanh MLP 4C, learned positions, biases, tied head",
            "vocab_size": self.vocab, "ctx_len": self.ctx, "n_embd": self.n_embd,
            "n_head": self.n_head, "n_layer": self.n_layer, "batch": self.batch, "seq_len": self.seq,
            "num_params": self.num_params(),
        })
    }
}

/// AdamW settings shared by every framework. Weight decay applies to matrices (ndim >= 2) only,
/// as in Ferrite and nanoGPT, unless a framework cannot express that (recorded in its notes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimCfg {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl OptimCfg {
    pub fn from_args(a: &Args) -> Result<OptimCfg> {
        Ok(OptimCfg {
            lr: a.f64_or("lr", 3e-4)?,
            beta1: a.f64_or("beta1", 0.9)?,
            beta2: a.f64_or("beta2", 0.95)?,
            eps: a.f64_or("eps", 1e-8)?,
            weight_decay: a.f64_or("weight-decay", 0.1)?,
        })
    }

    pub fn to_json(&self) -> Value {
        json!({"lr": self.lr, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps,
               "weight_decay": self.weight_decay, "lr_schedule": "constant", "grad_clip": null})
    }
}

/// Inputs and next-token targets, each `batch · seq` ids in row-major `[batch, seq]` order.
pub struct Batch {
    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
}

/// Read a batch file of `batch` rows of `seq + 1` little-endian u32 tokens. Row r gives inputs
/// `row[0..seq]` and targets `row[1..seq + 1]`.
pub fn read_batch(path: &Path, cfg: &ModelCfg) -> Result<Batch> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let row = cfg.seq + 1;
    let want = cfg.batch * row * 4;
    if bytes.len() != want {
        bail!(
            "{} has {} bytes, expected {want} ({} rows of {row} u32)",
            path.display(),
            bytes.len(),
            cfg.batch
        );
    }
    let toks: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if let Some(bad) = toks.iter().find(|&&t| t as usize >= cfg.vocab) {
        bail!("token {bad} is outside the vocabulary of {}", cfg.vocab);
    }
    let mut inputs = Vec::with_capacity(cfg.batch * cfg.seq);
    let mut targets = Vec::with_capacity(cfg.batch * cfg.seq);
    for r in toks.chunks_exact(row) {
        inputs.extend_from_slice(&r[..cfg.seq]);
        targets.extend_from_slice(&r[1..]);
    }
    Ok(Batch { inputs, targets })
}

/// Run `f` `warmup` times untimed, then `reps` times timed; returns seconds per timed rep.
pub fn time_reps(warmup: usize, reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<Vec<f64>> {
    for _ in 0..warmup {
        f()?;
    }
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        f()?;
        times.push(t0.elapsed().as_secs_f64());
    }
    Ok(times)
}

/// Peak resident set size of this process in KiB (`VmHWM`), Linux only; `None` elsewhere.
pub fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Deterministic N(0, std) values (xorshift64* + Box-Muller), for SGEMM inputs.
pub fn randn(n: usize, std: f32, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next().max(1e-300);
        let u2 = next();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos()) as f32 * std);
        if out.len() < n {
            out.push((r * th.sin()) as f32 * std);
        }
    }
    out
}

/// A benchmark report under construction. `run_all.py` adds machine and run metadata and the
/// statistics; binaries record only what they measured or know.
pub struct Report {
    fields: Map<String, Value>,
    notes: Vec<String>,
}

impl Report {
    /// Start a report for `framework` / `backend` and the benchmark named by `--bench`.
    pub fn new(framework: &str, backend: &str, args: &Args) -> Report {
        let mut fields = Map::new();
        fields.insert("framework".into(), json!(framework));
        fields.insert("backend".into(), json!(backend));
        fields.insert("benchmark".into(), json!(args.str_or("bench", "")));
        Report {
            fields,
            notes: Vec::new(),
        }
    }

    pub fn set(&mut self, key: &str, v: Value) {
        self.fields.insert(key.into(), v);
    }

    pub fn note(&mut self, s: impl Into<String>) {
        self.notes.push(s.into());
    }

    /// Record the timing settings and per-rep times, the peak RSS, then write `path`.
    pub fn finish(mut self, path: &Path, warmup: usize, times: &[f64]) -> Result<()> {
        self.fields.insert("warmup".into(), json!(warmup));
        self.fields.insert("reps".into(), json!(times.len()));
        self.fields.insert("rep_times_s".into(), json!(times));
        self.fields
            .insert("peak_rss_kb".into(), json!(peak_rss_kb()));
        self.fields.insert("notes".into(), json!(self.notes));
        let text = serde_json::to_string_pretty(&Value::Object(self.fields))?;
        std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }
}

/// Read `RAYON_NUM_THREADS` (the driver sets it for every framework); `None` if unset.
pub fn env_threads() -> Option<usize> {
    std::env::var("RAYON_NUM_THREADS").ok()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m5_param_count() {
        // V·C + T·C + L·(12C² + 13C) + 2C
        let c = 256;
        let want = 4096 * c + 256 * c + 6 * (12 * c * c + 13 * c) + 2 * c;
        assert_eq!(ModelCfg::M5.num_params(), want);
    }

    #[test]
    fn args_parse() {
        let a = Args::parse(["--bench", "sgemm", "--n", "64"].map(String::from)).unwrap();
        assert_eq!(a.get("bench"), Some("sgemm"));
        assert_eq!(a.usize_or("n", 1).unwrap(), 64);
        assert!(Args::parse(["--n".to_string()]).is_err());
    }
}
