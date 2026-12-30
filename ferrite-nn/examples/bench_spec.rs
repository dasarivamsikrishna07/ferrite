//! Speculative-decoding costs on randomly initialised models of a given shape: what one target
//! forward pass over `m` new rows costs next to a one-token decode step (the verification pass
//! of a round with `k = m - 1` proposals), what a draft decode step costs, and speculative vs
//! target-only decoding speed with a random draft.
//!
//! **Random weights: acceptance here is meaningless** (a random draft almost never proposes the
//! random target's arg-max, so the speculative run measures the overhead: about one target pass
//! of `k + 1` rows plus `k` draft steps per token). Speed does not depend on the weight values,
//! so the per-pass costs carry over to trained models of the same shape; acceptance does not.
//!
//! ```text
//! cargo run --release -p ferrite-nn --example bench_spec -- [--preset ember100m|ember30m]
//!     [--target-bits 32|8|4] [--draft-bits 32|8|4] [--prefix 64] [--max-rows 9] [--repeats 5]
//!     [--tokens 64] [--k 4]
//! ```
//!
//! The draft is 2 layers, 256 wide, 4 / 2 heads, Llama-style, the target's vocabulary and context
//! (the shape of the trained Ember draft). Quantized weights use group 32 and an INT8 head.
//! Prints `BENCH key=value ...` lines.

use std::time::Instant;

use ferrite_nn::quant::{Bits, QuantGpt, QuantSpec};
use ferrite_nn::{Arch, Config, Decoder, Gpt, KvCache, SamplingConfig, generation, speculative};

fn arg<T: std::str::FromStr>(args: &[String], k: &str, d: T) -> Result<T, String> {
    match args.iter().position(|a| a == k) {
        None => Ok(d),
        Some(i) => args
            .get(i + 1)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("{k} needs a value")),
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The model as f32 (`32`) or quantized to `bits`, with a description.
fn build(cfg: Config, seed: u64, bits: u32) -> Result<(Box<dyn Decoder>, String), String> {
    let m = Gpt::new(cfg, seed);
    match bits {
        32 => Ok((Box::new(m), "f32".into())),
        b => {
            let bits =
                Bits::from_bits(b).ok_or_else(|| format!("bits {b}: expected 32, 8 or 4"))?;
            let spec = QuantSpec::new(bits);
            let q = QuantGpt::quantize(&m, spec).map_err(|e| e.to_string())?;
            Ok((
                Box::new(q),
                format!(
                    "{} (kernel {})",
                    spec.describe(),
                    ferrite_core::kernels::qmatmul_path()
                ),
            ))
        }
    }
}

/// Median seconds of one cached forward over `m` new rows after a `prefix`-token prefix.
fn rows_cost(model: &dyn Decoder, prefix: &[usize], m: usize, repeats: usize) -> f64 {
    let mut cache = KvCache::new(model.config());
    model.next_logits(prefix, &mut cache);
    let rows: Vec<usize> = (0..m)
        .map(|i| (i * 131 + 7) % model.config().vocab_size)
        .collect();
    // warm-up
    model.forward_cached(&rows, &mut cache);
    cache.truncate(prefix.len());
    let mut secs = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t = Instant::now();
        model.forward_cached(&rows, &mut cache);
        secs.push(t.elapsed().as_secs_f64());
        cache.truncate(prefix.len());
    }
    median(&mut secs)
}

/// One warm-up call of `f`, then the median seconds of `repeats` calls and the last result.
fn timed(
    repeats: usize,
    f: &mut dyn FnMut() -> Result<Vec<usize>, String>,
) -> Result<(f64, Vec<usize>), String> {
    f()?;
    let mut secs = Vec::with_capacity(repeats);
    let mut out = Vec::new();
    for _ in 0..repeats {
        let t = Instant::now();
        out = f()?;
        secs.push(t.elapsed().as_secs_f64());
    }
    Ok((median(&mut secs), out))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let preset: String = arg(&args, "--preset", "ember100m".to_string())?;
    let tbits: u32 = arg(&args, "--target-bits", 32)?;
    let dbits: u32 = arg(&args, "--draft-bits", 32)?;
    let plen: usize = arg(&args, "--prefix", 64)?;
    let max_rows: usize = arg(&args, "--max-rows", 9)?;
    let repeats: usize = arg(&args, "--repeats", 5)?;
    let n: usize = arg(&args, "--tokens", 64)?;
    let k: usize = arg(&args, "--k", 4)?;
    let llama = |kv| Arch {
        n_kv_head: Some(kv),
        ..Arch::LLAMA
    };
    let cfg = match preset.as_str() {
        "ember100m" => Config {
            vocab_size: 16384,
            ctx_len: 512,
            n_embd: 768,
            n_head: 12,
            n_layer: 12,
            arch: llama(4),
        },
        "ember30m" => Config {
            vocab_size: 16384,
            ctx_len: 512,
            n_embd: 512,
            n_head: 8,
            n_layer: 8,
            arch: llama(4),
        },
        o => return Err(format!("unknown preset {o}")),
    };
    let dcfg = Config {
        n_embd: 256,
        n_head: 4,
        n_layer: 2,
        arch: llama(2),
        ..cfg
    };
    if repeats == 0 || max_rows == 0 || plen == 0 || k == 0 || plen + n + k + max_rows > cfg.ctx_len
    {
        return Err(
            "need repeats, max-rows, prefix, k >= 1 and prefix + tokens + k + max-rows <= ctx"
                .into(),
        );
    }
    let (target, tdesc) = build(cfg, 1, tbits)?;
    let (draft, ddesc) = build(dcfg, 2, dbits)?;
    let threads = rayon::current_num_threads();
    println!(
        "random-init target {preset} ({} params, {tdesc}), draft ({} params, {ddesc}), {threads} threads",
        cfg.num_params(),
        dcfg.num_params()
    );
    let prefix: Vec<usize> = (0..plen)
        .map(|i| (i * 7919 + 13) % cfg.vocab_size)
        .collect();

    // 1. cost of a pass over m rows vs one decode step
    let one = rows_cost(&*target, &prefix, 1, repeats);
    for m in 1..=max_rows {
        let s = if m == 1 {
            one
        } else {
            rows_cost(&*target, &prefix, m, repeats)
        };
        println!(
            "BENCH kind=rows model=target preset={preset} weights=\"{tdesc}\" prefix={plen} rows={m} \
             ms={:.3} vs_one_row={:.3} threads={threads}",
            s * 1e3,
            s / one
        );
    }
    let d1 = rows_cost(&*draft, &prefix, 1, repeats);
    println!(
        "BENCH kind=rows model=draft weights=\"{ddesc}\" prefix={plen} rows=1 ms={:.3} \
         vs_target_step={:.3} threads={threads}",
        d1 * 1e3,
        d1 / one
    );

    // 2. end to end: target-only greedy vs speculative with the random draft
    let sc = SamplingConfig::greedy(n);
    let (ts, plain) = timed(repeats, &mut || {
        generation::generate_with(&*target, &prefix, &sc)
            .map(|g| g.tokens)
            .map_err(|e| e.to_string())
    })?;
    let mut stats = None;
    let (ss, spec) = timed(repeats, &mut || {
        let (g, st) =
            speculative::generate(&*target, &*draft, &prefix, &sc, k).map_err(|e| e.to_string())?;
        stats = Some(st);
        Ok(g.tokens)
    })?;
    if spec != plain {
        return Err("speculative greedy output differs from target-only greedy".into());
    }
    let st = stats.unwrap_or_default();
    println!(
        "BENCH kind=e2e preset={preset} target=\"{tdesc}\" draft=\"{ddesc}\" prompt={plen} tokens={n} \
         k={k} target_only_tps={:.1} spec_tps={:.1} ratio={:.3} acceptance={:.3} \
         random_weights=true identical=true threads={threads}",
        n as f64 / ts,
        n as f64 / ss,
        ts / ss,
        st.acceptance_rate()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
