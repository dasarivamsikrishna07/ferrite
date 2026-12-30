//! Decode speed of f32 vs weight-only INT8 / INT4 on a randomly initialised model of a given
//! shape (speed does not depend on the weight values), plus the quantized file sizes.
//!
//! ```text
//! cargo run --release -p ferrite-nn --example bench_quant -- [--preset ember100m|ember30m|gpt2]
//!     [--batch 1] [--prompt 32] [--tokens 128] [--repeats 3]
//! ```
//!
//! | preset | layers | width | heads (q / kv) | ctx | vocab | arch |
//! |---|---|---|---|---|---|---|
//! | `ember100m` | 12 | 768 | 12 / 4 | 512 | 16,384 | Llama-style |
//! | `ember30m` | 8 | 512 | 8 / 4 | 512 | 16,384 | Llama-style |
//! | `gpt2` | 12 | 768 | 12 / 12 | 1024 | 50,257 | GPT-2 |
//!
//! For each of f32, INT8 (head INT8), INT4 (head INT8) and INT4 (head INT4), all group 32: one
//! warm-up generation, then `--repeats` timed ones of `--tokens` greedy tokens after a fixed
//! `--prompt`-token prompt per row; prints one `BENCH key=value ...` line with the median prefill
//! time and decode tokens/s (new tokens after the first, over all rows). Every repeat must produce
//! the same tokens. File sizes are measured by saving each model (the f32 one as a plain
//! `Gpt::save` weights file) to the temp directory.

use std::time::Instant;

use ferrite_nn::quant::{Bits, QuantGpt, QuantSpec};
use ferrite_nn::{Arch, Config, Decoder, Gpt, SamplingConfig, generation};

fn arg<T: std::str::FromStr>(args: &[String], k: &str, d: T) -> Result<T, String> {
    match args.iter().position(|a| a == k) {
        None => Ok(d),
        Some(i) => args
            .get(i + 1)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("{k} needs a value")),
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let preset: String = arg(&args, "--preset", "ember100m".to_string())?;
    let batch: usize = arg(&args, "--batch", 1)?;
    let plen: usize = arg(&args, "--prompt", 32)?;
    let n: usize = arg(&args, "--tokens", 128)?;
    let repeats: usize = arg(&args, "--repeats", 3)?;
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
        "gpt2" => Config {
            vocab_size: 50257,
            ctx_len: 1024,
            n_embd: 768,
            n_head: 12,
            n_layer: 12,
            arch: Arch::GPT2,
        },
        o => return Err(format!("unknown preset {o}")),
    };
    if batch == 0 || n < 2 || repeats == 0 || plen == 0 || plen + n > cfg.ctx_len {
        return Err("need batch, repeats, prompt >= 1, tokens >= 2, prompt + tokens <= ctx".into());
    }
    let t = Instant::now();
    let f32_model = Gpt::new(cfg, 1);
    eprintln!(
        "[bench_quant] {preset}: {} params, built in {:.1}s, qmatmul path {}, {} threads",
        f32_model.num_params(),
        t.elapsed().as_secs_f64(),
        ferrite_core::kernels::qmatmul_path(),
        rayon::current_num_threads()
    );
    let prompts: Vec<Vec<usize>> = (0..batch)
        .map(|r| {
            (0..plen)
                .map(|i| (i * 7919 + r * 104_729 + 13) % cfg.vocab_size)
                .collect()
        })
        .collect();
    let sc = SamplingConfig::greedy(n);
    let time = |m: &dyn Decoder| -> Result<(f64, f64), String> {
        let go = || -> Result<(f64, f64, Vec<Vec<usize>>), String> {
            let mut st = generation::stream_batch(m, &prompts, &sc).map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            st.step();
            let t1 = Instant::now();
            while !st.is_done() {
                st.step();
            }
            let t2 = Instant::now();
            let toks = (0..batch).map(|r| st.generated(r).to_vec()).collect();
            Ok(((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), toks))
        };
        let (_, _, first) = go()?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..repeats {
            let (a, b, toks) = go()?;
            if toks != first {
                return Err("tokens differ between repeats".into());
            }
            p.push(a);
            d.push(b);
        }
        p.sort_by(f64::total_cmp);
        d.sort_by(f64::total_cmp);
        Ok((p[p.len() / 2], d[d.len() / 2]))
    };
    let report = |name: &str, (p, d): (f64, f64), bytes: u64| {
        println!(
            "BENCH preset={preset} weights={name} batch={batch} prompt={plen} tokens={n} \
             prefill_ms={:.1} decode_ms_per_step={:.2} decode_tokens_per_s={:.1} file_bytes={bytes} \
             threads={} path={}",
            p * 1e3,
            d * 1e3 / (n - 1) as f64,
            (batch * (n - 1)) as f64 / d,
            rayon::current_num_threads(),
            ferrite_core::kernels::qmatmul_path()
        );
    };
    let size = |save: &dyn Fn(&str) -> std::io::Result<()>, name: &str| -> Result<u64, String> {
        let path = std::env::temp_dir().join(format!("bench_quant_{preset}_{name}.safetensors"));
        let path = path.to_string_lossy().into_owned();
        save(&path).map_err(|e| format!("{path}: {e}"))?;
        let bytes = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
        std::fs::remove_file(&path).ok();
        Ok(bytes)
    };
    let f32_bytes = size(&|p| f32_model.save(p, &[]), "f32")?;
    report("f32", time(&f32_model)?, f32_bytes);
    let head4 = QuantSpec {
        head: Some(Bits::Int4),
        ..QuantSpec::new(Bits::Int4)
    };
    for (name, spec) in [
        ("int8", QuantSpec::new(Bits::Int8)),
        ("int4", QuantSpec::new(Bits::Int4)),
        ("int4-head4", head4),
    ] {
        let q = QuantGpt::quantize(&f32_model, spec).map_err(|e| e.to_string())?;
        let bytes = size(&|p| q.save(p, &[]), name)?;
        report(name, time(&q)?, bytes);
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
