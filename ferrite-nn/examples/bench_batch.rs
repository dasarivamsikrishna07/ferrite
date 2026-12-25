//! Batched vs one-at-a-time generation on the KV cache, on a randomly initialised model.
//!
//!   cargo run -p ferrite-nn --release --example bench_batch -- [options]
//!
//!   --layers N   (default 6)     --embd N   (default 384)   --heads N   (default 6)
//!   --ctx N      (default 512)   --vocab N  (default 512)
//!   --batch N    sequences       (default 8)
//!   --prompt N   longest prompt  (default 16; row r has max(1, N − 2r) tokens, so rows differ)
//!   --tokens N   new tokens per sequence (default 128)
//!
//! Both runs decode greedily and must produce the same tokens for every row. Random weights cost
//! exactly what trained ones do, so the timing is representative.

use std::time::Instant;

use ferrite_nn::{Arch, Config, Gpt, SamplingConfig};

fn arg(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{name} needs a number"))
        })
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = Config {
        vocab_size: arg(&args, "--vocab", 512),
        ctx_len: arg(&args, "--ctx", 512),
        n_embd: arg(&args, "--embd", 384),
        n_head: arg(&args, "--heads", 6),
        n_layer: arg(&args, "--layers", 6),
        arch: Arch::GPT2,
    };
    let (b, np, n) = (
        arg(&args, "--batch", 8),
        arg(&args, "--prompt", 16),
        arg(&args, "--tokens", 128),
    );
    let model = Gpt::new(cfg, 1);
    let prompts: Vec<Vec<usize>> = (0..b)
        .map(|r| {
            let len = np.saturating_sub(2 * r).max(1);
            (0..len)
                .map(|i| (i * 31 + 7 + r * 13) % cfg.vocab_size)
                .collect()
        })
        .collect();
    println!(
        "model: {} layers, n_embd {}, {} heads, ctx {}, vocab {} ({:.1}M params); \
         {b} sequences, prompts {}..{} tokens, {n} new tokens each (greedy), {} threads",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.ctx_len,
        cfg.vocab_size,
        cfg.num_params() as f64 / 1e6,
        prompts.iter().map(Vec::len).min().unwrap_or(0),
        np.max(1),
        rayon::current_num_threads()
    );
    let sc = SamplingConfig::greedy(n);
    let _ = model.generate_with(&prompts[0], &SamplingConfig::greedy(4)); // warm up

    let t0 = Instant::now();
    let one: Vec<Vec<usize>> = prompts
        .iter()
        .map(|p| model.generate_with(p, &sc).expect("valid request").tokens)
        .collect();
    let t_one = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let batch = model.generate_batch(&prompts, &sc).expect("valid request");
    let t_batch = t0.elapsed().as_secs_f64();

    for (r, (a, g)) in one.iter().zip(&batch).enumerate() {
        assert_eq!(
            *a, g.tokens,
            "row {r}: batched and single-sequence generation disagree"
        );
    }
    let total = (b * n) as f64;
    println!(
        "one at a time: {:8.1} tokens/s  ({t_one:.2} s)",
        total / t_one
    );
    println!(
        "batched:       {:8.1} tokens/s  ({t_batch:.2} s)",
        total / t_batch
    );
    println!("speed-up {:.2}x, identical tokens: yes", t_one / t_batch);
}
