//! Generation speed with and without the KV cache, on a randomly initialised model.
//!
//!   cargo run -p ferrite-nn --release --example bench_generate -- [options]
//!
//!   --layers N   (default 6)     --embd N   (default 384)   --heads N   (default 6)
//!   --ctx N      (default 512)   --vocab N  (default 512)
//!   --prompt N   prompt tokens   (default 16)
//!   --tokens N   new tokens      (default 256)
//!
//! Both runs decode greedily from the same prompt and must produce the same tokens. Random weights
//! cost exactly what trained ones do, so the timing is representative.

use std::time::Instant;

use ferrite_nn::{Arch, Config, Gpt};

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
    let (np, n) = (arg(&args, "--prompt", 16), arg(&args, "--tokens", 256));
    let model = Gpt::new(cfg, 1);
    let prompt: Vec<usize> = (0..np).map(|i| (i * 31 + 7) % cfg.vocab_size).collect();
    println!(
        "model: {} layers, n_embd {}, {} heads, ctx {}, vocab {} ({:.1}M params); \
         prompt {np} tokens, generating {n} (greedy), {} threads",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.ctx_len,
        cfg.vocab_size,
        cfg.num_params() as f64 / 1e6,
        rayon::current_num_threads()
    );

    model.generate(&prompt, 4, 0.0, 1, 0); // warm up the thread pool and caches

    let t0 = Instant::now();
    let slow = model.generate_uncached(&prompt, n, 0.0, 1, 0);
    let t_slow = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let fast = model.generate(&prompt, n, 0.0, 1, 0);
    let t_fast = t0.elapsed().as_secs_f64();

    assert_eq!(fast, slow, "cached and uncached generation disagree");
    println!(
        "without cache: {:8.1} tokens/s  ({t_slow:.2} s)",
        n as f64 / t_slow
    );
    println!(
        "with cache:    {:8.1} tokens/s  ({t_fast:.2} s)",
        n as f64 / t_fast
    );
    println!("speed-up {:.1}x, identical tokens: yes", t_slow / t_fast);
}
