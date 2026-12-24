//! Train a small character-level GPT on any text file, on the CPU. Resumable.
//!
//!   cargo run -p ferrite-nn --release --example train_char -- <text-file> [options]
//!
//!   --steps N        total optimisation steps            (default 3000)
//!   --out DIR        run directory                        (default runs/char)
//!   --eval-every N   validation + log line every N steps  (default 100)
//!   --ckpt-every N   checkpoint + sample every N steps    (default 250)
//!   --seed N         weight-initialisation seed           (default 1337; the data order never changes)
//!   --max-skips N    abort after N consecutive steps with non-finite gradients (default 10;
//!                    0 = never abort). A step whose gradient norm is NaN/Inf is skipped: the
//!                    weights, AdamW moments and Adam step counter are not touched, the batch is
//!                    consumed, the skip is printed to stderr, and the skipped step numbers are
//!                    kept in the checkpoint (`skipped_steps`) and printed at the end.
//!   --debug-nan-at 3,7  testing aid: poison one gradient value with NaN at these steps
//!
//! The text must be at least ~1.3k characters: the 10 % validation split has to hold one
//! 129-character window. Shorter files are rejected with an error.
//!
//! Model size: --embd N (128), --heads N (4), --layers N (4). Architecture (default: GPT-2):
//!   --norm layer|rms      LayerNorm or RMSNorm
//!   --pos learned|rope    learned position table or rotary embeddings
//!   --mlp gelu|swiglu     GELU MLP or SwiGLU
//!   --kv-heads N          grouped-query attention with N key/value heads
//!   --no-bias             no biases in the Linear layers
//!   --llama               shorthand for --norm rms --pos rope --mlp swiglu --no-bias
//!   --mlp-hidden N        MLP hidden width (default 4C, SwiGLU 8*round(C/3))
//!   --match-params        pick the MLP hidden width (a multiple of 8) whose total parameter count
//!                         is closest to the GPT-2 model of the same size, for fair comparisons
//!   --dry-run             print the configuration and parameter count, then exit
//!
//! The run directory holds:
//!   ckpt.safetensors   latest checkpoint (weights + AdamW moments + step + sampler state)
//!   best.safetensors   weights with the lowest validation loss so far
//!   log.csv            step,train_loss,val_loss,lr,grad_norm,tok_per_s,elapsed_s
//!   samples.txt        a generated sample at every checkpoint, to watch the model learn
//!   run.txt            the configuration, parameter count and command line of the run
//!
//! Re-running the same command after a crash or Ctrl-C continues from the last checkpoint, and
//! the continued run is bit-identical to one that never stopped (tests/checkpoint.rs checks it).
//! Character-level keeps this demo free of tokenizer dependencies; Ember uses BPE.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use ferrite_core::no_grad;
use ferrite_nn::{AdamW, Arch, Config, Gpt, Mlp, Norm, Pos, checkpoint, clip_grad_norm, cosine_lr};

const DEFAULT_SEED: u64 = 1337;
const SAMPLER_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const VAL_SEED: u64 = 0xD1B5_4A32_D192_ED03;
const VAL_BATCHES: usize = 8;
const B: usize = 16;
const T: usize = 128;

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// `B` random windows of `T + 1` characters. Needs `src.len() > T + 1` (checked in `main`).
///
/// The modulo `src.len() - T - 1` never picks the very last start position (`src.len() - T - 1`
/// itself). That is a harmless one-window bias, and it is kept on purpose: changing it would change
/// the data order, so the recorded runs (docs/experiments) would no longer be reproducible and
/// their checkpoints would resume on a different stream.
fn batch(src: &[usize], rng: &mut u64) -> (Vec<usize>, Vec<usize>) {
    debug_assert!(src.len() > T + 1);
    let (mut x, mut y) = (Vec::with_capacity(B * T), Vec::with_capacity(B * T));
    for _ in 0..B {
        let s = (xorshift(rng) % (src.len() - T - 1) as u64) as usize;
        x.extend_from_slice(&src[s..s + T]);
        y.extend_from_slice(&src[s + 1..s + T + 1]);
    }
    (x, y)
}

/// FNV-1a: identifies the training text, so a checkpoint is never resumed on different data.
fn fingerprint(text: &str) -> String {
    let h = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    });
    format!("{h:016x}")
}

fn flag(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or(default.into())
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .expect("usage: train_char <text-file> [--steps N] [--out DIR]");
    let num = |name, d: &str| flag(&args, name, d).parse::<u64>().expect("numeric flag");
    let (steps, eval_every, ckpt_every) = (
        num("--steps", "3000"),
        num("--eval-every", "100"),
        num("--ckpt-every", "250"),
    );
    let out = flag(&args, "--out", "runs/char");
    fs::create_dir_all(&out)?;
    let file = |n: &str| Path::new(&out).join(n).to_string_lossy().into_owned();

    let text = fs::read_to_string(path)?;
    let chars: Vec<char> = text.chars().collect::<BTreeSet<_>>().into_iter().collect();
    let stoi = |c: char| chars.binary_search(&c).unwrap();
    let data: Vec<usize> = text.chars().map(stoi).collect();
    let split = data.len() * 9 / 10;
    let (train, val) = (&data[..split], &data[split..]);
    // every batch window is T + 1 characters and needs at least one start position, in both the
    // 90 % train and the 10 % validation split
    if train.len() <= T + 1 || val.len() <= T + 1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{path} is too short: {} characters gives a {}-character validation split, but a \
                 training window is {} characters (context {T} + 1). Use a text of at least \
                 {} characters.",
                data.len(),
                val.len(),
                T + 1,
                min_chars()
            ),
        ));
    }

    let cfg = model_config(&args, chars.len());
    let seed = num("--seed", &DEFAULT_SEED.to_string());
    println!("model: {} ({} params)", cfg.describe(), cfg.num_params());
    if args.iter().any(|a| a == "--dry-run") {
        return Ok(());
    }
    let model = Gpt::new(cfg, seed);
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let mut opt = AdamW::new(&params, 0.1);

    let data_fp = fingerprint(&text);
    let vocab: String = chars.iter().collect();
    // for the plain GPT-2 architecture this is the same string earlier versions stored, so their
    // checkpoints still resume
    let cfg_s = cfg.describe();
    let (steps_s, seed_s) = (steps.to_string(), seed.to_string());
    let extra = [
        ("data", data_fp.as_str()),
        ("vocab", vocab.as_str()),
        ("config", cfg_s.as_str()),
        ("total_steps", steps_s.as_str()),
        ("init_seed", seed_s.as_str()),
    ];

    // ---- resume if a checkpoint exists ----
    let (mut start, mut rng) = (0u64, SAMPLER_SEED);
    let mut best_val = f32::INFINITY;
    let max_skips = num("--max-skips", "10");
    let nan_steps: Vec<u64> = flag(&args, "--debug-nan-at", "")
        .split(',')
        .filter_map(|s| s.parse().ok())
        .collect();
    // steps (1-based, as logged) whose optimizer update was skipped for non-finite gradients
    let mut skipped: Vec<u64> = Vec::new();
    if Path::new(&file("ckpt.safetensors")).exists() {
        let r = checkpoint::load(&file("ckpt.safetensors"), &model, &mut opt)?;
        let get = |k: &str| {
            r.metadata
                .iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.as_str())
                .unwrap_or("")
        };
        assert_eq!(
            get("data"),
            data_fp,
            "checkpoint was trained on a different text file"
        );
        assert_eq!(
            get("config"),
            cfg_s,
            "checkpoint has a different model config"
        );
        assert_eq!(
            get("total_steps"),
            steps_s,
            "checkpoint used a different --steps (LR schedule would change)"
        );
        let saved_seed = get("init_seed");
        assert!(
            saved_seed.is_empty() || saved_seed == seed_s,
            "checkpoint used --seed {saved_seed}, this run --seed {seed_s}"
        );
        best_val = get("best_val").parse().unwrap_or(f32::INFINITY);
        skipped = get("skipped_steps")
            .split(',')
            .filter_map(|s| s.parse().ok())
            .collect();
        (start, rng) = (r.step, r.rng);
        println!("resumed from {} at step {start}", file("ckpt.safetensors"));
    }
    if start >= steps {
        println!("already finished {steps} steps; delete {out} to train again");
        return Ok(());
    }

    // fixed validation batches: the same characters are scored at every eval, so the curve is comparable
    let mut vr = VAL_SEED;
    let val_set: Vec<_> = (0..VAL_BATCHES).map(|_| batch(val, &mut vr)).collect();
    let eval = || {
        no_grad(|| {
            val_set
                .iter()
                .map(|(x, y)| model.loss(x, y, B, T).item())
                .sum::<f32>()
                / VAL_BATCHES as f32
        })
    };

    if start == 0 {
        // fresh run: start new files (an append-only handle cannot truncate on Windows)
        fs::write(
            file("log.csv"),
            "step,train_loss,val_loss,lr,grad_norm,tok_per_s,elapsed_s\n",
        )?;
        fs::write(file("samples.txt"), "")?;
        let cmd: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
        fs::write(
            file("run.txt"),
            format!(
                "config: {cfg_s}\nparams: {}\nmlp_hidden: {}\ninit_seed: {seed}\nsteps: {steps}\nbatch: {B}x{T}\ncommand: train_char {}\n",
                model.num_params(),
                cfg.mlp_hidden(),
                cmd.join(" ")
            ),
        )?;
    } else {
        // drop rows written after the checkpoint we resumed from (they will be recomputed)
        let kept: String = fs::read_to_string(file("log.csv"))?
            .lines()
            .enumerate()
            .filter(|(i, l)| {
                *i == 0
                    || l.split(',')
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .is_some_and(|s| s <= start)
            })
            .map(|(_, l)| format!("{l}\n"))
            .collect();
        fs::write(file("log.csv"), kept)?;
        let samples = fs::read_to_string(file("samples.txt")).unwrap_or_default();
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
        fs::write(file("samples.txt"), &samples[..cut])?;
    }
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(file("log.csv"))?;
    println!(
        "{} chars ({} train / {} val), vocab {}, model {:.2}M params, batch {B}x{T}, {} threads",
        data.len(),
        train.len(),
        val.len(),
        chars.len(),
        model.num_params() as f64 / 1e6,
        rayon_threads()
    );

    let t0 = Instant::now();
    let mut window = (0.0f32, 0u32); // mean train loss since the last log line (less noisy than one batch)
    let mut gnorm = f32::NAN;
    let mut consecutive_skips = 0u64;
    for step in start..steps {
        let (x, y) = batch(train, &mut rng);
        let loss = model.loss(&x, &y, B, T);
        loss.backward();
        if nan_steps.contains(&(step + 1)) {
            // --debug-nan-at: exercise the skip path end to end
            if let Some(mut g) = params[0].grad() {
                g[0] = f32::NAN;
                params[0].set_grad(g);
            }
        }
        let lr = cosine_lr(step, 100, steps, 1e-3, 1e-4);
        match clip_grad_norm(&params, 1.0) {
            Ok(norm) => {
                gnorm = norm;
                opt.step(&params, lr);
                consecutive_skips = 0;
                window = (window.0 + loss.item(), window.1 + 1);
            }
            Err(e) => {
                // weights, AdamW moments and the Adam step counter are left untouched; the batch
                // is consumed (the data stream stays the same as in a run without the skip)
                skipped.push(step + 1);
                consecutive_skips += 1;
                eprintln!(
                    "step {}: skipped, {e} (loss {}); {} skipped so far",
                    step + 1,
                    loss.item(),
                    skipped.len()
                );
                if max_skips > 0 && consecutive_skips >= max_skips {
                    return Err(std::io::Error::other(format!(
                        "aborting: {consecutive_skips} consecutive steps had non-finite gradients \
                         (--max-skips {max_skips}); skipped steps: {skipped:?}. The last \
                         checkpoint is still the last good state."
                    )));
                }
            }
        }
        params.iter().for_each(|p| p.zero_grad());

        let done = step + 1;
        if done % eval_every == 0 || done == steps || step == 0 {
            let val_loss = eval();
            let secs = t0.elapsed().as_secs_f64();
            let tok_s = ((done - start) as usize * B * T) as f64 / secs;
            // NaN if every step since the last log line was skipped
            let train_loss = window.0 / window.1 as f32;
            window = (0.0, 0);
            println!(
                "step {done:>5}/{steps}  train {train_loss:.4}  val {val_loss:.4}  lr {lr:.2e}  |g| {gnorm:.2}  {tok_s:.0} tok/s"
            );
            writeln!(
                log,
                "{done},{train_loss:.5},{val_loss:.5},{lr:.3e},{gnorm:.4},{tok_s:.0},{secs:.1}"
            )?;
            log.flush()?;
            if val_loss < best_val {
                best_val = val_loss;
                model.save(
                    &file("best.safetensors"),
                    &[
                        ("vocab", &vocab),
                        ("step", &done.to_string()),
                        ("val_loss", &val_loss.to_string()),
                    ],
                )?;
            }
        }
        if done % ckpt_every == 0 || done == steps {
            let best_s = best_val.to_string();
            let skipped_s = join_steps(&skipped);
            let mut ex = extra.to_vec();
            ex.push(("best_val", &best_s));
            ex.push(("skipped_steps", &skipped_s));
            checkpoint::save(&file("ckpt.safetensors"), &model, &opt, done, rng, &ex)?;
            let sample = sample(&model, &chars, &text, 300);
            let mut f = OpenOptions::new().append(true).open(file("samples.txt"))?;
            writeln!(
                f,
                "===== step {done} (val {best_val:.3} best) =====\n{sample}\n"
            )?;
        }
    }
    println!(
        "\n--- final sample ---\n{}",
        sample(&model, &chars, &text, 500)
    );
    println!("\nbest val loss {best_val:.4}; run files in {out}");
    if skipped.is_empty() {
        println!("no steps skipped (all gradients finite)");
    } else {
        println!(
            "{} step(s) skipped for non-finite gradients: {}",
            skipped.len(),
            join_steps(&skipped)
        );
    }
    Ok(())
}

/// Step numbers as "3,17,250" (the `skipped_steps` checkpoint metadata).
fn join_steps(steps: &[u64]) -> String {
    steps
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// The model configuration from the command line (see the flags at the top of this file).
fn model_config(args: &[String], vocab_size: usize) -> Config {
    let has = |n: &str| args.iter().any(|a| a == n);
    let size = |n: &str, d: usize| flag(args, n, &d.to_string()).parse::<usize>().expect(n);
    let llama = has("--llama");
    let mut arch = if llama { Arch::LLAMA } else { Arch::GPT2 };
    match flag(args, "--norm", "").as_str() {
        "" => {}
        "layer" => arch.norm = Norm::LayerNorm,
        "rms" => arch.norm = Norm::RmsNorm,
        o => panic!("--norm {o}: expected layer or rms"),
    }
    match flag(args, "--pos", "").as_str() {
        "" => {}
        "learned" => arch.pos = Pos::Learned,
        "rope" => arch.pos = Pos::Rope,
        o => panic!("--pos {o}: expected learned or rope"),
    }
    match flag(args, "--mlp", "").as_str() {
        "" => {}
        "gelu" => arch.mlp = Mlp::Gelu,
        "swiglu" => arch.mlp = Mlp::SwiGlu,
        o => panic!("--mlp {o}: expected gelu or swiglu"),
    }
    if has("--no-bias") {
        arch.bias = false;
    }
    let n_head = size("--heads", 4);
    let kv = size("--kv-heads", n_head);
    arch.n_kv_head = (kv != n_head).then_some(kv);
    if has("--mlp-hidden") {
        arch.mlp_hidden = Some(size("--mlp-hidden", 0));
    }
    let mut cfg = Config {
        vocab_size,
        ctx_len: T,
        n_embd: size("--embd", 128),
        n_head,
        n_layer: size("--layers", 4),
        arch,
    };
    if has("--match-params") {
        let target = Config {
            arch: Arch::GPT2,
            ..cfg
        }
        .num_params();
        let with_hidden = |h: usize| Config {
            arch: Arch {
                mlp_hidden: Some(h),
                ..cfg.arch
            },
            ..cfg
        };
        let best = (1..=cfg.n_embd * 2)
            .map(|k| 8 * k)
            .min_by_key(|&h| with_hidden(h).num_params().abs_diff(target))
            .unwrap();
        // keep the default width (and so the default config string) when it is already the best
        if best != cfg.mlp_hidden() {
            cfg.arch.mlp_hidden = Some(best);
        }
        println!(
            "--match-params: MLP hidden {} -> {} params (GPT-2 baseline {target}, {:+.2}%)",
            cfg.mlp_hidden(),
            cfg.num_params(),
            (cfg.num_params() as f64 / target as f64 - 1.0) * 100.0
        );
    }
    cfg.validate();
    cfg
}

fn sample(model: &Gpt, chars: &[char], text: &str, n: usize) -> String {
    // prompt with the start of a real paragraph so the sample has some context
    let prompt: Vec<usize> = text
        .chars()
        .take(16)
        .map(|c| chars.binary_search(&c).unwrap())
        .collect();
    model
        .generate(&prompt, n, 0.8, 20, 7)
        .iter()
        .map(|&i| chars[i])
        .collect()
}

/// The shortest text (in characters) whose train and validation splits both fit a window.
fn min_chars() -> usize {
    (T + 2..)
        .find(|&n| {
            let split = n * 9 / 10;
            split > T + 1 && n - split > T + 1
        })
        .expect("a large enough length exists")
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}
