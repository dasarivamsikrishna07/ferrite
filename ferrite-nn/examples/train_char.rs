//! Train a small character-level GPT on any text file, on the CPU. Resumable.
//!
//!   cargo run -p ferrite-nn --release --example train_char -- <text-file> [options]
//!
//!   --steps N        total optimisation steps            (default 3000)
//!   --out DIR        run directory                        (default runs/char)
//!   --eval-every N   validation + log line every N steps  (default 100)
//!   --ckpt-every N   checkpoint + sample every N steps    (default 250)
//!
//! The run directory holds:
//!   ckpt.safetensors   latest checkpoint (weights + AdamW moments + step + sampler state)
//!   best.safetensors   weights with the lowest validation loss so far
//!   log.csv            step,train_loss,val_loss,lr,grad_norm,tok_per_s,elapsed_s
//!   samples.txt        a generated sample at every checkpoint, to watch the model learn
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
use ferrite_nn::{AdamW, Config, Gpt, checkpoint, clip_grad_norm, cosine_lr};

const SEED: u64 = 1337;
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

fn batch(src: &[usize], rng: &mut u64) -> (Vec<usize>, Vec<usize>) {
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

    let cfg = Config {
        vocab_size: chars.len(),
        ctx_len: T,
        n_embd: 128,
        n_head: 4,
        n_layer: 4,
    };
    let model = Gpt::new(cfg, SEED);
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let mut opt = AdamW::new(&params, 0.1);

    let data_fp = fingerprint(&text);
    let vocab: String = chars.iter().collect();
    let cfg_s = format!("{cfg:?}");
    let steps_s = steps.to_string();
    let extra = [
        ("data", data_fp.as_str()),
        ("vocab", vocab.as_str()),
        ("config", cfg_s.as_str()),
        ("total_steps", steps_s.as_str()),
    ];

    // ---- resume if a checkpoint exists ----
    let (mut start, mut rng) = (0u64, SAMPLER_SEED);
    let mut best_val = f32::INFINITY;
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
        best_val = get("best_val").parse().unwrap_or(f32::INFINITY);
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
    for step in start..steps {
        let (x, y) = batch(train, &mut rng);
        let loss = model.loss(&x, &y, B, T);
        loss.backward();
        let gnorm = clip_grad_norm(&params, 1.0);
        let lr = cosine_lr(step, 100, steps, 1e-3, 1e-4);
        opt.step(&params, lr);
        params.iter().for_each(|p| p.zero_grad());
        window = (window.0 + loss.item(), window.1 + 1);

        let done = step + 1;
        if done % eval_every == 0 || done == steps || step == 0 {
            let val_loss = eval();
            let secs = t0.elapsed().as_secs_f64();
            let tok_s = ((done - start) as usize * B * T) as f64 / secs;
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
            let mut ex = extra.to_vec();
            ex.push(("best_val", &best_s));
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
    Ok(())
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

fn rayon_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}
