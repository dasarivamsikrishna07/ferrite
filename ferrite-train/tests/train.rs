//! Gradient accumulation and the `ferrite-train` CLI end to end on a tiny synthetic corpus:
//! resume bit-identity, refusing a changed run, non-finite-step skipping, clear errors,
//! `generate`, `tokenize` and `train-tokenizer`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ferrite_core::Tensor;
use ferrite_nn::{Arch, Config, Gpt};
use ferrite_train::accumulate;

const EOT: &str = "<|endoftext|>";
const BIN: &str = env!("CARGO_BIN_EXE_ferrite-train");

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrite-train-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "ferrite-train {args:?} failed:\n{out}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    out
}

/// Fails with status 1 and an `error:` line, never a panic. Returns stderr.
fn fails(args: &[&str]) -> String {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(1), "ferrite-train {args:?}: {err}");
    assert!(err.starts_with("error: "), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    err
}

/// A small TinyStories-shaped corpus, a tokenizer trained on it through the CLI, and a dataset.
fn dataset(dir: &Path) -> PathBuf {
    let words = [
        "the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "to", "Lily", "Tom", "was",
        "happy",
    ];
    let mut s = 99u64;
    let mut text = String::new();
    for i in 0..300 {
        text.push_str(&format!("Once upon a time {i}"));
        for _ in 0..(10 + i % 17) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            text.push(' ');
            text.push_str(words[(s % words.len() as u64) as usize]);
        }
        text.push_str(".\n");
        text.push_str(EOT);
        text.push('\n');
    }
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, &text).unwrap();
    let tok = dir.join("tok.json");
    let c = corpus.to_str().unwrap();
    let out = ok(&[
        "train-tokenizer",
        "--input",
        c,
        "--vocab-size",
        "300",
        "--out",
        tok.to_str().unwrap(),
    ]);
    assert!(out.contains("trained vocab 300"), "{out}");
    let ds = dir.join("ds");
    let out = ok(&[
        "tokenize",
        "--tokenizer",
        tok.to_str().unwrap(),
        "--input",
        c,
        "--val-every",
        "10",
        "--out",
        ds.to_str().unwrap(),
        "--shard-tokens",
        "3000",
    ]);
    assert!(out.contains("val:"), "{out}");
    // a second build into the same directory needs --force
    let e = fails(&[
        "tokenize",
        "--tokenizer",
        tok.to_str().unwrap(),
        "--input",
        c,
        "--val-every",
        "10",
        "--out",
        ds.to_str().unwrap(),
    ]);
    assert!(e.contains("--force"), "{e}");
    ds
}

/// A tiny Llama-style run with gradient accumulation, eval and frequent checkpoints.
fn train_args<'a>(ds: &'a str, out: &'a str) -> Vec<&'a str> {
    vec![
        "train",
        "--data",
        ds,
        "--out",
        out,
        "--n-layer",
        "2",
        "--n-head",
        "4",
        "--n-kv-head",
        "2",
        "--n-embd",
        "32",
        "--ctx-len",
        "16",
        "--llama",
        "--batch-size",
        "4",
        "--grad-accum",
        "3",
        "--steps",
        "12",
        "--warmup",
        "3",
        "--lr",
        "3e-3",
        "--eval-interval",
        "4",
        "--eval-iters",
        "2",
        "--ckpt-interval",
        "4",
        "--log-interval",
        "2",
        "--sample-tokens",
        "8",
        "--threads",
        "2",
    ]
}

/// `step,lr,train_loss,val_loss,grad_norm` of every log row (tokens/s and elapsed are wall-clock).
fn deterministic_log(dir: &Path) -> Vec<String> {
    fs::read_to_string(dir.join("log.csv"))
        .unwrap()
        .lines()
        .map(|l| l.split(',').take(5).collect::<Vec<_>>().join(","))
        .collect()
}

#[test]
fn cli_resume_is_bit_identical() {
    let dir = tmp("resume");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let full = dir.join("full");
    let cut = dir.join("cut");
    let (full_s, cut_s) = (full.to_str().unwrap(), cut.to_str().unwrap());

    ok(&train_args(ds, full_s));

    // killed after step 6 (last checkpoint at step 4, so steps 5-6 are lost and recomputed)
    let mut a = train_args(ds, cut_s);
    a.extend(["--stop-after", "6"]);
    let out = ok(&a);
    assert!(out.contains("stopping as if killed"), "{out}");
    let out = ok(&train_args(ds, cut_s));
    assert!(out.contains("resumed from"), "{out}");
    assert!(out.contains("at step 4"), "{out}");

    for f in ["ckpt.safetensors", "best.safetensors"] {
        let (x, y) = (
            fs::read(full.join(f)).unwrap(),
            fs::read(cut.join(f)).unwrap(),
        );
        assert!(
            x == y,
            "{f} differs between the uninterrupted and the resumed run"
        );
    }
    let (lf, lc) = (deterministic_log(&full), deterministic_log(&cut));
    assert_eq!(lf, lc);
    assert_eq!(
        lf.len(),
        1 + 1 + 6,
        "header, step 0, then every 2 steps: {lf:?}"
    );
    assert_eq!(
        fs::read_to_string(full.join("samples.txt")).unwrap(),
        fs::read_to_string(cut.join("samples.txt")).unwrap()
    );
    // the loss went down on this easy corpus
    let val = |l: &str| l.split(',').nth(3).unwrap().parse::<f32>().unwrap();
    assert!(val(&lf[1]) > val(&lf[7]) + 0.3, "{lf:?}");

    // a third invocation is a no-op
    let out = ok(&train_args(ds, full_s));
    assert!(out.contains("already finished"), "{out}");

    // resuming with a different trajectory setting is refused with the difference spelled out
    let mut a = train_args(ds, cut_s);
    a.extend(["--steps", "20"]);
    let e = fails(&a);
    assert!(
        e.contains("steps: checkpoint \"steps=12\", now \"steps=20\""),
        "{e}"
    );

    // generate from the run (best.safetensors) and from an explicit checkpoint + tokenizer
    let out = ok(&[
        "generate",
        "--run",
        full_s,
        "--tokens",
        "12",
        "--prompt",
        "Once upon",
    ]);
    assert!(out.starts_with("Once upon"), "{out}");
    let tok = dir.join("tok.json");
    let ck = full.join("ckpt.safetensors");
    let g1 = ok(&[
        "generate",
        "--ckpt",
        ck.to_str().unwrap(),
        "--tokenizer",
        tok.to_str().unwrap(),
        "--seed",
        "3",
        "--tokens",
        "10",
    ]);
    let g2 = ok(&[
        "generate",
        "--ckpt",
        ck.to_str().unwrap(),
        "--seed",
        "3",
        "--tokens",
        "10",
    ]);
    assert_eq!(g1, g2, "sampling is deterministic for a seed");

    // M10 sampling flags: --stream prints the same text; --prompt-file batches prompts, line i
    // sampling like a single prompt with seed + i
    let ck_s = ck.to_str().unwrap();
    let gen_args = |extra: &[&str]| {
        let mut a = vec![
            "generate",
            "--ckpt",
            ck_s,
            "--tokens",
            "16",
            "--top-p",
            "0.9",
            "--repetition-penalty",
            "1.2",
        ];
        a.extend_from_slice(extra);
        ok(&a)
    };
    let single = gen_args(&["--prompt", "Once upon", "--seed", "4"]);
    assert!(single.starts_with("Once upon"), "{single}");
    assert_eq!(
        gen_args(&["--prompt", "Once upon", "--seed", "4", "--stream"]),
        single
    );
    let second = gen_args(&["--prompt", "The cat", "--seed", "5"]);
    let prompts = dir.join("prompts.txt");
    fs::write(&prompts, "Once upon\n\nThe cat\n").unwrap();
    let batch = gen_args(&["--prompt-file", prompts.to_str().unwrap(), "--seed", "4"]);
    assert_eq!(
        batch,
        format!("=== 0 ===\n{single}=== 1 ===\n{second}"),
        "batched rows equal single-prompt runs"
    );
    // greedy ignores the seed; the defaults (no top-p, no penalty) are the old sampler
    let greedy = |seed: &str| {
        ok(&[
            "generate",
            "--ckpt",
            ck_s,
            "--tokens",
            "12",
            "--temperature",
            "0",
            "--seed",
            seed,
        ])
    };
    assert_eq!(greedy("1"), greedy("2"));
    let e = fails(&["generate", "--ckpt", ck_s, "--top-p", "0"]);
    assert!(e.contains("top_p must be in (0, 1]"), "{e}");
    let e = fails(&["generate", "--ckpt", ck_s, "--stop-ids", "1,x"]);
    assert!(e.contains("comma-separated token ids"), "{e}");
    let e = fails(&[
        "generate",
        "--ckpt",
        ck_s,
        "--prompt",
        "a",
        "--prompt-file",
        prompts.to_str().unwrap(),
    ]);
    assert!(e.contains("not both"), "{e}");
    // the wrong tokenizer is refused
    let other = dir.join("other.json");
    ok(&[
        "train-tokenizer",
        "--input",
        dir.join("corpus.txt").to_str().unwrap(),
        "--vocab-size",
        "290",
        "--out",
        other.to_str().unwrap(),
    ]);
    let e = fails(&[
        "generate",
        "--ckpt",
        ck.to_str().unwrap(),
        "--tokenizer",
        other.to_str().unwrap(),
    ]);
    assert!(
        e.contains("not the tokenizer this model was trained with"),
        "{e}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn non_finite_steps_are_skipped_and_resume_too() {
    let dir = tmp("nan");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let full = dir.join("full");
    let cut = dir.join("cut");
    let mut a = train_args(ds, full.to_str().unwrap());
    a.extend(["--debug-nan-at", "3,7"]);
    let out = ok(&a);
    assert!(out.contains("step 3: skipped"), "{out}");
    assert!(
        out.contains("2 step(s) skipped for non-finite gradients: [3, 7]"),
        "{out}"
    );
    let mut a = train_args(ds, cut.to_str().unwrap());
    a.extend(["--debug-nan-at", "3,7", "--stop-after", "5"]);
    ok(&a);
    let mut a = train_args(ds, cut.to_str().unwrap());
    a.extend(["--debug-nan-at", "3,7"]);
    let out = ok(&a);
    assert!(
        out.contains("[3, 7]"),
        "skipped steps survive the resume: {out}"
    );
    assert!(
        fs::read(full.join("ckpt.safetensors")).unwrap()
            == fs::read(cut.join("ckpt.safetensors")).unwrap()
    );

    // NaN on every step: abort after max_skips with a clear message, exit status 1
    let allnan = dir.join("allnan");
    let mut a = train_args(ds, allnan.to_str().unwrap());
    a.extend(["--debug-nan-at", "1,2,3,4", "--max-skips", "3"]);
    let e = fails(&a);
    assert!(e.contains("aborting: 3 consecutive steps"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_errors_are_messages_not_panics() {
    let dir = tmp("errors");
    let missing = dir.join("nope");
    let e = fails(&["train", "--data", missing.to_str().unwrap()]);
    assert!(e.contains("manifest.json"), "{e}");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let out = dir.join("o");
    let o = out.to_str().unwrap();
    let e = fails(&[
        "train", "--data", ds, "--out", o, "--n-embd", "30", "--n-head", "4",
    ]);
    assert!(e.contains("multiple of n_head"), "{e}");
    let e = fails(&["train", "--data", ds, "--out", o, "--ctx-len", "100000"]);
    assert!(e.contains("no shard holds a full window"), "{e}");
    let e = fails(&["train", "--data", ds, "--bogus", "1"]);
    assert!(e.contains("unknown config key \"bogus\""), "{e}");
    let e = fails(&["train", "--data", ds, "--lr", "fast"]);
    assert!(e.contains("expected a number"), "{e}");
    let e = fails(&["train", "--data", ds, "--grad-accum", "0"]);
    assert!(e.contains("grad_accum must be at least 1"), "{e}");
    let cfg = dir.join("bad.cfg");
    fs::write(&cfg, "n_layer = 2\nthis is not a setting\n").unwrap();
    let e = fails(&["train", "--config", cfg.to_str().unwrap()]);
    assert!(e.contains("bad.cfg:2"), "{e}");
    let e = fails(&[
        "generate",
        "--ckpt",
        dir.join("none.safetensors").to_str().unwrap(),
    ]);
    assert!(e.contains("none.safetensors"), "{e}");
    let e = fails(&[
        "tokenize",
        "--tokenizer",
        dir.join("tok.json").to_str().unwrap(),
        "--input",
        "x.txt",
        "--out",
        dir.join("d2").to_str().unwrap(),
        "--eos",
        "<|x|>",
        "--val-every",
        "2",
    ]);
    assert!(e.contains("no special token"), "{e}");
    let e = fails(&["frobnicate"]);
    assert!(e.contains("unknown command"), "{e}");

    // a config file works like flags
    fs::write(&cfg, format!("data = \"{ds}\"\nout = \"{o}\"\nn_layer = 1\nn_embd = 16\nn_head = 2\nctx_len = 8\nsteps = 2\nbatch_size = 2\neval_iters = 1\nsample_tokens = 0\n")).unwrap();
    let s = ok(&["train", "--config", cfg.to_str().unwrap()]);
    assert!(s.contains("trained steps 0..2"), "{s}");
    let run = fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run.contains("n_layer = 1"), "{run}");
    let _ = fs::remove_dir_all(&dir);
}

/// N micro-batches of b rows, each loss scaled by 1/N, accumulate the same gradient as one batch
/// of N*b rows, up to float rounding.
#[test]
fn gradient_accumulation_matches_one_big_batch() {
    for arch in [Arch::GPT2, Arch::LLAMA] {
        let cfg = Config {
            vocab_size: 37,
            ctx_len: 8,
            n_embd: 32,
            n_head: 4,
            n_layer: 2,
            arch,
        };
        let (n, b, t) = (4usize, 3usize, 8usize);
        let mut s = 5u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 37) as usize
        };
        let rows: Vec<(Vec<usize>, Vec<usize>)> = (0..n)
            .map(|_| {
                let x: Vec<usize> = (0..b * t).map(|_| rnd()).collect();
                let y: Vec<usize> = (0..b * t).map(|_| rnd()).collect();
                (x, y)
            })
            .collect();
        let grads = |m: &Gpt| -> Vec<Vec<f32>> {
            m.parameters()
                .into_iter()
                .map(|(_, p): (String, Tensor)| {
                    let g = p.grad().unwrap_or_default();
                    p.zero_grad();
                    g
                })
                .collect()
        };
        let model = Gpt::new(cfg, 11);
        let acc_loss = accumulate(&model, &rows, b, t);
        let g_acc = grads(&model);
        let big = vec![(
            rows.iter().flat_map(|r| r.0.clone()).collect::<Vec<_>>(),
            rows.iter().flat_map(|r| r.1.clone()).collect::<Vec<_>>(),
        )];
        let big_loss = accumulate(&model, &big, n * b, t);
        let g_big = grads(&model);
        let (mut max_abs, mut max_rel, mut norm) = (0f32, 0f32, 0f64);
        for (a, c) in g_acc.iter().zip(&g_big) {
            assert_eq!(a.len(), c.len());
            for (x, y) in a.iter().zip(c) {
                let d = (x - y).abs();
                max_abs = max_abs.max(d);
                max_rel = max_rel.max(d / y.abs().max(1e-3));
                norm += (*y as f64).powi(2);
            }
        }
        println!(
            "{arch:?}: loss {acc_loss} vs {big_loss} (diff {:.2e}); grads max |diff| {max_abs:.2e}, max rel {max_rel:.2e}, grad norm {:.3}",
            (acc_loss - big_loss).abs(),
            norm.sqrt()
        );
        assert!(
            (acc_loss - big_loss).abs() < 1e-5,
            "{acc_loss} vs {big_loss}"
        );
        assert!(max_abs < 1e-6, "max abs grad diff {max_abs}");
        assert!(max_rel < 1e-3, "max rel grad diff {max_rel}");
    }
}

/// Without the `cuda` feature, `--device cuda` is refused with a message saying how to build
/// with CUDA, not a panic.
#[cfg(not(feature = "cuda"))]
#[test]
fn device_cuda_without_the_feature_is_a_clear_error() {
    let dir = tmp("nocuda");
    let ds = dataset(&dir);
    let out = dir.join("run");
    let mut a = train_args(ds.to_str().unwrap(), out.to_str().unwrap());
    a.extend(["--device", "cuda"]);
    let e = fails(&a);
    assert!(e.contains("--features cuda"), "{e}");
}

/// `--device cuda` (needs a GPU): the run trains on the GPU (loss falls), a run killed and
/// resumed on the GPU is bit-identical to one that never stopped (checkpoint files, logged
/// losses, samples), a GPU checkpoint resumes on the CPU and a CPU checkpoint on the GPU, and
/// `generate` reads a GPU run's checkpoint.
#[cfg(feature = "cuda")]
#[test]
fn cli_gpu_training_resumes_bit_identically_and_across_devices() {
    let dir = tmp("gpu");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let gpu_args = |out: &Path| {
        let mut a: Vec<String> = train_args(ds, out.to_str().unwrap())
            .into_iter()
            .map(String::from)
            .collect();
        a.extend(["--device".into(), "cuda".into()]);
        a
    };
    let run_s = |a: &[String]| ok(&a.iter().map(String::as_str).collect::<Vec<_>>());
    let (full, cut) = (dir.join("full"), dir.join("cut"));

    let out = run_s(&gpu_args(&full));
    assert!(out.contains("on cuda:0"), "{out}");
    let mut a = gpu_args(&cut);
    a.extend(["--stop-after".into(), "6".into()]);
    run_s(&a);
    let out = run_s(&gpu_args(&cut));
    assert!(
        out.contains("resumed from") && out.contains("at step 4"),
        "{out}"
    );
    for f in ["ckpt.safetensors", "best.safetensors"] {
        assert!(
            fs::read(full.join(f)).unwrap() == fs::read(cut.join(f)).unwrap(),
            "{f} differs between the uninterrupted and the resumed GPU run"
        );
    }
    let (lf, lc) = (deterministic_log(&full), deterministic_log(&cut));
    assert_eq!(lf, lc);
    assert_eq!(
        fs::read_to_string(full.join("samples.txt")).unwrap(),
        fs::read_to_string(cut.join("samples.txt")).unwrap()
    );
    let val = |l: &str| l.split(',').nth(3).unwrap().parse::<f32>().unwrap();
    assert!(val(&lf[1]) > val(&lf[7]) + 0.3, "{lf:?}");

    // the same run on the CPU ends close to the GPU run (rounding differs, the trajectory not)
    let cpu = dir.join("cpu");
    ok(&train_args(ds, cpu.to_str().unwrap()));
    let lcpu = deterministic_log(&cpu);
    let last = |l: &[String]| val(&l[7]);
    assert!(
        (last(&lcpu) - last(&lf)).abs() < 0.02,
        "final val loss cpu {} vs gpu {}",
        last(&lcpu),
        last(&lf)
    );

    // a GPU checkpoint (step 8) continues on the CPU, and a CPU checkpoint on the GPU
    let g2c = dir.join("g2c");
    let mut a = gpu_args(&g2c);
    a.extend(["--stop-after".into(), "8".into()]);
    run_s(&a);
    let out = ok(&train_args(ds, g2c.to_str().unwrap()));
    assert!(out.contains("resumed from"), "{out}");
    assert!(out.contains("on cpu"), "{out}");
    let c2g = dir.join("c2g");
    let mut a = train_args(ds, c2g.to_str().unwrap());
    a.extend(["--stop-after", "8"]);
    ok(&a);
    let out = run_s(&gpu_args(&c2g));
    assert!(
        out.contains("resumed from") && out.contains("on cuda:0"),
        "{out}"
    );
    for d in [&g2c, &c2g] {
        let l = deterministic_log(d);
        assert_eq!(l.len(), lf.len(), "{d:?}: {l:?}");
        assert!(
            (last(&l) - last(&lf)).abs() < 0.02,
            "{d:?}: {l:?} vs {lf:?}"
        );
    }

    // generate (CPU) from the GPU run
    let out = ok(&[
        "generate",
        "--run",
        full.to_str().unwrap(),
        "--tokens",
        "12",
        "--prompt",
        "Once upon",
    ]);
    assert!(out.starts_with("Once upon"), "{out}");
}

#[test]
fn train_tokenizer_extra_special_tokens() {
    let dir = tmp("specials");
    let mut text = String::new();
    for i in 0..200 {
        text.push_str(&format!(
            "def f{i}(x):\n    if x:\n        return x + {i}\n    return 0\n"
        ));
        text.push_str(EOT);
    }
    let corpus = dir.join("code.txt");
    fs::write(&corpus, &text).unwrap();
    let c = corpus.to_str().unwrap();
    let tok = dir.join("tok.json");
    let fim = "<|fim_prefix|>,<|fim_middle|>,<|fim_suffix|>";
    let out = ok(&[
        "train-tokenizer",
        "--input",
        c,
        "--vocab-size",
        "300",
        "--special-tokens",
        fim,
        "--out",
        tok.to_str().unwrap(),
    ]);
    assert!(out.contains("trained vocab 300 (40 merges)"), "{out}");
    let t = ferrite_tok::Tokenizer::load(&tok).unwrap();
    // <|endoftext|> stays first, the extra tokens follow in the order given, all after the merges
    for (i, s) in [EOT, "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]
        .iter()
        .enumerate()
    {
        assert_eq!(t.special_token_id(s), Some(296 + i as u32), "{s}");
    }
    let ids = t.encode("<|fim_prefix|>def<|fim_suffix|>x<|fim_middle|>");
    assert_eq!(ids[0], 297);
    assert!(ids.contains(&299) && ids.contains(&298), "{ids:?}");
    // the dataset builder still uses <|endoftext|> as EOS with such a tokenizer
    let ds = dir.join("ds");
    ok(&[
        "tokenize",
        "--tokenizer",
        tok.to_str().unwrap(),
        "--input",
        c,
        "--val-every",
        "10",
        "--out",
        ds.to_str().unwrap(),
    ]);
    let out = ok(&["inspect", ds.to_str().unwrap()]);
    assert!(out.contains("eos Some(296)"), "{out}");
    // bad lists are errors, not panics
    for (list, msg) in [
        ("<|a|>,,<|b|>", "empty token"),
        ("<|a|>,<|a|>", "listed twice"),
        (EOT, "listed twice"),
    ] {
        let e = fails(&[
            "train-tokenizer",
            "--input",
            c,
            "--vocab-size",
            "300",
            "--special-tokens",
            list,
            "--out",
            dir.join("bad.json").to_str().unwrap(),
        ]);
        assert!(e.contains(msg), "{list}: {e}");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The `loss_scale` column of every log row (fp16 runs).
fn scale_column(dir: &Path) -> Vec<String> {
    fs::read_to_string(dir.join("log.csv"))
        .unwrap()
        .lines()
        .map(|l| l.split(',').nth(7).unwrap_or("").to_string())
        .collect()
}

/// `precision = fp16` bookkeeping, on any device (on the CPU the matmuls stay f32 and only the
/// loss scaling runs): a poisoned gradient counts as an fp16 overflow (the step is skipped and
/// the scale halves, without counting toward `max_skips`), the scale grows after
/// `loss_scale_growth` clean steps, the scale is logged, and a run killed and resumed is
/// bit-identical to one that never stopped because the checkpoint holds the scaler state.
/// Switching an fp32 run to fp16 is refused.
fn fp16_bookkeeping(device: &str) {
    let dir = tmp(&format!("fp16-{}", device.replace(':', "")));
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let args = |out: &Path, extra: &[&str]| {
        let mut a: Vec<String> = train_args(ds, out.to_str().unwrap())
            .into_iter()
            .map(String::from)
            .collect();
        for s in [
            "--device",
            device,
            "--precision",
            "fp16",
            "--loss-scale-init",
            "1024",
            "--loss-scale-growth",
            "3",
            "--debug-nan-at",
            "2,7",
            "--max-skips",
            "1",
        ]
        .iter()
        .chain(extra)
        {
            a.push(s.to_string());
        }
        a
    };
    let run_s = |a: &[String]| ok(&a.iter().map(String::as_str).collect::<Vec<_>>());
    let (full, cut) = (dir.join("full"), dir.join("cut"));
    let out = run_s(&args(&full, &[]));
    assert!(out.contains("precision fp16"), "{out}");
    assert!(
        out.contains("step 2: skipped, fp16 overflow at loss scale 1024")
            && out.contains("loss scale now 512"),
        "{out}"
    );
    assert!(out.contains("[2, 7]"), "{out}");
    assert!(out.contains("fp16: final loss scale"), "{out}");
    // the scale after each logged step (rows at steps 0, 2, 4, ..., 12): 1024 at the start;
    // 512 after the overflow at step 2; still 512 at 4 (steps 3, 4 clean); 1024 at 6 (grew
    // after the third clean step, 5); 512 at 8 (overflow at 7); 1024 at 10 (8, 9, 10 clean);
    // 1024 at 12
    let scales = scale_column(&full);
    assert_eq!(scales[0], "loss_scale", "{scales:?}");
    assert_eq!(
        &scales[1..],
        &["1024", "512", "512", "1024", "512", "1024", "1024"],
        "{scales:?}"
    );
    let mut a = args(&cut, &["--stop-after", "6"]);
    run_s(&a);
    a = args(&cut, &[]);
    let out = run_s(&a);
    assert!(
        out.contains("resumed from") && out.contains("at step 4"),
        "{out}"
    );
    for f in ["ckpt.safetensors", "best.safetensors"] {
        assert!(
            fs::read(full.join(f)).unwrap() == fs::read(cut.join(f)).unwrap(),
            "{f} differs between the uninterrupted and the resumed fp16 run"
        );
    }
    assert_eq!(deterministic_log(&full), deterministic_log(&cut));
    assert_eq!(scale_column(&full), scale_column(&cut));
    let lf = deterministic_log(&full);
    let val = |l: &str| l.split(',').nth(3).unwrap().parse::<f32>().unwrap();
    assert!(val(&lf[1]) > val(&lf[7]) + 0.2, "{lf:?}");

    // an fp32 checkpoint does not continue as fp16
    let f32_run = dir.join("f32");
    let mut a = train_args(ds, f32_run.to_str().unwrap());
    a.extend(["--device", device, "--stop-after", "4"]);
    ok(&a);
    let mut a = train_args(ds, f32_run.to_str().unwrap());
    a.extend(["--device", device, "--precision", "fp16"]);
    let e = fails(&a);
    assert!(e.contains("precision"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fp16_loss_scaling_bookkeeping_and_resume_on_the_cpu() {
    fp16_bookkeeping("cpu");
}

#[test]
fn finetune_refuses_fp16() {
    let e = fails(&[
        "finetune",
        "--base",
        "b.safetensors",
        "--sft-data",
        "d.jsonl",
        "--precision",
        "fp16",
    ]);
    assert!(e.contains("fp32 only"), "{e}");
}

/// `precision = fp16` on the GPU (fp16 GEMMs on the tensor cores): the same bookkeeping and
/// bit-identical resume, and the fp16 run's validation losses stay within 0.05 of the fp32 GPU
/// run's at every evaluation (the two runs skip the same poisoned steps).
#[cfg(feature = "cuda")]
#[test]
fn cli_gpu_fp16_training_resumes_bit_identically_and_tracks_fp32() {
    fp16_bookkeeping("cuda");
    let dir = tmp("fp16-vs-fp32");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let run = |out: &Path, fp16: bool| {
        let mut a = train_args(ds, out.to_str().unwrap());
        a.extend(["--device", "cuda", "--steps", "24", "--eval-interval", "4"]);
        if fp16 {
            a.extend(["--precision", "fp16"]);
        }
        ok(&a);
        let vals: Vec<f32> = deterministic_log(out)
            .iter()
            .skip(1)
            .filter_map(|l| l.split(',').nth(3).and_then(|v| v.parse().ok()))
            .collect();
        vals
    };
    let v32 = run(&dir.join("fp32"), false);
    let v16 = run(&dir.join("fp16"), true);
    eprintln!("validation losses fp32 {v32:?}\nvalidation losses fp16 {v16:?}");
    assert_eq!(v32.len(), v16.len());
    for (a, b) in v32.iter().zip(&v16) {
        assert!((a - b).abs() < 0.05, "fp32 {v32:?} vs fp16 {v16:?}");
    }
    assert!(v16.last().unwrap() < &(v16[0] - 0.3), "{v16:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// The value after `"key": ` in a `RESULT {json}` line.
fn result_field(out: &str, key: &str) -> f64 {
    let line = out
        .lines()
        .find_map(|l| l.strip_prefix("RESULT "))
        .unwrap_or_else(|| panic!("no RESULT line in {out}"));
    let v: serde_json::Value = serde_json::from_str(line).unwrap();
    v[key].as_f64().unwrap_or_else(|| panic!("{key} in {line}"))
}

#[test]
fn cli_quantize_then_generate_perplexity_and_bench() {
    let dir = tmp("quant");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let run_dir = dir.join("run");
    let run_s = run_dir.to_str().unwrap();
    // a prompt with a trailing space survives run.txt (the config quoting fix)
    let mut a = train_args(ds, run_s);
    a.extend(["--sample-prompt", "Once "]);
    ok(&a);
    let run_txt = fs::read_to_string(run_dir.join("run.txt")).unwrap();
    assert!(run_txt.contains("sample_prompt = \"Once \"\n"), "{run_txt}");
    let mut back = ferrite_train::TrainConfig::default();
    back.apply_file_text(&run_txt, "run.txt").unwrap();
    assert_eq!(back.sample_prompt, "Once ");

    let best = run_dir.join("best.safetensors");
    let best_s = best.to_str().unwrap();
    let q8 = dir.join("q8.safetensors");
    let q4 = dir.join("q4.safetensors");
    let (q8_s, q4_s) = (q8.to_str().unwrap(), q4.to_str().unwrap());
    let out = ok(&["quantize", "--ckpt", best_s, "--bits", "8", "--out", q8_s]);
    assert!(out.contains("INT8 g32, head INT8"), "{out}");
    let out = ok(&[
        "quantize",
        "--ckpt",
        best_s,
        "--bits",
        "4",
        "--group-size",
        "64",
        "--head-bits",
        "32",
        "--out",
        q4_s,
    ]);
    assert!(out.contains("INT4 g64, head f32"), "{out}");
    let (f32_len, q8_len) = (
        fs::metadata(&best).unwrap().len(),
        fs::metadata(&q8).unwrap().len(),
    );
    assert!(q8_len < f32_len, "{q8_len} vs {f32_len}");

    // generate reads the quantized file and says so; greedy is deterministic
    let g = |ckpt: &str| {
        let o = run(&[
            "generate",
            "--ckpt",
            ckpt,
            "--tokens",
            "10",
            "--temperature",
            "0",
            "--prompt",
            "Once upon",
        ]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    };
    let (text8, err8) = g(q8_s);
    assert!(text8.starts_with("Once upon"), "{text8}");
    assert!(
        err8.contains("weights INT8 g32, head INT8 (kernel "),
        "{err8}"
    );
    assert_eq!(g(q8_s).0, text8);
    let (_, err4) = g(q4_s);
    assert!(err4.contains("INT4 g64, head f32"), "{err4}");
    let (_, errf) = g(best_s);
    assert!(errf.contains("weights f32"), "{errf}");
    // batched prompts from a file
    let prompts = dir.join("prompts.txt");
    fs::write(&prompts, "Once upon\nthe cat\n").unwrap();
    let out = ok(&[
        "generate",
        "--ckpt",
        q4_s,
        "--prompt-file",
        prompts.to_str().unwrap(),
        "--tokens",
        "6",
    ]);
    assert!(out.contains("=== 1 ==="), "{out}");

    // perplexity on the validation split: INT8 tracks f32 closely
    let ppl = |ckpt: &str| {
        result_field(
            &ok(&[
                "perplexity",
                "--ckpt",
                ckpt,
                "--data",
                ds,
                "--max-tokens",
                "400",
            ]),
            "ppl",
        )
    };
    let (pf, p8, p4) = (ppl(best_s), ppl(q8_s), ppl(q4_s));
    assert!(pf.is_finite() && p4.is_finite());
    assert!((p8 - pf).abs() / pf < 0.02, "f32 {pf}, INT8 {p8}");
    // the text form tokenizes with the checkpoint's tokenizer
    let text = dir.join("text.txt");
    fs::write(
        &text,
        "Once upon a time the cat sat on a mat and the dog ran.",
    )
    .unwrap();
    let out = ok(&[
        "perplexity",
        "--ckpt",
        q8_s,
        "--text",
        text.to_str().unwrap(),
    ]);
    assert!(result_field(&out, "scored_tokens") > 0.0, "{out}");

    let out = ok(&[
        "bench-decode",
        "--ckpt",
        q4_s,
        "--prompt-tokens",
        "4",
        "--tokens",
        "8",
        "--batch",
        "2",
        "--repeats",
        "1",
    ]);
    assert!(result_field(&out, "decode_tokens_per_s") > 0.0, "{out}");

    // clear errors, never panics
    let e = fails(&["quantize", "--ckpt", q8_s, "--bits", "4", "--out", q4_s]);
    assert!(e.contains("is a quantized model"), "{e}");
    let e = fails(&["quantize", "--ckpt", best_s, "--bits", "3", "--out", q4_s]);
    assert!(e.contains("--bits 3"), "{e}");
    let e = fails(&["quantize", "--ckpt", best_s, "--out", q4_s]);
    assert!(e.contains("--bits"), "{e}");
    let e = fails(&[
        "quantize",
        "--ckpt",
        best_s,
        "--bits",
        "8",
        "--group-size",
        "48",
        "--out",
        q4_s,
    ]);
    assert!(e.contains("group size 48"), "{e}");
    let e = fails(&[
        "bench-decode",
        "--ckpt",
        q8_s,
        "--prompt-tokens",
        "10",
        "--tokens",
        "10",
    ]);
    assert!(e.contains("exceeds the context"), "{e}");
}

#[test]
fn cli_speculative_generate_and_bench() {
    let dir = tmp("spec");
    let ds = dataset(&dir);
    let ds = ds.to_str().unwrap();
    let target = dir.join("target");
    let target_s = target.to_str().unwrap();
    ok(&train_args(ds, target_s));
    // a smaller draft on the same data (so the same tokenizer): 1 layer, 16 wide
    let draft = dir.join("draft");
    let draft_s = draft.to_str().unwrap();
    let mut a = train_args(ds, draft_s);
    a.extend(["--n-layer", "1", "--n-embd", "16"]);
    ok(&a);
    let best = target.join("best.safetensors");
    let best_s = best.to_str().unwrap();
    let dbest = draft.join("best.safetensors");
    let dbest_s = dbest.to_str().unwrap();
    let d4 = dir.join("draft-int4.safetensors");
    let d4_s = d4.to_str().unwrap();
    ok(&["quantize", "--ckpt", dbest_s, "--bits", "4", "--out", d4_s]);
    let q8 = dir.join("target-int8.safetensors");
    let q8_s = q8.to_str().unwrap();
    ok(&["quantize", "--ckpt", best_s, "--bits", "8", "--out", q8_s]);

    let gen_text = |ckpt: &str, extra: &[&str]| {
        let mut a = vec![
            "generate",
            "--ckpt",
            ckpt,
            "--tokens",
            "10",
            "--temperature",
            "0",
            "--prompt",
            "Once upon",
        ];
        a.extend(extra);
        let o = run(&a);
        assert!(
            o.status.success(),
            "{a:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    };
    // greedy speculative text equals the target's own greedy text, for f32 and INT8 targets and
    // f32 and INT4 drafts, streamed or not
    for t in [best_s, q8_s] {
        let (want, _) = gen_text(t, &[]);
        assert!(want.starts_with("Once upon"), "{want}");
        for d in [dbest_s, d4_s] {
            for extra in [&["--draft-k", "3"][..], &["--draft-k", "1", "--stream"][..]] {
                let mut x = vec!["--draft", d];
                x.extend(extra);
                let (got, err) = gen_text(t, &x);
                assert_eq!(got, want, "target {t}, draft {d}, {extra:?}");
                assert!(err.contains("[target "), "{err}");
                assert!(err.contains("draft "), "{err}");
                assert!(err.contains("acceptance "), "{err}");
            }
        }
    }
    let (_, err) = gen_text(q8_s, &["--draft", d4_s]);
    assert!(
        err.contains("weights INT8 g32, head INT8 (kernel "),
        "{err}"
    );
    assert!(
        err.contains("weights INT4 g32, head INT8 (kernel "),
        "{err}"
    );
    // sampling runs too (any text; the distribution is tested in ferrite-nn)
    let (s, _) = gen_text(
        best_s,
        &["--draft", d4_s, "--temperature", "0.8", "--seed", "3"],
    );
    assert!(s.starts_with("Once upon"), "{s}");

    // bench: HumanEval-style jsonl prompts, two draft lengths
    let prompts = dir.join("prompts.jsonl");
    fs::write(
        &prompts,
        "{\"task_id\": \"a\", \"prompt\": \"Once upon a time the cat\"}\n\
         {\"task_id\": \"b\", \"prompt\": \"the dog ran to\"}\n",
    )
    .unwrap();
    let out = ok(&[
        "bench-decode",
        "--ckpt",
        q8_s,
        "--draft",
        d4_s,
        "--draft-k",
        "2,4",
        "--prompt-file",
        prompts.to_str().unwrap(),
        "--tokens",
        "6",
    ]);
    assert!(out.contains("target-only:"), "{out}");
    assert!(out.contains("speculative k 4:"), "{out}");
    assert!(
        out.contains("output identical to target-only greedy"),
        "{out}"
    );
    let spec: Vec<serde_json::Value> = out
        .lines()
        .filter_map(|l| l.strip_prefix("RESULT "))
        .map(|l| serde_json::from_str(l).unwrap())
        .filter(|v: &serde_json::Value| v["mode"] == "speculative")
        .collect();
    assert_eq!(spec.len(), 2, "{out}");
    for v in &spec {
        assert_eq!(v["new_tokens"].as_u64(), Some(12), "{v}");
        let a = v["acceptance"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&a), "{v}");
        assert!(v["tokens_per_s"].as_f64().unwrap() > 0.0, "{v}");
    }
    // sampling bench: no identity claim
    let out = ok(&[
        "bench-decode",
        "--ckpt",
        best_s,
        "--draft",
        dbest_s,
        "--prompt-file",
        prompts.to_str().unwrap(),
        "--tokens",
        "6",
        "--temperature",
        "1",
    ]);
    assert!(!out.contains("output identical"), "{out}");

    // clear errors
    let e = fails(&[
        "generate",
        "--ckpt",
        best_s,
        "--draft",
        d4_s,
        "--prompt-file",
        prompts.to_str().unwrap(),
    ]);
    assert!(e.contains("batch size 1"), "{e}");
    let e = fails(&[
        "generate",
        "--ckpt",
        best_s,
        "--draft",
        d4_s,
        "--draft-k",
        "0",
        "--prompt",
        "the",
    ]);
    assert!(e.contains("at least 1"), "{e}");
    let e = fails(&[
        "bench-decode",
        "--ckpt",
        best_s,
        "--draft",
        d4_s,
        "--draft-k",
        "0",
        "--prompt-file",
        prompts.to_str().unwrap(),
    ]);
    assert!(e.contains("--draft-k"), "{e}");
    let e = fails(&[
        "generate",
        "--ckpt",
        best_s,
        "--draft",
        dir.join("missing.safetensors").to_str().unwrap(),
    ]);
    assert!(e.contains("missing.safetensors"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}
