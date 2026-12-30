//! Data-parallel `ferrite-train train` (`--devices`), end to end on a tiny synthetic corpus:
//!
//! - two replicas train to the same losses and weights as one device with gradient
//!   accumulation over the same micro-batches (the max differences are printed as `DDP ...`
//!   lines and bounded tightly);
//! - a two-replica run killed and resumed is bit-identical to one that never stopped (the
//!   replicas are also checked bit-identical before every checkpoint by the trainer itself);
//! - checkpoints are device-count independent: two replicas resume on one device and the
//!   reverse;
//! - a non-finite gradient on one replica makes every replica skip the step, and fp16 loss
//!   scaling keeps one scale;
//! - invalid device lists are clear errors.
//!
//! The CPU tests use CPU replicas (`--devices cpu,cpu`, which share the cores: a test of the
//! code paths, not a speed-up) and run in every build; the GPU test (feature `cuda`) runs the
//! same comparisons on `cuda:0,cuda:1` and prints `SKIP` on a machine with one GPU.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ferrite_core::safetensors::SafeTensors;

const EOT: &str = "<|endoftext|>";
const BIN: &str = env!("CARGO_BIN_EXE_ferrite-train");

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrite-ddp-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[String]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn ok(args: &[String]) -> String {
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
fn fails(args: &[String]) -> String {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(1), "ferrite-train {args:?}: {err}");
    assert!(err.starts_with("error: "), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    err
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

/// A small corpus, a tokenizer trained on it through the CLI, and a dataset.
fn dataset(dir: &Path) -> String {
    let words = [
        "the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "to", "Lily", "Tom", "was",
        "happy",
    ];
    let mut x = 99u64;
    let mut text = String::new();
    for i in 0..300 {
        text.push_str(&format!("Once upon a time {i}"));
        for _ in 0..(10 + i % 17) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            text.push(' ');
            text.push_str(words[(x % words.len() as u64) as usize]);
        }
        text.push_str(".\n");
        text.push_str(EOT);
        text.push('\n');
    }
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, &text).unwrap();
    let (c, tok, ds) = (
        corpus.to_str().unwrap().to_string(),
        dir.join("tok.json").to_str().unwrap().to_string(),
        dir.join("ds").to_str().unwrap().to_string(),
    );
    ok(&s(&[
        "train-tokenizer",
        "--input",
        &c,
        "--vocab-size",
        "300",
        "--out",
        &tok,
    ]));
    ok(&s(&[
        "tokenize",
        "--tokenizer",
        &tok,
        "--input",
        &c,
        "--val-every",
        "10",
        "--out",
        &ds,
        "--shard-tokens",
        "3000",
    ]));
    ds
}

/// A tiny Llama-style run (tied embedding and head) with 2 micro-batches per step, eval and
/// frequent checkpoints, on `devices` (a `--devices` value, or `None` for one device).
fn args(ds: &str, out: &Path, devices: Option<&str>, extra: &[&str]) -> Vec<String> {
    let mut a = s(&[
        "train",
        "--data",
        ds,
        "--out",
        out.to_str().unwrap(),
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
        "2",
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
    ]);
    if let Some(d) = devices {
        a.extend(s(&["--devices", d]));
    }
    a.extend(s(extra));
    a
}

/// `step,lr,train_loss,val_loss,grad_norm` of every log row (the rest is wall-clock), plus the
/// fp16 loss-scale column if there is one.
fn log_rows(dir: &Path) -> Vec<Vec<String>> {
    fs::read_to_string(dir.join("log.csv"))
        .unwrap()
        .lines()
        .map(|l| {
            l.split(',')
                .enumerate()
                .filter(|(i, _)| *i < 5 || *i == 7)
                .map(|(_, v)| v.to_string())
                .collect()
        })
        .collect()
}

/// Max |a − b| over the numeric log columns (train, val loss, grad norm) of two runs, which
/// must have the same rows, steps and learning rates.
fn log_diff(a: &Path, b: &Path) -> f64 {
    let (ra, rb) = (log_rows(a), log_rows(b));
    assert_eq!(ra.len(), rb.len(), "{ra:?}\nvs\n{rb:?}");
    let mut worst = 0.0f64;
    for (x, y) in ra.iter().zip(&rb).skip(1) {
        assert_eq!(x[..2], y[..2], "step / lr");
        assert_eq!(x.get(5), y.get(5), "loss scale");
        for k in 2..5 {
            match (x[k].parse::<f64>(), y[k].parse::<f64>()) {
                (Ok(p), Ok(q)) if p.is_nan() && q.is_nan() => {}
                (Ok(p), Ok(q)) => worst = worst.max((p - q).abs()),
                _ => assert_eq!(x[k], y[k], "column {k}"),
            }
        }
    }
    worst
}

/// Max |a − b| over every tensor of two checkpoints (weights and AdamW moments).
fn ckpt_diff(a: &Path, b: &Path) -> f64 {
    let (sa, sb) = (
        SafeTensors::load(a.join("ckpt.safetensors")).unwrap(),
        SafeTensors::load(b.join("ckpt.safetensors")).unwrap(),
    );
    assert_eq!(
        sa.tensors.keys().collect::<Vec<_>>(),
        sb.tensors.keys().collect::<Vec<_>>()
    );
    let mut worst = 0.0f64;
    for (k, (shape, va)) in &sa.tensors {
        let (shape_b, vb) = &sb.tensors[k];
        assert_eq!(shape, shape_b, "{k}");
        for (x, y) in va.iter().zip(vb) {
            worst = worst.max((*x as f64 - *y as f64).abs());
        }
    }
    worst
}

fn same_files(a: &Path, b: &Path) -> bool {
    ["ckpt.safetensors", "best.safetensors", "samples.txt"]
        .iter()
        .all(|f| fs::read(a.join(f)).unwrap() == fs::read(b.join(f)).unwrap())
}

/// The data-parallel properties on `devices` (two replicas) against `single` (one device):
/// accumulation (same losses and weights), kill-and-resume, resume across device counts and a
/// poisoned step, with the max differences printed.
fn data_parallel_properties(name: &str, ds: &str, single: &str, devices: &str, extra: &[&str]) {
    let dir = tmp(name);
    let one = dir.join("one");
    let two = dir.join("two");
    let out1 = ok(&args(ds, &one, Some(single), extra));
    assert!(!out1.contains("data parallel"), "{out1}");
    let out2 = ok(&args(ds, &two, Some(devices), extra));
    assert!(
        out2.contains(&format!(
            "on {devices} (data parallel: 2 replicas, 1 micro-batch(es)"
        )) && out2.contains("gradient values all-reduced over 2 replicas")
            && out2.contains("all-reduce"),
        "{out2}"
    );
    let (dl, dc) = (log_diff(&one, &two), ckpt_diff(&one, &two));
    println!(
        "DDP {name}: {devices} vs {single} with accumulation, 12 steps: max log diff {dl:e}, max checkpoint diff {dc:e}"
    );
    assert!(
        dl <= 1e-4 && dc <= 1e-4,
        "log diff {dl:e}, checkpoint diff {dc:e}"
    );

    // 4 micro-batches: 2 per replica, summed in another order than on one device
    let (one4, two4) = (dir.join("one4"), dir.join("two4"));
    let mut e4 = extra.to_vec();
    e4.extend(["--grad-accum", "4"]);
    ok(&args(ds, &one4, Some(single), &e4));
    ok(&args(ds, &two4, Some(devices), &e4));
    let (dl4, dc4) = (log_diff(&one4, &two4), ckpt_diff(&one4, &two4));
    println!(
        "DDP {name}: grad_accum 4 (2 per replica): max log diff {dl4:e}, max checkpoint diff {dc4:e}"
    );
    assert!(
        dl4 <= 1e-4 && dc4 <= 1e-4,
        "log diff {dl4:e}, checkpoint diff {dc4:e}"
    );

    // killed and resumed on the same devices: bit-identical to the uninterrupted run
    let cut = dir.join("cut");
    let mut a = args(ds, &cut, Some(devices), extra);
    a.extend(s(&["--stop-after", "6"]));
    ok(&a);
    let out = ok(&args(ds, &cut, Some(devices), extra));
    assert!(
        out.contains("resumed from") && out.contains("at step 4"),
        "{out}"
    );
    assert!(
        same_files(&two, &cut),
        "{name}: resumed two-replica run differs"
    );
    assert_eq!(log_rows(&two), log_rows(&cut));

    // device-count independent: two replicas -> one device, one device -> two replicas
    for (label, first, then) in [("2->1", devices, single), ("1->2", single, devices)] {
        let d = dir.join(format!("resume{}", label.replace("->", "to")));
        let mut a = args(ds, &d, Some(first), extra);
        a.extend(s(&["--stop-after", "8"]));
        ok(&a);
        let out = ok(&args(ds, &d, Some(then), extra));
        assert!(
            out.contains("resumed from") && out.contains(&format!("on {then}")),
            "{out}"
        );
        let (dl, dc) = (log_diff(&two, &d), ckpt_diff(&two, &d));
        println!(
            "DDP {name}: resume {label}: max log diff {dl:e}, max checkpoint diff {dc:e} vs the uninterrupted two-replica run"
        );
        assert!(dl <= 1e-4 && dc <= 1e-4, "{label}: {dl:e} / {dc:e}");
    }

    // a NaN injected into replica 0's gradient at step 5: every replica skips it
    let (n1, n2) = (dir.join("nan1"), dir.join("nan2"));
    let mut e = extra.to_vec();
    e.extend(["--debug-nan-at", "5"]);
    ok(&args(ds, &n1, Some(single), &e));
    let out = ok(&args(ds, &n2, Some(devices), &e));
    assert!(out.contains("step 5: skipped"), "{out}");
    let dn = log_diff(&n1, &n2).max(ckpt_diff(&n1, &n2));
    println!("DDP {name}: step 5 poisoned: max diff {dn:e} vs one device");
    assert!(dn <= 1e-4, "{dn:e}");
}

#[test]
fn cpu_replicas_match_one_device_and_resume_across_device_counts() {
    let dir = tmp("cpu");
    let ds = dataset(&dir);
    data_parallel_properties("cpu-fp32", &ds, "cpu", "cpu,cpu", &[]);
    // fp16 bookkeeping (on the CPU the matmuls stay f32): one loss scale for both replicas,
    // halved by the poisoned step and grown every 3 clean steps, as on one device
    data_parallel_properties(
        "cpu-fp16",
        &ds,
        "cpu",
        "cpu,cpu",
        &["--precision", "fp16", "--loss-scale-growth", "3"],
    );
}

#[test]
fn invalid_device_lists_are_clear_errors() {
    let dir = tmp("errors");
    let ds = dataset(&dir);
    let out = dir.join("run");
    let e = fails(&args(&ds, &out, Some("cpu,cpu"), &["--grad-accum", "3"]));
    assert!(e.contains("multiple of 2"), "{e}");
    let e = fails(&args(&ds, &out, Some("cuda:0,cuda:0"), &[]));
    assert!(e.contains("listed twice"), "{e}");
    let e = fails(&args(&ds, &out, Some("cpu,cuda:0"), &[]));
    assert!(e.contains("all on GPUs"), "{e}");
    #[cfg(not(feature = "cuda"))]
    {
        let e = fails(&args(&ds, &out, Some("cuda:0,cuda:1"), &[]));
        assert!(e.contains("--features cuda"), "{e}");
    }
}

/// Two GPUs (feature `cuda`): the same properties as on CPU replicas, fp32 and fp16, against
/// `cuda:0` alone.
#[cfg(feature = "cuda")]
#[test]
fn two_gpus_match_one_gpu_and_resume_across_device_counts() {
    if ferrite_core::cuda_memory_info(1).is_err() {
        println!("SKIP two_gpus_match_one_gpu_and_resume_across_device_counts: needs 2 GPUs");
        return;
    }
    let dir = tmp("gpu");
    let ds = dataset(&dir);
    data_parallel_properties("gpu-fp32", &ds, "cuda:0", "cuda:0,cuda:1", &[]);
    data_parallel_properties(
        "gpu-fp16",
        &ds,
        "cuda:0",
        "cuda:0,cuda:1",
        &["--precision", "fp16", "--loss-scale-growth", "3"],
    );
}
