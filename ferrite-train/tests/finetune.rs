//! `ferrite-train finetune` / `merge` / `generate --adapter` end to end: a tiny base model is
//! pre-trained through the CLI, then LoRA-fine-tuned on prompt/response JSON lines. Checks that
//! the loss falls, a killed run resumes bit-identically, only adapters are written, merging gives
//! the same model, and bad input is a clear error.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ferrite_core::no_grad;
use ferrite_nn::lora::is_lora_param;
use ferrite_train::finetune::{load_finetuned, parse_examples, tokenize_examples};
use ferrite_train::load_model;

const EOT: &str = "<|endoftext|>";
const BIN: &str = env!("CARGO_BIN_EXE_ferrite-train");

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrite-ft-test-{name}-{}", std::process::id()));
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

fn fails(args: &[&str]) -> String {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(1), "ferrite-train {args:?}: {err}");
    assert!(err.starts_with("error: "), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    err
}

const WORDS: [&str; 8] = ["cat", "dog", "Lily", "Tom", "sat", "ran", "mat", "happy"];

/// Corpus, tokenizer, dataset and a briefly pre-trained base model. Returns the base checkpoint.
fn base_model(dir: &Path) -> PathBuf {
    let mut s = 7u64;
    let mut text = String::new();
    for i in 0..200 {
        text.push_str(&format!("Once upon a time {i}"));
        for _ in 0..(8 + i % 9) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            text.push(' ');
            text.push_str(WORDS[(s % WORDS.len() as u64) as usize]);
        }
        text.push_str(".\n");
        text.push_str(EOT);
        text.push('\n');
    }
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, &text).unwrap();
    let tok = dir.join("tok.json");
    let (c, t) = (corpus.to_str().unwrap(), tok.to_str().unwrap());
    ok(&[
        "train-tokenizer",
        "--input",
        c,
        "--vocab-size",
        "400",
        "--out",
        t,
    ]);
    let ds = dir.join("ds");
    let d = ds.to_str().unwrap();
    ok(&[
        "tokenize",
        "--tokenizer",
        t,
        "--input",
        c,
        "--val-every",
        "10",
        "--out",
        d,
    ]);
    let run_dir = dir.join("pre");
    let r = run_dir.to_str().unwrap();
    ok(&[
        "train",
        "--data",
        d,
        "--out",
        r,
        "--n-layer",
        "2",
        "--n-head",
        "4",
        "--n-embd",
        "32",
        "--ctx-len",
        "64",
        "--batch-size",
        "8",
        "--steps",
        "40",
        "--lr",
        "1e-2",
        "--warmup",
        "4",
        "--eval-interval",
        "20",
        "--eval-iters",
        "1",
        "--ckpt-interval",
        "40",
        "--sample-tokens",
        "0",
        "--threads",
        "2",
    ]);
    run_dir.join("best.safetensors")
}

/// Prompt "<name> saw a <animal>" -> response that depends on the animal.
fn examples(path: &Path, n: usize, offset: usize) {
    let mut lines = String::new();
    for i in 0..n {
        let k = i + offset;
        let (who, animal) = (["Lily", "Tom"][k % 2], ["cat", "dog"][(k / 2) % 2]);
        let resp = if animal == "cat" {
            " the cat sat on the mat."
        } else {
            " the dog ran to Tom."
        };
        lines.push_str(&format!(
            "{{\"prompt\": \"{who} saw a {animal} {k}. Then\", \"response\": \"{resp}\"}}\n"
        ));
    }
    fs::write(path, lines).unwrap();
}

fn ft_args<'a>(base: &'a str, train: &'a str, val: &'a str, out: &'a str) -> Vec<&'a str> {
    vec![
        "finetune",
        "--base",
        base,
        "--sft-data",
        train,
        "--sft-val",
        val,
        "--out",
        out,
        "--ctx-len",
        "48",
        "--lora-rank",
        "4",
        "--lora-alpha",
        "8",
        "--lora-dropout",
        "0.1",
        "--lora-targets",
        "all",
        "--lr",
        "1e-2",
        "--min-lr",
        "1e-3",
        "--warmup",
        "2",
        "--weight-decay",
        "0",
        "--batch-size",
        "4",
        "--grad-accum",
        "2",
        "--steps",
        "16",
        "--eval-interval",
        "4",
        "--eval-iters",
        "4",
        "--ckpt-interval",
        "4",
        "--log-interval",
        "2",
        "--sample-tokens",
        "6",
        "--threads",
        "2",
    ]
}

fn deterministic_log(dir: &Path) -> Vec<String> {
    fs::read_to_string(dir.join("log.csv"))
        .unwrap()
        .lines()
        .map(|l| l.split(',').take(5).collect::<Vec<_>>().join(","))
        .collect()
}

fn val_losses(dir: &Path) -> Vec<f32> {
    fs::read_to_string(dir.join("log.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .filter_map(|l| l.split(',').nth(3).and_then(|v| v.parse().ok()))
        .collect()
}

#[test]
fn finetune_lowers_loss_resumes_bit_identically_and_merges() {
    let dir = tmp("e2e");
    let base = base_model(&dir);
    let base_s = base.to_str().unwrap();
    let (train, val) = (dir.join("train.jsonl"), dir.join("val.jsonl"));
    examples(&train, 48, 0);
    examples(&val, 8, 1000);
    let (tr, va) = (train.to_str().unwrap(), val.to_str().unwrap());
    let full = dir.join("full");
    let cut = dir.join("cut");
    let (full_s, cut_s) = (full.to_str().unwrap(), cut.to_str().unwrap());

    let out = ok(&ft_args(base_s, tr, va, full_s));
    assert!(out.contains("fine-tuning"), "{out}");
    let v = val_losses(&full);
    eprintln!("finetune validation losses (steps 0, 4, 8, 12, 16): {v:?}");
    assert_eq!(v.len(), 5, "val at 0, 4, 8, 12, 16: {v:?}");
    assert!(
        v[4] < 0.8 * v[0],
        "LoRA SFT should lower the validation loss clearly: {v:?}"
    );

    // killed after step 6 (last checkpoint at 4), resumed
    let mut a = ft_args(base_s, tr, va, cut_s);
    a.extend(["--stop-after", "6"]);
    assert!(ok(&a).contains("stopping as if killed"));
    let out = ok(&ft_args(base_s, tr, va, cut_s));
    assert!(
        out.contains("resumed from") && out.contains("at step 4"),
        "{out}"
    );
    for f in ["adapter.safetensors", "best_adapter.safetensors"] {
        assert!(
            fs::read(full.join(f)).unwrap() == fs::read(cut.join(f)).unwrap(),
            "{f} differs between the uninterrupted and the resumed run"
        );
    }
    assert_eq!(deterministic_log(&full), deterministic_log(&cut));
    assert_eq!(
        fs::read_to_string(full.join("samples.txt")).unwrap(),
        fs::read_to_string(cut.join("samples.txt")).unwrap()
    );
    // a changed setting is refused
    let mut a = ft_args(base_s, tr, va, cut_s);
    a.extend(["--steps", "20"]);
    assert!(fails(&a).contains("different fine-tuning settings"));

    // the adapter files hold only adapters (+ AdamW moments in the resumable one)
    let st =
        ferrite_core::safetensors::SafeTensors::load(full.join("adapter.safetensors")).unwrap();
    assert!(st.tensors.keys().all(|k| is_lora_param(k)));
    assert!(st.tensors.keys().any(|k| k.starts_with("opt.m.")));
    let best = full.join("best_adapter.safetensors");
    let st = ferrite_core::safetensors::SafeTensors::load(&best).unwrap();
    assert!(st.tensors.keys().all(|k| !k.starts_with("opt.")));
    let (base_model, _) = load_model(base_s, None).unwrap();
    let base_bytes = fs::metadata(&base).unwrap().len();
    let adapter_bytes = fs::metadata(&best).unwrap().len();
    assert!(
        adapter_bytes * 2 < base_bytes,
        "{adapter_bytes} vs {base_bytes}"
    );

    // generate from the run directory (base + best adapter) and via --adapter
    let g1 = ok(&[
        "generate",
        "--run",
        full_s,
        "--prompt",
        "Lily saw a cat 7. Then",
        "--tokens",
        "8",
        "--temperature",
        "0",
    ]);
    let best_s = best.to_str().unwrap();
    let g2 = ok(&[
        "generate",
        "--adapter",
        best_s,
        "--prompt",
        "Lily saw a cat 7. Then",
        "--tokens",
        "8",
        "--temperature",
        "0",
    ]);
    assert_eq!(g1, g2);
    let g0 = ok(&[
        "generate",
        "--ckpt",
        base_s,
        "--prompt",
        "Lily saw a cat 7. Then",
        "--tokens",
        "8",
        "--temperature",
        "0",
    ]);
    assert!(g0.starts_with("Lily saw a cat 7. Then"), "{g0}");

    // merge: a plain checkpoint whose logits match base + adapter
    let merged = dir.join("merged.safetensors");
    let merged_s = merged.to_str().unwrap();
    let out = ok(&["merge", "--adapter", best_s, "--out", merged_s]);
    assert!(out.contains("saved"), "{out}");
    let (m, tok) = load_model(merged_s, None).unwrap();
    let ft = load_finetuned(best_s, None, None).unwrap();
    assert!(ft.model.has_lora() && !m.has_lora());
    assert_eq!(m.num_params(), base_model.num_params());
    let ids: Vec<usize> = tok
        .encode_ordinary("Tom saw a dog 3. Then the dog")
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let (a, b) = no_grad(|| {
        (
            m.forward(&ids, 1, ids.len()).to_vec(),
            ft.model.forward(&ids, 1, ids.len()).to_vec(),
        )
    });
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "merged vs adapter logits differ by {worst}");
    let base_logits = no_grad(|| base_model.forward(&ids, 1, ids.len()).to_vec());
    assert_ne!(base_logits, b, "the adapter changed the model");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn finetune_errors_are_messages() {
    let dir = tmp("errors");
    let base = base_model(&dir);
    let base_s = base.to_str().unwrap();
    let out = dir.join("o");
    let out_s = out.to_str().unwrap();
    let bad = dir.join("bad.jsonl");
    fs::write(
        &bad,
        "{\"prompt\": \"a\", \"response\": \"b\"}\n{\"prompt\": 3}\n",
    )
    .unwrap();
    let e = fails(&[
        "finetune",
        "--base",
        base_s,
        "--sft-data",
        bad.to_str().unwrap(),
        "--out",
        out_s,
        "--ctx-len",
        "48",
    ]);
    assert!(e.contains("bad.jsonl:2"), "{e}");
    let good = dir.join("good.jsonl");
    examples(&good, 4, 0);
    let g = good.to_str().unwrap();
    let e = fails(&["finetune", "--sft-data", g, "--out", out_s]);
    assert!(e.contains("base"), "{e}");
    let e = fails(&[
        "finetune",
        "--base",
        base_s,
        "--sft-data",
        g,
        "--out",
        out_s,
        "--ctx-len",
        "128",
    ]);
    assert!(e.contains("context"), "{e}");
    let e = fails(&[
        "finetune",
        "--base",
        base_s,
        "--sft-data",
        g,
        "--out",
        out_s,
        "--lora-targets",
        "gate",
        "--ctx-len",
        "48",
    ]);
    assert!(e.contains("GELU"), "{e}");
    let e = fails(&[
        "finetune",
        "--base",
        base_s,
        "--sft-data",
        g,
        "--out",
        out_s,
        "--ctx-len",
        "2",
    ]);
    assert!(e.contains("no example has a response token"), "{e}");
    // a non-ferrite file without a tokenizer
    let e = fails(&["finetune", "--base", g, "--sft-data", g, "--out", out_s]);
    assert!(e.contains("good.jsonl"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn examples_parse_and_mask() {
    let ex = parse_examples(
        "\n{\"prompt\": \"Once upon\", \"response\": \" a time\", \"id\": 1}\n\n",
        "x",
    )
    .unwrap();
    assert_eq!(ex.len(), 1);
    assert!(parse_examples("", "x").is_err());
    assert!(
        parse_examples("{\"prompt\": \"a\"}", "x")
            .unwrap_err()
            .contains("response")
    );
    let tok = ferrite_tok::Tokenizer::from_gpt2_files(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../ferrite-tok/testdata/gpt2/vocab.json"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../ferrite-tok/testdata/gpt2/merges.txt"),
    )
    .unwrap();
    let (rows, dropped) = tokenize_examples(&tok, &ex, 8);
    assert_eq!(dropped, 0);
    let p = tok.encode_ordinary("Once upon").len();
    let r = tok.encode_ordinary(" a time").len();
    // targets: response tokens + <|endoftext|>, the rest ignored
    assert_eq!(rows[0].supervised(), r + 1);
    assert!(
        rows[0].targets[..p - 1]
            .iter()
            .all(|&t| t == ferrite_nn::IGNORE_INDEX)
    );
    let eos = tok.special_token_id(EOT).unwrap() as usize;
    assert_eq!(rows[0].targets[p + r - 1], eos);
}
