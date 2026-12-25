//! OpenAI's GPT-2 124M loaded into ferrite, against Hugging Face's logits.
//!
//! Needs the 548 MB Hugging Face weights file, which is not in the repository:
//!   https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
//! saved as ferrite-nn/testdata/gpt2/model.safetensors, or anywhere with FERRITE_GPT2_WEIGHTS set.
//! The golden logits come from reference/make_gpt2_logits.py run on the same file
//! (FERRITE_GPT2_GOLDEN overrides its path).
//!
//! Because of the download the test is `#[ignore]`d, so a plain `cargo test` lists it as
//! "ignored" (never as a silent "ok"). Run it explicitly; it then FAILS if the weights are absent:
//!
//!   cargo test -p ferrite-nn --release --test gpt2_weights -- --ignored --nocapture

use std::path::PathBuf;

use ferrite_core::safetensors::SafeTensors;
use ferrite_nn::{Gpt, KvCache, SamplingConfig};

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn path_from(env: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(env).map(PathBuf::from).unwrap_or(default)
}

fn ints(st: &SafeTensors, name: &str) -> Vec<usize> {
    st.values(name)
        .unwrap_or_else(|| panic!("golden lacks {name}"))
        .iter()
        .map(|&x| x as usize)
        .collect()
}

#[test]
#[ignore = "needs the 548 MB GPT-2 weights: run with --ignored (and FERRITE_GPT2_WEIGHTS if not at testdata/gpt2/model.safetensors)"]
fn gpt2_124m_matches_hugging_face() {
    let weights = path_from(
        "FERRITE_GPT2_WEIGHTS",
        manifest().join("testdata/gpt2/model.safetensors"),
    );
    assert!(
        weights.exists(),
        "GPT-2 weights not found at {} (download \
         https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors there, \
         or set FERRITE_GPT2_WEIGHTS)",
        weights.display()
    );
    let golden = path_from(
        "FERRITE_GPT2_GOLDEN",
        manifest().join("../reference/golden/gpt2_124m_logits.safetensors"),
    );
    assert!(
        golden.exists(),
        "weights are present but the golden file {} is not: run \
         `reference/.venv/Scripts/python.exe reference/make_gpt2_logits.py --weights {}` first",
        golden.display(),
        weights.display()
    );
    let g = SafeTensors::load(&golden).unwrap();
    let meta = |k: &str| {
        g.metadata
            .get(k)
            .unwrap_or_else(|| panic!("golden metadata lacks {k}"))
            .clone()
    };
    let atol: f32 = meta("atol").parse().unwrap();
    let rtol: f32 = meta("rtol").parse().unwrap();

    let t0 = std::time::Instant::now();
    let model = Gpt::from_hf_gpt2(&weights).unwrap();
    eprintln!(
        "loaded {} ({} params, {:?}) in {:.1}s",
        weights.display(),
        model.num_params(),
        model.cfg,
        t0.elapsed().as_secs_f32()
    );
    assert_eq!(model.num_params(), 124_439_808);
    let (v, ids) = (model.cfg.vocab_size, ints(&g, "ids"));
    let t = ids.len();

    // the prompt tokenizes identically with ferrite-tok (when the vocab files are present)
    let vocab_dir = manifest().join("../ferrite-tok/testdata/gpt2");
    if vocab_dir.join("vocab.json").exists() {
        let tok = ferrite_tok::Tokenizer::from_gpt2_files(
            vocab_dir.join("vocab.json"),
            vocab_dir.join("merges.txt"),
        )
        .unwrap();
        let ours: Vec<usize> = tok
            .encode_ordinary(&meta("prompt"))
            .into_iter()
            .map(|i| i as usize)
            .collect();
        assert_eq!(
            ours, ids,
            "ferrite-tok vs Hugging Face tokenization of the prompt"
        );
    }

    // full forward (the training path) and the KV-cache path, both against Hugging Face
    let full = ferrite_core::no_grad(|| model.forward(&ids, 1, t).to_vec());
    let mut cache = KvCache::new(&model.cfg);
    let cached = model.forward_cached(&ids, &mut cache);

    let cols = ints(&g, "cols");
    let want_cols = g.values("logits_cols").unwrap();
    let want_last = g.values("logits_last").unwrap();
    for (name, logits) in [("forward", &full), ("kv-cache", &cached)] {
        let mut worst = 0.0f32;
        let mut check = |got: f32, want: f32, what: &str| {
            let err = (got - want).abs();
            worst = worst.max(err);
            assert!(
                err <= atol + rtol * want.abs(),
                "{name} {what}: ferrite {got} vs hugging face {want} (atol {atol}, rtol {rtol})"
            );
        };
        for (r, want_row) in want_cols.chunks(cols.len()).enumerate() {
            for (&col, &w) in cols.iter().zip(want_row) {
                check(
                    logits[r * v + col],
                    w,
                    &format!("position {r}, token {col}"),
                );
            }
        }
        let last = &logits[(t - 1) * v..t * v];
        for (col, (&got, &w)) in last.iter().zip(want_last).enumerate() {
            check(got, w, &format!("last position, token {col}"));
        }
        let argmax = |x: &[f32]| (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
        assert_eq!(argmax(last), argmax(want_last), "{name}: next-token argmax");
        eprintln!(
            "{name}: max |ferrite - hugging face| = {worst:.3e} (allowed {atol:.1e} + {rtol:.0e}·|x|)"
        );
    }

    // greedy continuation through `generate` (KV cache). A step whose top-2 margin is inside the
    // tolerance may legitimately flip; everything before the first difference must agree.
    let want = ints(&g, "greedy");
    let margins = g.values("greedy_margin").unwrap();
    let got = model.generate(&ids, want.len(), 0.0, 1, 0);
    let got = &got[t..];
    // the batched path (with a second, shorter row so the rows are ragged) gives the same tokens
    let batch = model
        .generate_batch(
            &[ids.clone(), ids[..t / 2].to_vec()],
            &SamplingConfig::greedy(want.len()),
        )
        .unwrap();
    assert_eq!(
        batch[0].tokens, got,
        "batched greedy vs single-sequence greedy"
    );
    eprintln!("batched greedy: row 0 identical to single-sequence greedy");
    match got.iter().zip(&want).position(|(a, b)| a != b) {
        None => eprintln!(
            "greedy: all {} tokens identical to Hugging Face",
            want.len()
        ),
        Some(i) => assert!(
            margins[i] <= 2.0 * atol,
            "greedy token {i}: ferrite {} vs hugging face {} with a clear margin {}",
            got[i],
            want[i],
            margins[i]
        ),
    }
}
