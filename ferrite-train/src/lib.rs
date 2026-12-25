//! ferrite-train: train ferrite GPT models on ferrite-data datasets.
//!
//! The `ferrite-train` binary (see `src/main.rs` or `ferrite-train help`) wraps this library:
//!
//! * `train-tokenizer`: train a byte-level BPE vocabulary on a sample of a corpus;
//! * `tokenize`: build token shards + manifest from text ([`ferrite_data::build()`]);
//! * `train`: train / resume a model ([`trainer::train`]);
//! * `generate`: sample from a checkpoint ([`load_model`]), or from a base + LoRA adapter;
//! * `finetune`: LoRA supervised fine-tuning on prompt/response examples ([`finetune::finetune`]);
//! * `merge`: fold a LoRA adapter into its base and save a plain checkpoint ([`finetune::merge`]).

pub mod config;
pub mod finetune;
pub mod trainer;

use std::path::Path;

use ferrite_nn::Gpt;
use ferrite_tok::Tokenizer;

pub use config::TrainConfig;
pub use trainer::{Summary, accumulate, train};

/// Load a tokenizer: a directory holding GPT-2's `vocab.json` + `merges.txt`, or a ferrite-tok
/// JSON file.
pub fn load_tokenizer(path: &str) -> Result<Tokenizer, String> {
    let p = Path::new(path);
    if p.is_dir() {
        let (v, m) = (p.join("vocab.json"), p.join("merges.txt"));
        if !v.exists() || !m.exists() {
            return Err(format!(
                "{path} is a directory without vocab.json + merges.txt (a GPT-2 tokenizer)"
            ));
        }
        Tokenizer::from_gpt2_files(&v, &m).map_err(|e| format!("{path}: {e}"))
    } else {
        Tokenizer::load(p).map_err(|e| format!("{path}: {e}"))
    }
}

/// Rebuild the model stored in a `ckpt.safetensors` / `best.safetensors` written by
/// [`trainer::train`] and load its weights. The tokenizer is `tokenizer` if given, otherwise the
/// dataset's `tokenizer.json` recorded in the file; either way its hash must match the one the
/// model was trained with.
pub fn load_model(path: &str, tokenizer: Option<&str>) -> Result<(Gpt, Tokenizer), String> {
    use trainer::meta;
    let st =
        ferrite_core::safetensors::SafeTensors::load(path).map_err(|e| format!("{path}: {e}"))?;
    let get = |k: &str| {
        st.metadata
            .get(k)
            .cloned()
            .ok_or_else(|| format!("{path} has no {k} metadata (not written by ferrite-train?)"))
    };
    let mut cfg = TrainConfig::default();
    cfg.apply_file_text(&get(meta::MODEL)?, path)?;
    let vocab: usize = get(meta::VOCAB)?
        .parse()
        .map_err(|_| format!("{path}: bad {} metadata", meta::VOCAB))?;
    let mcfg = cfg.model_config(vocab)?;
    let tok_path = match tokenizer {
        Some(t) => t.to_string(),
        None => Path::new(&get(meta::DATA_DIR)?)
            .join(ferrite_data::TOKENIZER_FILE)
            .to_string_lossy()
            .into_owned(),
    };
    let tok = load_tokenizer(&tok_path)?;
    let want = get(meta::TOKENIZER)?;
    let have = ferrite_data::tokenizer_sha256(&tok);
    if want != have {
        return Err(format!(
            "{tok_path} is not the tokenizer this model was trained with (sha256 {have}, the \
             checkpoint expects {want})"
        ));
    }
    let model = Gpt::new(mcfg, 0);
    model
        .load_weights_from(&st, path)
        .map_err(|e| format!("{path}: {e}"))?;
    Ok((model, tok))
}

/// Sampling settings for [`generate_text`].
#[derive(Clone, Copy, Debug)]
pub struct SampleOptions {
    pub tokens: usize,
    /// `<= 0` is greedy.
    pub temperature: f32,
    /// 0 = no top-k filter.
    pub top_k: usize,
    pub seed: u64,
    /// Stop after this token (not included in the output).
    pub eos: Option<u32>,
}

/// Sample after `prompt` and decode the prompt plus the continuation (up to the first EOS).
/// An empty prompt starts from the EOS token (the start of a new document).
pub fn generate_text(
    model: &Gpt,
    tok: &Tokenizer,
    prompt: &str,
    o: SampleOptions,
) -> Result<String, String> {
    let mut ids: Vec<usize> = tok
        .encode_ordinary(prompt)
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let plen = ids.len();
    if ids.is_empty() {
        match o.eos {
            Some(e) => ids.push(e as usize),
            None => return Err("empty prompt and no EOS token to start from".into()),
        }
    }
    let start = ids.len();
    let out = model.generate(&ids, o.tokens, o.temperature, o.top_k, o.seed);
    let mut new: Vec<u32> = out[start..].iter().map(|&i| i as u32).collect();
    if let Some(e) = o.eos
        && let Some(p) = new.iter().position(|&i| i == e)
    {
        new.truncate(p);
    }
    // the prompt (empty when generation started from EOS), then the new tokens
    let mut all: Vec<u32> = out[start - plen..start].iter().map(|&i| i as u32).collect();
    all.extend(new);
    tok.decode(&all).map_err(|e| e.to_string())
}
