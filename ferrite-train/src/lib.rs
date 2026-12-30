//! ferrite-train: train ferrite GPT models on ferrite-data datasets.
//!
//! The `ferrite-train` binary (see `src/main.rs` or `ferrite-train help`) wraps this library:
//!
//! * `train-tokenizer`: train a byte-level BPE vocabulary on a sample of a corpus;
//! * `tokenize`: build token shards + manifest from text ([`ferrite_data::build()`]);
//! * `train`: train / resume a model ([`trainer::train`]), on one device or data-parallel over
//!   several GPUs ([`ddp`]);
//! * `generate`: sample from a checkpoint ([`load_model`]), or from a base + LoRA adapter;
//! * `finetune`: LoRA supervised fine-tuning on prompt/response examples ([`finetune::finetune`]);
//! * `merge`: fold a LoRA adapter into its base and save a plain checkpoint ([`finetune::merge`]).

pub mod config;
pub mod ddp;
pub mod finetune;
pub mod trainer;

use std::path::Path;

use ferrite_nn::{Gpt, SamplingConfig};
use ferrite_tok::Tokenizer;

pub use config::TrainConfig;
pub use trainer::{Summary, accumulate, accumulate_scaled, accumulate_share, train};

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

/// Sampling settings for [`generate_text`] and friends.
#[derive(Clone, Debug)]
pub struct SampleOptions {
    /// Maximum new tokens.
    pub tokens: usize,
    /// `<= 0` is greedy.
    pub temperature: f32,
    /// 0 = no top-k filter.
    pub top_k: usize,
    /// Nucleus sampling threshold in (0, 1]; 1 = off.
    pub top_p: f32,
    /// 1 = off; > 1 discourages repeating tokens already in the sequence.
    pub repetition_penalty: f32,
    pub seed: u64,
    /// Stop after this token (not included in the output). Also the start token for an empty
    /// prompt.
    pub eos: Option<u32>,
    /// More stop token ids (not included in the output).
    pub stop: Vec<u32>,
}

impl SampleOptions {
    /// `tokens` new tokens with the `generate` command's defaults (temperature 0.8, top-k 40, no
    /// top-p, no repetition penalty, seed 0, no stop tokens).
    pub fn new(tokens: usize) -> SampleOptions {
        SampleOptions {
            tokens,
            temperature: 0.8,
            top_k: 40,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
            eos: None,
            stop: Vec::new(),
        }
    }

    /// The model-level settings.
    pub fn sampling_config(&self) -> SamplingConfig {
        SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            max_new_tokens: self.tokens,
            stop_tokens: self
                .eos
                .iter()
                .chain(&self.stop)
                .map(|&t| t as usize)
                .collect(),
            seed: self.seed,
        }
    }
}

/// Encode a prompt; an empty prompt starts from the EOS token (the start of a new document).
/// Returns the ids to feed the model and how many of them are prompt text (0 or all).
fn prompt_ids(
    tok: &Tokenizer,
    prompt: &str,
    eos: Option<u32>,
) -> Result<(Vec<usize>, usize), String> {
    let ids: Vec<usize> = tok
        .encode_ordinary(prompt)
        .into_iter()
        .map(|i| i as usize)
        .collect();
    if ids.is_empty() {
        return match eos {
            Some(e) => Ok((vec![e as usize], 0)),
            None => Err("empty prompt and no EOS token to start from".into()),
        };
    }
    let n = ids.len();
    Ok((ids, n))
}

fn to_u32(ids: &[usize]) -> Vec<u32> {
    ids.iter().map(|&i| i as u32).collect()
}

/// Sample after `prompt` and decode the prompt plus the continuation (stopping at the first EOS
/// or stop token, which is not included). An empty prompt starts from the EOS token.
pub fn generate_text(
    model: &Gpt,
    tok: &Tokenizer,
    prompt: &str,
    o: &SampleOptions,
) -> Result<String, String> {
    generate_text_streaming(model, tok, prompt, o, |_| {})
}

/// [`generate_text`], also calling `on_text` with the text as it is produced: first the prompt,
/// then pieces of the continuation. A piece is emitted as soon as its bytes form complete UTF-8
/// characters (a token can end inside a multi-byte character), so the pieces concatenate to
/// exactly the returned string.
pub fn generate_text_streaming(
    model: &Gpt,
    tok: &Tokenizer,
    prompt: &str,
    o: &SampleOptions,
    mut on_text: impl FnMut(&str),
) -> Result<String, String> {
    let (ids, plen) = prompt_ids(tok, prompt, o.eos)?;
    let mut text = tok
        .decode(&to_u32(&ids[ids.len() - plen..]))
        .map_err(|e| e.to_string())?;
    on_text(&text);
    let mut utf8 = Utf8Stream::default();
    let mut err = None;
    let cfg = o.sampling_config();
    model
        .generate_streaming(&ids, &cfg, |t| {
            if err.is_some() {
                return;
            }
            match tok.decode_bytes(&[t as u32]) {
                Ok(b) => {
                    let piece = utf8.push(&b);
                    on_text(&piece);
                    text.push_str(&piece);
                }
                Err(e) => err = Some(e.to_string()),
            }
        })
        .map_err(|e| e.to_string())?;
    if let Some(e) = err {
        return Err(e);
    }
    let rest = utf8.finish();
    on_text(&rest);
    text.push_str(&rest);
    Ok(text)
}

/// Sample after every prompt together (batched generation on the batched KV cache) and decode
/// each like [`generate_text`]. Prompt `i` samples with seed `seed + i`, so a batch of one is
/// exactly [`generate_text`].
pub fn generate_texts(
    model: &Gpt,
    tok: &Tokenizer,
    prompts: &[String],
    o: &SampleOptions,
) -> Result<Vec<String>, String> {
    let mut rows = Vec::with_capacity(prompts.len());
    for p in prompts {
        rows.push(prompt_ids(tok, p, o.eos)?);
    }
    let ids: Vec<&[usize]> = rows.iter().map(|(ids, _)| ids.as_slice()).collect();
    let outs = model
        .generate_batch(&ids, &o.sampling_config())
        .map_err(|e| e.to_string())?;
    rows.iter()
        .zip(outs)
        .map(|((ids, plen), g)| {
            let mut all = to_u32(&ids[ids.len() - plen..]);
            all.extend(to_u32(&g.tokens));
            tok.decode(&all).map_err(|e| e.to_string())
        })
        .collect()
}

/// Turns a byte stream into UTF-8 text piece by piece, with the same result as
/// `String::from_utf8_lossy` on all the bytes at once: complete characters are released
/// immediately, an incomplete trailing sequence waits for more bytes, and an invalid sequence
/// becomes U+FFFD.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Add bytes; returns the text that is now complete.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    // valid_up_to marks a UTF-8 boundary, so this prefix always converts
                    out.push_str(&String::from_utf8_lossy(&self.pending[..good]));
                    match e.error_len() {
                        // an invalid sequence: replace it and keep going
                        Some(n) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..good + n);
                        }
                        // the bytes end inside a character: wait for the rest
                        None => {
                            self.pending.drain(..good);
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// End of input: whatever is left (an incomplete character) as U+FFFD.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}
