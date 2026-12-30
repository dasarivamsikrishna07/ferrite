//! ferrite-train: train ferrite GPT models on ferrite-data datasets.
//!
//! The `ferrite-train` binary (see `src/main.rs` or `ferrite-train help`) wraps this library:
//!
//! * `train-tokenizer`: train a byte-level BPE vocabulary on a sample of a corpus;
//! * `tokenize`: build token shards + manifest from text ([`ferrite_data::build()`]);
//! * `train`: train / resume a model ([`trainer::train`]), on one device or data-parallel over
//!   several GPUs ([`ddp`]);
//! * `generate`: sample from a checkpoint ([`load_model`]), or from a base + LoRA adapter;
//!   `--draft` decodes speculatively with a small draft model ([`generate_text_speculative_streaming`]);
//! * `finetune`: LoRA supervised fine-tuning on prompt/response examples ([`finetune::finetune`]);
//! * `merge`: fold a LoRA adapter into its base and save a plain checkpoint ([`finetune::merge`]);
//! * `quantize`: weight-only INT8 / INT4 copy of a checkpoint for CPU inference ([`quantize`]);
//!   `generate`, `perplexity` and `bench-decode` take either kind of file
//!   ([`load_inference_model`]).

pub mod config;
pub mod ddp;
pub mod finetune;
pub mod trainer;

use std::collections::BTreeMap;
use std::path::Path;

use ferrite_nn::quant::{QuantGpt, QuantSpec};
use ferrite_nn::{Config, Decoder, Gpt, SamplingConfig, SpecStats, generation, speculative};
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
///
/// Refuses a quantized file ([`quantize`]): training, fine-tuning and merging need the f32
/// weights; [`load_inference_model`] reads both kinds.
pub fn load_model(path: &str, tokenizer: Option<&str>) -> Result<(Gpt, Tokenizer), String> {
    let (model, meta) = load_checkpoint_weights(path)?;
    let tok = checkpoint_tokenizer(&meta, path, tokenizer)?;
    Ok((model, tok))
}

/// The f32 model of a ferrite-train checkpoint plus the file's metadata, without a tokenizer.
pub fn load_checkpoint_weights(path: &str) -> Result<(Gpt, BTreeMap<String, String>), String> {
    use trainer::meta;
    let header =
        ferrite_core::safetensors::load_metadata(path).map_err(|e| format!("{path}: {e}"))?;
    if QuantGpt::is_quantized_file(&header) {
        return Err(format!(
            "{path} is a quantized model; this needs the f32 checkpoint it was made from              (quantized files are for generate, perplexity and bench-decode)"
        ));
    }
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
    let model = Gpt::new(mcfg, 0);
    model
        .load_weights_from(&st, path)
        .map_err(|e| format!("{path}: {e}"))?;
    Ok((model, st.metadata))
}

/// The tokenizer for a file written by ferrite-train (a checkpoint, or a quantized copy of one):
/// `tokenizer` if given, otherwise the recorded dataset's `tokenizer.json`; its hash must match
/// the recorded one.
fn checkpoint_tokenizer(
    meta: &BTreeMap<String, String>,
    path: &str,
    tokenizer: Option<&str>,
) -> Result<Tokenizer, String> {
    use trainer::meta as m;
    let get = |k: &str| {
        meta.get(k)
            .cloned()
            .ok_or_else(|| format!("{path} has no {k} metadata (not written by ferrite-train?)"))
    };
    let tok_path = match tokenizer {
        Some(t) => t.to_string(),
        None => Path::new(&get(m::DATA_DIR)?)
            .join(ferrite_data::TOKENIZER_FILE)
            .to_string_lossy()
            .into_owned(),
    };
    let tok = load_tokenizer(&tok_path)?;
    let want = get(m::TOKENIZER)?;
    let have = ferrite_data::tokenizer_sha256(&tok);
    if want != have {
        return Err(format!(
            "{tok_path} is not the tokenizer this model was trained with (sha256 {have}, the \
             checkpoint expects {want})"
        ));
    }
    Ok(tok)
}

/// A model loaded for inference: the f32 [`Gpt`] or a weight-quantized [`QuantGpt`].
pub enum InferenceModel {
    F32(Gpt),
    Quant(QuantGpt),
}

impl InferenceModel {
    /// The model as the generation API's [`Decoder`].
    pub fn decoder(&self) -> &dyn Decoder {
        match self {
            InferenceModel::F32(m) => m,
            InferenceModel::Quant(m) => m,
        }
    }

    pub fn config(&self) -> &Config {
        self.decoder().config()
    }

    /// Parameters of the (original) model.
    pub fn num_params(&self) -> usize {
        match self {
            InferenceModel::F32(m) => m.num_params(),
            InferenceModel::Quant(m) => m.num_params(),
        }
    }

    /// `f32`, or e.g. `INT4 g32, head INT8 (kernel avx2-fma)`.
    pub fn describe_weights(&self) -> String {
        match self {
            InferenceModel::F32(_) => "f32".to_string(),
            InferenceModel::Quant(m) => format!(
                "{} (kernel {})",
                m.spec().describe(),
                ferrite_core::kernels::qmatmul_path()
            ),
        }
    }
}

/// Where a model for inference comes from.
#[derive(Clone, Copy, Debug)]
pub enum ModelSource<'a> {
    /// A ferrite-train checkpoint or a quantized file ([`quantize`]); the kind is read from the
    /// file's metadata.
    File(&'a str),
    /// OpenAI GPT-2 weights in Hugging Face's `model.safetensors` ([`Gpt::from_hf_gpt2`]).
    HfGpt2(&'a str),
}

/// Load the weights only (no tokenizer). A quantized file loads as [`InferenceModel::Quant`]
/// and is never converted; an f32 file as [`InferenceModel::F32`].
pub fn load_inference_weights(
    src: ModelSource,
) -> Result<(InferenceModel, BTreeMap<String, String>), String> {
    match src {
        ModelSource::HfGpt2(p) => {
            let m = Gpt::from_hf_gpt2(p).map_err(|e| format!("{p}: {e}"))?;
            Ok((InferenceModel::F32(m), BTreeMap::new()))
        }
        ModelSource::File(p) => {
            let header =
                ferrite_core::safetensors::load_metadata(p).map_err(|e| format!("{p}: {e}"))?;
            if QuantGpt::is_quantized_file(&header) {
                let m = QuantGpt::load(p).map_err(|e| e.to_string())?;
                Ok((InferenceModel::Quant(m), header))
            } else {
                let (m, meta) = load_checkpoint_weights(p)?;
                Ok((InferenceModel::F32(m), meta))
            }
        }
    }
}

/// [`load_inference_weights`] plus the tokenizer. For files written by ferrite-train (and
/// quantized copies of them) the tokenizer's hash is checked as in [`load_model`]; GPT-2 weights,
/// and quantized copies of them, record no tokenizer, so `tokenizer` is required.
pub fn load_inference_model(
    src: ModelSource,
    tokenizer: Option<&str>,
) -> Result<(InferenceModel, Tokenizer), String> {
    let (model, meta) = load_inference_weights(src)?;
    let path = match src {
        ModelSource::File(p) | ModelSource::HfGpt2(p) => p,
    };
    let tok = if meta.contains_key(trainer::meta::TOKENIZER) {
        checkpoint_tokenizer(&meta, path, tokenizer)?
    } else {
        let t = tokenizer.ok_or_else(|| {
            format!("{path} records no tokenizer (GPT-2 weights?); pass --tokenizer")
        })?;
        load_tokenizer(t)?
    };
    Ok((model, tok))
}

/// Metadata keys a quantized copy keeps from its ferrite-train checkpoint (model shape and
/// tokenizer, so `generate` can check the tokenizer as for the checkpoint).
const KEPT_META: &[&str] = &[
    trainer::meta::MODEL,
    trainer::meta::VOCAB,
    trainer::meta::DATASET,
    trainer::meta::DATA_DIR,
    trainer::meta::TOKENIZER,
    trainer::meta::STEP,
    trainer::meta::BEST_VAL,
];

/// What [`quantize`] did.
pub struct QuantizeReport {
    pub model: QuantGpt,
    /// Bytes of the written file.
    pub file_bytes: u64,
    /// Bytes the same tensors take in f32 (`4 · params`).
    pub f32_bytes: u64,
}

/// Quantize a ferrite-train checkpoint (or GPT-2 weights) and write the quantized file
/// (format: [`ferrite_nn::quant`]). The checkpoint's model and tokenizer metadata are kept, and
/// `source` records where the weights came from.
pub fn quantize(src: ModelSource, spec: QuantSpec, out: &str) -> Result<QuantizeReport, String> {
    let (gpt, meta, source) = match src {
        ModelSource::File(p) => {
            let (g, m) = load_checkpoint_weights(p)?;
            (g, m, format!("ferrite-train checkpoint {p}"))
        }
        ModelSource::HfGpt2(p) => (
            Gpt::from_hf_gpt2(p).map_err(|e| format!("{p}: {e}"))?,
            BTreeMap::new(),
            format!("Hugging Face GPT-2 weights {p}"),
        ),
    };
    let q = QuantGpt::quantize(&gpt, spec).map_err(|e| format!("quantizing: {e}"))?;
    let mut extra: Vec<(&str, &str)> = KEPT_META
        .iter()
        .filter_map(|k| meta.get(*k).map(|v| (*k, v.as_str())))
        .collect();
    extra.push(("source", source.as_str()));
    q.save(out, &extra).map_err(|e| format!("{out}: {e}"))?;
    let file_bytes = std::fs::metadata(out)
        .map_err(|e| format!("{out}: {e}"))?
        .len();
    Ok(QuantizeReport {
        f32_bytes: 4 * gpt.num_params() as u64,
        model: q,
        file_bytes,
    })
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
    model: &dyn Decoder,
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
    model: &dyn Decoder,
    tok: &Tokenizer,
    prompt: &str,
    o: &SampleOptions,
    on_text: impl FnMut(&str),
) -> Result<String, String> {
    let (text, ()) = stream_text(tok, prompt, o, on_text, |ids, cfg, on_token| {
        generation::generate_streaming(model, ids, cfg, on_token)
            .map(|_| ())
            .map_err(|e| e.to_string())
    })?;
    Ok(text)
}

/// [`generate_text_streaming`] with speculative decoding ([`ferrite_nn::speculative`]): `draft`
/// proposes `k` tokens per round and `target` verifies them in one pass. The text has the
/// target's distribution (greedy: exactly the target's greedy text). Also returns the counters
/// (acceptance rate etc.). Load the draft with [`load_draft`] to check it shares the tokenizer.
pub fn generate_text_speculative_streaming(
    target: &dyn Decoder,
    draft: &dyn Decoder,
    k: usize,
    tok: &Tokenizer,
    prompt: &str,
    o: &SampleOptions,
    on_text: impl FnMut(&str),
) -> Result<(String, SpecStats), String> {
    stream_text(tok, prompt, o, on_text, |ids, cfg, on_token| {
        speculative::generate_streaming(target, draft, ids, cfg, k, on_token)
            .map(|(_, stats)| stats)
            .map_err(|e| e.to_string())
    })
}

/// The text side of streaming generation: encode `prompt`, call `on_text` with it, let `run`
/// generate (it calls its `on_token` argument with every new token), and turn the tokens into
/// text pieces as they arrive (see [`generate_text_streaming`]).
fn stream_text<R>(
    tok: &Tokenizer,
    prompt: &str,
    o: &SampleOptions,
    mut on_text: impl FnMut(&str),
    run: impl FnOnce(&[usize], &SamplingConfig, &mut dyn FnMut(usize)) -> Result<R, String>,
) -> Result<(String, R), String> {
    let (ids, plen) = prompt_ids(tok, prompt, o.eos)?;
    let mut text = tok
        .decode(&to_u32(&ids[ids.len() - plen..]))
        .map_err(|e| e.to_string())?;
    on_text(&text);
    let mut utf8 = Utf8Stream::default();
    let mut err = None;
    let cfg = o.sampling_config();
    let r = run(&ids, &cfg, &mut |t| {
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
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    let rest = utf8.finish();
    on_text(&rest);
    text.push_str(&rest);
    Ok((text, r))
}

/// Load a speculative-decoding draft (an f32 checkpoint or a quantized file) for a target that
/// uses tokenizer `tok` and has `target_vocab` tokens. A file written by ferrite-train records its
/// tokenizer's hash, which must equal `tok`'s; files without one (GPT-2 weights) are checked
/// by vocabulary size only. The vocabulary sizes must match either way.
pub fn load_draft(
    src: ModelSource,
    tok: &Tokenizer,
    target_vocab: usize,
) -> Result<InferenceModel, String> {
    let (model, meta) = load_inference_weights(src)?;
    let path = match src {
        ModelSource::File(p) | ModelSource::HfGpt2(p) => p,
    };
    if let Some(want) = meta.get(trainer::meta::TOKENIZER) {
        let have = ferrite_data::tokenizer_sha256(tok);
        if *want != have {
            return Err(format!(
                "draft {path} was trained with tokenizer sha256 {want}, the target's tokenizer is \
                 {have}; speculative decoding needs the same tokenizer"
            ));
        }
    }
    let dv = model.config().vocab_size;
    if dv != target_vocab {
        return Err(format!(
            "draft {path} has a vocabulary of {dv} tokens, the target {target_vocab}; speculative \
             decoding needs the same vocabulary"
        ));
    }
    Ok(model)
}

/// Sample after every prompt together (batched generation on the batched KV cache) and decode
/// each like [`generate_text`]. Prompt `i` samples with seed `seed + i`, so a batch of one is
/// exactly [`generate_text`].
pub fn generate_texts(
    model: &dyn Decoder,
    tok: &Tokenizer,
    prompts: &[String],
    o: &SampleOptions,
) -> Result<Vec<String>, String> {
    let mut rows = Vec::with_capacity(prompts.len());
    for p in prompts {
        rows.push(prompt_ids(tok, p, o.eos)?);
    }
    let ids: Vec<&[usize]> = rows.iter().map(|(ids, _)| ids.as_slice()).collect();
    let outs =
        generation::generate_batch(model, &ids, &o.sampling_config()).map_err(|e| e.to_string())?;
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
