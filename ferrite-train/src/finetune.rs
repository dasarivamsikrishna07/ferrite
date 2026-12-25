//! `ferrite-train finetune`: LoRA supervised fine-tuning of a trained model on prompt/response
//! examples, with response-only loss, resumable adapter checkpoints, and merging.
//!
//! # Data
//!
//! JSON lines, one example per line: `{"prompt": "...", "response": "..."}` (other fields are
//! ignored; blank lines are skipped). Each example becomes one row of `ctx_len` tokens:
//! `prompt ++ response ++ <|endoftext|>` (the end-of-text token only if the tokenizer has one),
//! cut to `ctx_len + 1` tokens, with prompt and padding targets masked out of the loss
//! ([`ferrite_nn::sft`]). Text is encoded with `encode_ordinary`, so special-token text in an
//! example is ordinary text. Examples with no response token left after the cut are dropped (and
//! counted in the console output); if none is left the command fails.
//!
//! # Training
//!
//! The base model (`base`) is either a `ckpt.safetensors` / `best.safetensors` written by
//! `ferrite-train train` (model shape and tokenizer come from its metadata) or a Hugging Face
//! GPT-2 `model.safetensors` (then `tokenizer` must name the GPT-2 tokenizer). Adapters are added
//! with [`Gpt::add_lora`] (base weights frozen) and only they are given to AdamW. Each optimizer
//! step trains `grad_accum` micro-batches of `batch_size` rows drawn with replacement: row `k` of
//! step `s` is example `splitmix64(data_seed ⊕ splitmix64(s · rows_per_step + k)) mod n`, a pure
//! function of the step, and the adapters' dropout masks are reseeded from the step too, so a
//! killed run resumes bit-identically. Each micro-batch's loss is the mean over its response
//! tokens; the step's loss is the mean of the micro-batch losses. Validation (`sft_val`, or the
//! training examples if empty) is the token-weighted mean over at most `eval_iters` batches.
//!
//! `device = cuda` puts the base model and the adapters on the GPU after the adapters are added
//! (the frozen base included), keeps the adapters' AdamW state there, and writes adapter files
//! from host copies, as `train` does; samples are generated on the CPU.
//!
//! # Run directory
//!
//! | file                       | contents                                                          |
//! |----------------------------|-------------------------------------------------------------------|
//! | `adapter.safetensors`      | latest adapters + their AdamW state + run identity (resume point) |
//! | `best_adapter.safetensors` | adapters with the lowest validation loss (no optimizer state)    |
//! | `log.csv`                  | the same columns as `train` (tokens/s counts every row token)    |
//! | `samples.txt`              | greedy completion of the first validation prompt at checkpoints |
//! | `run.txt`                  | the resolved config, parameter counts, adapted layers            |
//!
//! Adapter files record the base path; `ferrite-train generate --run DIR` loads the base and the
//! best adapter, and `ferrite-train merge` writes a plain merged checkpoint.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ferrite_core::{Tensor, no_grad, safetensors::SafeTensors};
use ferrite_data::sampler::splitmix64;
use ferrite_nn::lora;
use ferrite_nn::sft::{self, SftRow, sft_row};
use ferrite_nn::{AdamW, Config, Gpt, IGNORE_INDEX, Module, clip_grad_norm, cosine_lr};
use ferrite_tok::Tokenizer;

use crate::config::TrainConfig;
use crate::trainer::{LOG_HEADER, Summary, meta, on_cpu, place};
use crate::{load_model, load_tokenizer};

/// Metadata keys of adapter files written by `finetune`.
pub mod sft_meta {
    pub const TRAJECTORY: &str = "ferrite_sft.trajectory";
    pub const BASE: &str = "ferrite_sft.base";
    pub const TOKENIZER_PATH: &str = "ferrite_sft.tokenizer";
    pub const DATA: &str = "ferrite_sft.data_sha256";
    pub const STEP: &str = "ferrite_sft.step";
    pub const BEST_VAL: &str = "ferrite_sft.best_val";
    pub const SKIPPED: &str = "ferrite_sft.skipped_steps";
    pub const WINDOW: &str = "ferrite_sft.log_window";
    pub const VAL_LOSS: &str = "ferrite_sft.val_loss";
}

/// Keys that change a fine-tuning trajectory: an adapter checkpoint only resumes under the same
/// values (plus the same base model and the same example files).
pub const FINETUNE_TRAJECTORY_KEYS: &[&str] = &[
    "ctx_len",
    "lr",
    "min_lr",
    "warmup",
    "weight_decay",
    "clip",
    "batch_size",
    "grad_accum",
    "steps",
    "seed",
    "data_seed",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "lora_rslora",
    "lora_targets",
    "debug_nan_at",
];

fn err<E: std::fmt::Display>(ctx: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{ctx}: {e}")
}

fn join_u64(v: &[u64]) -> String {
    v.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
}

/// One prompt/response pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    pub prompt: String,
    pub response: String,
}

/// Parse JSON-lines examples (see the [module docs](self)); `source` names the input in errors.
pub fn parse_examples(text: &str, source: &str) -> Result<Vec<Example>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("{source}:{}: {e}", i + 1))?;
        let field = |k: &str| -> Result<String, String> {
            v.get(k)
                .and_then(|x| x.as_str())
                .map(str::to_string)
                .ok_or_else(|| format!("{source}:{}: expected a string field {k:?}", i + 1))
        };
        out.push(Example {
            prompt: field("prompt")?,
            response: field("response")?,
        });
    }
    if out.is_empty() {
        return Err(format!("{source}: no examples"));
    }
    Ok(out)
}

/// Tokenize examples into rows of length `t`. Returns the rows and how many examples were
/// dropped because no response token fit.
pub fn tokenize_examples(tok: &Tokenizer, examples: &[Example], t: usize) -> (Vec<SftRow>, usize) {
    let eos = tok
        .special_token_id(ferrite_tok::io::GPT2_ENDOFTEXT)
        .map(|e| e as usize);
    let pad = eos.unwrap_or(0);
    let mut rows = Vec::with_capacity(examples.len());
    let mut dropped = 0;
    for e in examples {
        let ids = |s: &str| -> Vec<usize> {
            tok.encode_ordinary(s)
                .into_iter()
                .map(|i| i as usize)
                .collect()
        };
        match sft_row(&ids(&e.prompt), &ids(&e.response), eos, t, pad) {
            Some(r) => rows.push(r),
            None => dropped += 1,
        }
    }
    (rows, dropped)
}

/// What the base model is, for the metadata of adapter and merged files.
pub struct Base {
    pub model: Gpt,
    pub tok: Tokenizer,
    /// `key=value` model shape lines (`ferrite_train.model`), so `generate` can rebuild it.
    pub model_spec: String,
    /// The dataset directory recorded in a ferrite-train base, if any.
    pub data_dir: Option<String>,
}

/// The [`crate::config::MODEL_KEYS`] lines describing `cfg` (what `load_model` reads back).
pub fn model_spec(cfg: &Config) -> String {
    let a = cfg.arch;
    let t = TrainConfig {
        n_layer: cfg.n_layer,
        n_head: cfg.n_head,
        n_kv_head: a.n_kv_head.unwrap_or(0),
        n_embd: cfg.n_embd,
        ctx_len: cfg.ctx_len,
        llama: false,
        norm: Some(a.norm),
        pos: Some(a.pos),
        mlp: Some(a.mlp),
        bias: Some(a.bias),
        mlp_hidden: a.mlp_hidden.unwrap_or(0),
        ..TrainConfig::default()
    };
    // every switch is explicit, so the text does not depend on the `llama` preset
    t.render(crate::config::MODEL_KEYS)
}

/// Load a base model: a ferrite-train checkpoint (its metadata names the model and tokenizer),
/// or a Hugging Face GPT-2 `model.safetensors` (then `tokenizer` is required).
pub fn load_base(path: &str, tokenizer: Option<&str>) -> Result<Base, String> {
    let head = SafeTensors::load_filtered(path, |_| false).map_err(err(path))?;
    if let Some(spec) = head.metadata.get(meta::MODEL) {
        let (model, tok) = load_model(path, tokenizer)?;
        return Ok(Base {
            model,
            tok,
            model_spec: spec.clone(),
            data_dir: head.metadata.get(meta::DATA_DIR).cloned(),
        });
    }
    let tp = tokenizer.ok_or_else(|| {
        format!(
            "{path} has no ferrite-train metadata, so it is read as a Hugging Face GPT-2 file; \
             set tokenizer = <GPT-2 tokenizer dir> for it"
        )
    })?;
    let tok = load_tokenizer(tp)?;
    let model = Gpt::from_hf_gpt2(path).map_err(err(path))?;
    if tok.vocab_size() > model.cfg.vocab_size {
        return Err(format!(
            "{tp} has {} tokens but {path} only {}",
            tok.vocab_size(),
            model.cfg.vocab_size
        ));
    }
    let model_spec = model_spec(&model.cfg);
    Ok(Base {
        model,
        tok,
        model_spec,
        data_dir: None,
    })
}

/// Load the base an adapter file was trained on (recorded in its metadata, unless `base` /
/// `tokenizer` override it) and apply the adapter. The adapters stay attached (unmerged).
pub fn load_finetuned(
    adapter: &str,
    base: Option<&str>,
    tokenizer: Option<&str>,
) -> Result<Base, String> {
    let head = SafeTensors::load_filtered(adapter, |_| false).map_err(err(adapter))?;
    let get = |k: &str| head.metadata.get(k).cloned();
    let base_path = match base {
        Some(b) => b.to_string(),
        None => get(sft_meta::BASE)
            .ok_or_else(|| format!("{adapter} records no base model; pass --base"))?,
    };
    let tok_path = tokenizer
        .map(str::to_string)
        .or_else(|| get(sft_meta::TOKENIZER_PATH).filter(|s| !s.is_empty()));
    let mut b = load_base(&base_path, tok_path.as_deref())?;
    if let Some(want) = get(meta::TOKENIZER) {
        let have = ferrite_data::tokenizer_sha256(&b.tok);
        if want != have {
            return Err(format!(
                "the tokenizer (sha256 {have}) is not the one {adapter} was trained with ({want})"
            ));
        }
    }
    lora::apply_adapter_file(adapter, &mut b.model).map_err(err(adapter))?;
    Ok(b)
}

/// Fold `adapter` into its base and save a plain model `out` that `generate --ckpt` (and
/// `finetune` as a new base) can load.
pub fn merge(
    adapter: &str,
    base: Option<&str>,
    tokenizer: Option<&str>,
    out: &str,
) -> Result<Base, String> {
    let mut b = load_finetuned(adapter, base, tokenizer)?;
    b.model.remove_lora(true);
    let vocab = b.model.cfg.vocab_size.to_string();
    let sha = ferrite_data::tokenizer_sha256(&b.tok);
    let mut m: Vec<(&str, &str)> = vec![
        (meta::MODEL, &b.model_spec),
        (meta::VOCAB, &vocab),
        (meta::TOKENIZER, &sha),
        ("ferrite_sft.merged_from", adapter),
    ];
    if let Some(d) = &b.data_dir {
        m.push((meta::DATA_DIR, d));
    }
    b.model.save(out, &m).map_err(err(out))?;
    Ok(b)
}

/// Rows of every step: deterministic sampling with replacement (see the [module docs](self)).
fn pick(n: usize, data_seed: u64, step: u64, rows_per_step: u64, k: u64) -> usize {
    let g = step.wrapping_mul(rows_per_step).wrapping_add(k);
    (splitmix64(data_seed ^ splitmix64(g)) % n as u64) as usize
}

/// One optimizer step's forward/backward over `micro` micro-batches of rows, gradients
/// accumulated in the parameters. Returns the mean micro-batch loss.
pub fn accumulate_sft(model: &Gpt, micro: &[Vec<&SftRow>], t: usize) -> f32 {
    let n = micro.len();
    let mut sum = 0.0f32;
    for rows in micro {
        let (x, y) = sft::batch(rows);
        let loss = model.loss_masked(&x, &y, rows.len(), t, IGNORE_INDEX);
        sum += loss.item();
        if n == 1 {
            loss.backward();
        } else {
            loss.scale(1.0 / n as f32).backward();
        }
    }
    sum / n as f32
}

/// Token-weighted mean validation loss over `rows` in batches of `b` (at most `max_batches`).
pub fn evaluate(model: &Gpt, rows: &[SftRow], b: usize, t: usize, max_batches: usize) -> f32 {
    no_grad(|| {
        let (mut sum, mut count) = (0.0f64, 0usize);
        for chunk in rows.chunks(b).take(max_batches) {
            let refs: Vec<&SftRow> = chunk.iter().collect();
            let (x, y) = sft::batch(&refs);
            let n: usize = chunk.iter().map(SftRow::supervised).sum();
            let l = model
                .loss_masked(&x, &y, chunk.len(), t, IGNORE_INDEX)
                .item();
            sum += f64::from(l) * n as f64;
            count += n;
        }
        (sum / count.max(1) as f64) as f32
    })
}

/// Fine-tune according to `cfg` (resuming from `cfg.out/adapter.safetensors` if present).
pub fn finetune(cfg: &TrainConfig, mut say: impl FnMut(&str)) -> Result<Summary, String> {
    cfg.validate_finetune()?;
    let tok_arg = (!cfg.tokenizer.is_empty()).then_some(cfg.tokenizer.as_str());
    let Base {
        mut model,
        tok,
        model_spec,
        data_dir,
    } = load_base(&cfg.base, tok_arg)?;
    let (b, t, accum) = (cfg.batch_size, cfg.ctx_len, cfg.grad_accum);
    if t > model.cfg.ctx_len {
        return Err(format!(
            "ctx_len {t} is longer than the base model's context {}",
            model.cfg.ctx_len
        ));
    }

    let read = |p: &str| fs::read_to_string(p).map_err(err(p));
    let train_text = read(&cfg.sft_data)?;
    let (train_rows, dropped) =
        tokenize_examples(&tok, &parse_examples(&train_text, &cfg.sft_data)?, t);
    if train_rows.is_empty() {
        return Err(format!(
            "{}: no example has a response token within ctx_len {t}",
            cfg.sft_data
        ));
    }
    let mut data_hash = ferrite_data::sha256::Sha256::new();
    data_hash.update(train_text.as_bytes());
    let (val_rows, val_dropped, val_src) = if cfg.sft_val.is_empty() {
        (train_rows.clone(), 0, "the training examples".to_string())
    } else {
        let text = read(&cfg.sft_val)?;
        data_hash.update(b"\0val\0");
        data_hash.update(text.as_bytes());
        let (r, d) = tokenize_examples(&tok, &parse_examples(&text, &cfg.sft_val)?, t);
        if r.is_empty() {
            return Err(format!("{}: no usable validation example", cfg.sft_val));
        }
        (r, d, cfg.sft_val.clone())
    };
    let data_sha = data_hash.hex();
    say(&format!(
        "{} training rows ({dropped} dropped: no response token within ctx_len {t}), {} validation rows from {val_src} ({val_dropped} dropped); {} supervised tokens in training",
        train_rows.len(),
        val_rows.len(),
        train_rows.iter().map(SftRow::supervised).sum::<usize>()
    ));

    let lcfg = cfg.lora_config();
    let adapted = model.add_lora(&lcfg)?;
    place(&model, cfg.device)?;
    let named = model.lora_parameters();
    let params: Vec<Tensor> = named.iter().map(|(_, p)| p.clone()).collect();
    let mut opt = AdamW::new(&params, cfg.weight_decay);

    let files = PathBuf::from(&cfg.out);
    fs::create_dir_all(&files).map_err(err(&cfg.out))?;
    let path = |n: &str| files.join(n).to_string_lossy().into_owned();
    let ckpt_path = path("adapter.safetensors");
    let best_path = path("best_adapter.safetensors");
    let base_abs = fs::canonicalize(&cfg.base)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| cfg.base.clone());
    let tok_abs = tok_arg
        .map(|p| {
            fs::canonicalize(p)
                .map(|x| x.display().to_string())
                .unwrap_or_else(|_| p.to_string())
        })
        .unwrap_or_default();
    let trajectory = format!(
        "{}base_model={}\n",
        cfg.render(FINETUNE_TRAJECTORY_KEYS),
        model.cfg.describe()
    );
    let tok_sha = ferrite_data::tokenizer_sha256(&tok);
    let vocab_s = model.cfg.vocab_size.to_string();

    // ---- resume ----
    let mut start = 0u64;
    let mut best_val = f32::INFINITY;
    let mut skipped: Vec<u64> = Vec::new();
    let mut win = (0.0f32, 0u32);
    if Path::new(&ckpt_path).exists() {
        let head = SafeTensors::load_filtered(&ckpt_path, |_| false).map_err(err(&ckpt_path))?;
        let get = |k: &str| head.metadata.get(k).cloned().unwrap_or_default();
        if get(sft_meta::TRAJECTORY) != trajectory {
            return Err(format!(
                "{ckpt_path} was written with different fine-tuning settings:\n  checkpoint:\n{}\n  now:\n{}\nUse the original settings, or a new `out` directory.",
                get(sft_meta::TRAJECTORY),
                trajectory
            ));
        }
        if get(sft_meta::DATA) != data_sha {
            return Err(format!(
                "{ckpt_path} was trained on different example files (sha256 {}), these are {data_sha}",
                get(sft_meta::DATA)
            ));
        }
        drop(head);
        let m = lora::load_adapters(&ckpt_path, &model, Some(&mut opt)).map_err(err(&ckpt_path))?;
        let m = |k: &str| {
            m.iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        start = m(sft_meta::STEP)
            .parse()
            .map_err(|_| format!("{ckpt_path}: bad {}", sft_meta::STEP))?;
        best_val = m(sft_meta::BEST_VAL).parse().unwrap_or(f32::INFINITY);
        skipped = m(sft_meta::SKIPPED)
            .split(',')
            .filter_map(|s| s.parse().ok())
            .collect();
        if let Some((s, c)) = m(sft_meta::WINDOW).split_once(':') {
            win = (
                f32::from_bits(s.parse().unwrap_or(0)),
                c.parse().unwrap_or(0),
            );
        }
        say(&format!("resumed from {ckpt_path} at step {start}"));
    }
    let summary = |start: u64, end: u64, best: f32, skipped: Vec<u64>, tps: f64, stopped| Summary {
        start_step: start,
        end_step: end,
        best_val: best,
        skipped,
        params: model.trainable_parameter_count(),
        tokens_per_s: tps,
        stopped,
        loss_scale: None,
    };
    if start >= cfg.steps {
        say(&format!(
            "already finished {} steps; use a new `out` directory to train again",
            cfg.steps
        ));
        return Ok(summary(start, start, best_val, skipped, 0.0, false));
    }

    let identity: Vec<(&str, String)> = vec![
        (sft_meta::TRAJECTORY, trajectory.clone()),
        (sft_meta::BASE, base_abs.clone()),
        (sft_meta::TOKENIZER_PATH, tok_abs.clone()),
        (sft_meta::DATA, data_sha.clone()),
        (meta::MODEL, model_spec.clone()),
        (meta::VOCAB, vocab_s.clone()),
        (meta::TOKENIZER, tok_sha.clone()),
    ];

    let log_path = path("log.csv");
    let samples_path = path("samples.txt");
    if start == 0 {
        fs::write(&log_path, format!("{LOG_HEADER}\n")).map_err(err(&log_path))?;
        fs::write(&samples_path, "").map_err(err(&samples_path))?;
        let run = format!(
            "# ferrite-train finetune run: the resolved config (a valid config file)\n{}\n# base: {base_abs} ({}), {} params, frozen\n# adapters: {} params, scaling {} ({} layers: {})\n# data: {} train rows, {} val rows, sha256 {data_sha}{}\n",
            cfg.render_all(),
            model.cfg.describe(),
            model.parameter_count() - model.trainable_parameter_count(),
            model.trainable_parameter_count(),
            lcfg.scaling(),
            adapted.len(),
            adapted.join(" "),
            train_rows.len(),
            val_rows.len(),
            data_dir
                .as_deref()
                .map(|d| format!("\n# base dataset: {d}"))
                .unwrap_or_default()
        );
        fs::write(path("run.txt"), run).map_err(err("run.txt"))?;
    } else {
        let old = fs::read_to_string(&log_path).unwrap_or_else(|_| format!("{LOG_HEADER}\n"));
        let kept: String = old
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
        fs::write(&log_path, kept).map_err(err(&log_path))?;
        let samples = fs::read_to_string(&samples_path).unwrap_or_default();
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
        fs::write(&samples_path, &samples[..cut]).map_err(err(&samples_path))?;
    }
    let mut log = OpenOptions::new()
        .append(true)
        .open(&log_path)
        .map_err(err(&log_path))?;

    say(&format!(
        "fine-tuning {} adapter params ({:.3}% of {}) on {} layers; batch {b} x {accum} accum x {t} ctx; on {}, {} threads",
        model.trainable_parameter_count(),
        100.0 * model.trainable_parameter_count() as f64 / model.parameter_count() as f64,
        model.parameter_count(),
        adapted.len(),
        cfg.device,
        rayon::current_num_threads()
    ));

    // the prompt of the first validation row, for samples
    let sample_prompt: Vec<usize> = {
        let r = &val_rows[0];
        let n = r
            .targets
            .iter()
            .position(|&x| x != IGNORE_INDEX)
            .unwrap_or(0)
            + 1;
        r.ids[..n.min(r.ids.len())].to_vec()
    };
    let eval = || evaluate(&model, &val_rows, b, t, cfg.eval_iters);
    let lr_at = |s: u64| cosine_lr(s, cfg.warmup, cfg.steps, cfg.lr, cfg.min_lr);
    let save_with = |p: &str, opt: Option<&AdamW>, extra: &[(&str, String)]| {
        let mut all: Vec<(&str, &str)> = identity.iter().map(|(k, v)| (*k, v.as_str())).collect();
        all.extend(extra.iter().map(|(k, v)| (*k, v.as_str())));
        lora::save_adapters(p, &model, &lcfg, opt, &all).map_err(err(p))
    };

    let t0 = Instant::now();
    let mut last_log = (start, Instant::now());
    if start == 0 {
        let v = eval();
        writeln!(log, "0,{:.4e},,{v:.5},,,{:.1}", lr_at(0), 0.0).map_err(err("log.csv"))?;
        log.flush().map_err(err("log.csv"))?;
        say(&format!("step     0/{}  val {v:.4}", cfg.steps));
        best_val = v;
        save_with(
            &best_path,
            None,
            &[
                (sft_meta::STEP, "0".into()),
                (sft_meta::VAL_LOSS, v.to_string()),
            ],
        )?;
    }

    let rows_per_step = (b * accum) as u64;
    let mut gnorm = f32::NAN;
    let mut consecutive = 0u64;
    let mut stopped = false;
    let mut end = start;
    let max_norm = if cfg.clip > 0.0 {
        cfg.clip
    } else {
        f32::INFINITY
    };
    for step in start..cfg.steps {
        let lr = lr_at(step);
        model.reseed_lora_dropout(splitmix64(
            cfg.data_seed ^ step.wrapping_mul(0xA24B_AED4_963E_E407),
        ));
        let micro: Vec<Vec<&SftRow>> = (0..accum as u64)
            .map(|m| {
                (0..b as u64)
                    .map(|r| {
                        &train_rows[pick(
                            train_rows.len(),
                            cfg.data_seed,
                            step,
                            rows_per_step,
                            m * b as u64 + r,
                        )]
                    })
                    .collect()
            })
            .collect();
        let loss = accumulate_sft(&model, &micro, t);
        if cfg.debug_nan_at.contains(&(step + 1))
            && let Some(mut g) = params[params.len() - 1].grad()
        {
            g[0] = f32::NAN;
            params[params.len() - 1].set_grad(g);
        }
        match clip_grad_norm(&params, max_norm) {
            Ok(n) => {
                gnorm = n;
                opt.step(&params, lr);
                consecutive = 0;
                win = (win.0 + loss, win.1 + 1);
            }
            Err(e) => {
                skipped.push(step + 1);
                consecutive += 1;
                say(&format!(
                    "step {}: skipped, {e} (loss {loss}); {} skipped so far",
                    step + 1,
                    skipped.len()
                ));
                if cfg.max_skips > 0 && consecutive >= cfg.max_skips {
                    return Err(format!(
                        "aborting: {consecutive} consecutive steps had non-finite gradients \
                         (max_skips {}); skipped steps: {}",
                        cfg.max_skips,
                        join_u64(&skipped)
                    ));
                }
            }
        }
        params.iter().for_each(|p| p.zero_grad());

        let done = step + 1;
        end = done;
        let is_eval = done % cfg.eval_interval == 0 || done == cfg.steps;
        if done % cfg.log_interval == 0 || is_eval {
            let val = is_eval.then(eval);
            let now = Instant::now();
            let secs = now.duration_since(last_log.1).as_secs_f64();
            let tok_s = ((done - last_log.0) as usize * b * accum * t) as f64 / secs.max(1e-9);
            last_log = (done, now);
            let train_loss = win.0 / win.1 as f32;
            win = (0.0, 0);
            let val_s = val.map(|v| format!("{v:.5}")).unwrap_or_default();
            writeln!(
                log,
                "{done},{lr:.4e},{train_loss:.5},{val_s},{gnorm:.4},{tok_s:.1},{:.1}",
                t0.elapsed().as_secs_f64()
            )
            .map_err(err("log.csv"))?;
            log.flush().map_err(err("log.csv"))?;
            say(&format!(
                "step {done:>5}/{}  train {train_loss:.4}{}  lr {lr:.2e}  |g| {gnorm:.2}  {tok_s:.0} tok/s",
                cfg.steps,
                val.map(|v| format!("  val {v:.4}")).unwrap_or_default()
            ));
            if let Some(v) = val
                && v < best_val
            {
                best_val = v;
                save_with(
                    &best_path,
                    None,
                    &[
                        (sft_meta::STEP, done.to_string()),
                        (sft_meta::VAL_LOSS, v.to_string()),
                    ],
                )?;
            }
        }
        if done % cfg.ckpt_interval == 0 || done == cfg.steps {
            save_with(
                &ckpt_path,
                Some(&opt),
                &[
                    (sft_meta::STEP, done.to_string()),
                    (sft_meta::BEST_VAL, best_val.to_string()),
                    (sft_meta::SKIPPED, join_u64(&skipped)),
                    (sft_meta::WINDOW, format!("{}:{}", win.0.to_bits(), win.1)),
                ],
            )?;
            if cfg.sample_tokens > 0 {
                let ids = on_cpu(&model, cfg.device, || {
                    model.generate(&sample_prompt, cfg.sample_tokens, 0.0, 0, 0)
                })?;
                let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                let text = tok
                    .decode(&ids)
                    .unwrap_or_else(|e| format!("(decode failed: {e})"));
                let mut f = OpenOptions::new()
                    .append(true)
                    .open(&samples_path)
                    .map_err(err(&samples_path))?;
                writeln!(
                    f,
                    "===== step {done} (best val {best_val:.4}) =====\n{text}\n"
                )
                .map_err(err(&samples_path))?;
            }
        }
        if cfg.stop_after > 0 && done == cfg.stop_after && done < cfg.steps {
            say(&format!("stop_after {done}: stopping as if killed"));
            stopped = true;
            break;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    Ok(summary(
        start,
        end,
        best_val,
        skipped,
        ((end - start) as usize * b * accum * t) as f64 / secs.max(1e-9),
        stopped,
    ))
}
