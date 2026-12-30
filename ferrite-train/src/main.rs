//! `ferrite-train`: tokenizer training, dataset building, model training and sampling.
//!
//! ```text
//! ferrite-train train-tokenizer --input FILE --vocab-size N --out tokenizer.json
//!                               [--sample-mb 100] [--separator S | --no-separator]
//!                               [--special-tokens A,B,...]
//! ferrite-train tokenize --tokenizer FILE|GPT2_DIR --input FILE --out DIR
//!                        [--val-input FILE] [--val-every N] [--separator S | --no-separator]
//!                        [--eos S | --no-eos] [--shard-tokens N] [--block-mb N] [--force]
//! ferrite-train train [--config FILE] [--key value ...]       (keys: `ferrite-train help`)
//! ferrite-train generate (--run DIR | --ckpt FILE | --adapter FILE) [--adapter FILE]
//!                        [--tokenizer PATH] [--prompt TEXT | --prompt-file FILE] [--tokens 200]
//!                        [--temperature 0.8] [--top-k 40] [--top-p 1.0]
//!                        [--repetition-penalty 1.0] [--stop-ids ID,ID,...] [--seed 0] [--stream]
//!                        [--draft FILE [--draft-k 4]]
//! ferrite-train finetune [--config FILE] --base FILE --sft-data FILE.jsonl [--key value ...]
//! ferrite-train merge --adapter FILE --out FILE [--base FILE] [--tokenizer PATH]
//! ferrite-train quantize (--ckpt FILE | --hf-gpt2 FILE) --bits 8|4 --out FILE
//!                        [--group-size 32|64] [--head-bits 8|4|32]
//! ferrite-train perplexity (--ckpt FILE | --hf-gpt2 FILE) [--tokenizer PATH]
//!                          (--text FILE | --data DIR) [--window N] [--max-tokens N]
//! ferrite-train bench-decode (--ckpt FILE | --hf-gpt2 FILE) [--prompt-tokens 32] [--tokens 128]
//!                            [--batch 1] [--repeats 3]
//! ferrite-train bench-decode --ckpt FILE --draft FILE [--draft-k 4] --prompt-file FILE
//!                            [--tokenizer PATH] [--tokens 128] [--max-prompts N] [--repeats 1]
//!                            [--temperature 0] [--top-k 0] [--seed 0]
//! ferrite-train inspect DIR          (print a dataset manifest summary and verify the shards)
//! ```
//!
//! `generate`, `perplexity` and `bench-decode` take an f32 checkpoint or a quantized file written
//! by `quantize` (`--ckpt`); the kind is read from the file and printed, never converted.
//!
//! Errors are printed as `error: …` and exit with status 1.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ferrite_data::{BuildOptions, Dataset};
use ferrite_nn::quant::{Bits, QuantSpec};
use ferrite_train::config::KEYS;
use ferrite_train::{
    InferenceModel, ModelSource, SampleOptions, TrainConfig, generate_text,
    generate_text_streaming, generate_texts, load_inference_model, load_inference_weights,
    load_tokenizer,
};

const USAGE: &str = "usage:
  ferrite-train train-tokenizer --input FILE --vocab-size N --out tokenizer.json [--sample-mb 100]
                                [--separator S | --no-separator] [--special-tokens A,B,...]
      <|endoftext|> is always the first special token; --special-tokens appends more (for
      example FIM markers), in order, after it
  ferrite-train tokenize --tokenizer FILE|GPT2_DIR --input FILE --out DIR [--val-input FILE]
                         [--val-every N] [--separator S | --no-separator] [--eos S | --no-eos]
                         [--shard-tokens N] [--block-mb N] [--force]
  ferrite-train train [--config FILE] [--key value ...]
  ferrite-train generate (--run DIR | --ckpt FILE | --adapter FILE) [--adapter FILE]
                         [--tokenizer PATH] [--prompt TEXT | --prompt-file FILE] [--tokens 200]
                         [--temperature 0.8] [--top-k 40] [--top-p 1.0]
                         [--repetition-penalty 1.0] [--stop-ids ID,ID,...] [--seed 0] [--stream]
                         [--draft FILE [--draft-k 4]]
      generation stops at <|endoftext|> (if the tokenizer has it) or a --stop-ids token;
      --prompt-file generates one sample per non-empty line as one batch (line i: seed + i);
      --stream prints tokens as they are sampled; --adapter applies a LoRA adapter (a finetune
      run directory's best adapter is used automatically) to the --ckpt / --run model, or to the
      base recorded in the adapter file; --draft decodes speculatively (one prompt): the draft
      (f32 or quantized, same tokenizer) proposes --draft-k tokens, the model verifies them in one
      pass; same output distribution (greedy: the same text), counters printed to stderr
  ferrite-train finetune [--config FILE] --base FILE --sft-data FILE.jsonl [--key value ...]
                         (LoRA SFT; keys as for train plus sft_* / lora_*)
  ferrite-train merge --adapter FILE --out FILE [--base FILE] [--tokenizer PATH]
  ferrite-train quantize (--ckpt FILE | --hf-gpt2 FILE) --bits 8|4 --out FILE
                         [--group-size 32|64] [--head-bits 8|4|32]
      weight-only quantization for CPU inference: every Linear weight at --bits, the tied
      embedding/output head at --head-bits (default 8; 32 keeps it f32), one f32 scale per
      --group-size inputs (default 32); --ckpt is a ferrite-train checkpoint
  ferrite-train perplexity (--ckpt FILE | --hf-gpt2 FILE) [--tokenizer PATH]
                           (--text FILE | --data DIR) [--window N] [--max-tokens N]
      mean NLL / perplexity over consecutive windows (default: the model's context) of a text
      file or a dataset's validation split
  ferrite-train bench-decode (--ckpt FILE | --hf-gpt2 FILE) [--prompt-tokens 32] [--tokens 128]
                             [--batch 1] [--repeats 3]
      greedy decoding speed on a fixed synthetic prompt: prefill time and decode tokens/s
      (median of --repeats after one warm-up)
  ferrite-train bench-decode --ckpt FILE --draft FILE [--draft-k 4] --prompt-file FILE
                             [--tokenizer PATH] [--tokens 128] [--max-prompts N] [--repeats 1]
                             [--temperature 0] [--top-k 0] [--seed 0]
      speculative vs target-only decoding on real prompts (--prompt-file: a .jsonl file of
      {\"prompt\": ...} objects such as HumanEval, or one prompt per line): end-to-end tokens/s
      (prefill included, --tokens new tokens per prompt, no stop token), acceptance rate; greedy
      output is checked to be identical; --draft-k takes a comma-separated list
      generate, perplexity and bench-decode take an f32 checkpoint or a quantized file (--ckpt)
  ferrite-train inspect DATASET_DIR
  ferrite-train help                 (lists every training key with its default)";

/// `--name value` / `--name=value` / bare `--switch` flags.
struct Flags {
    items: Vec<(String, Option<String>)>,
}

impl Flags {
    fn parse(args: &[String], switches: &[&str]) -> Result<Flags, String> {
        let mut items = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            let Some(body) = a.strip_prefix("--") else {
                return Err(format!("unexpected argument {a:?}\n{USAGE}"));
            };
            if let Some((k, v)) = body.split_once('=') {
                items.push((k.replace('_', "-"), Some(v.to_string())));
                i += 1;
            } else if switches.contains(&body) {
                items.push((body.to_string(), None));
                i += 1;
            } else {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| format!("--{body} needs a value"))?;
                items.push((body.replace('_', "-"), Some(v.clone())));
                i += 2;
            }
        }
        Ok(Flags { items })
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.items
            .iter()
            .rev()
            .find(|(n, _)| n == k)
            .and_then(|(_, v)| v.as_deref())
    }

    fn has(&self, k: &str) -> bool {
        self.items.iter().any(|(n, _)| n == k)
    }

    fn need(&self, k: &str) -> Result<&str, String> {
        self.get(k).ok_or_else(|| format!("missing --{k}\n{USAGE}"))
    }

    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{k} {v:?}: expected a number")),
        }
    }

    fn check_known(&self, known: &[&str]) -> Result<(), String> {
        for (k, _) in &self.items {
            if !known.contains(&k.as_str()) {
                return Err(format!(
                    "unknown flag --{k}; this command takes: --{}",
                    known.join(", --")
                ));
            }
        }
        Ok(())
    }
}

fn separator(f: &Flags) -> Option<String> {
    if f.has("no-separator") {
        None
    } else {
        Some(
            f.get("separator")
                .unwrap_or(ferrite_tok::io::GPT2_ENDOFTEXT)
                .to_string(),
        )
    }
}

/// The special tokens for `train-tokenizer`: `<|endoftext|>` first, then the comma-separated
/// `--special-tokens` list in order. Empty items and duplicates are errors.
fn special_tokens(list: Option<&str>) -> Result<Vec<&str>, String> {
    let mut out = vec![ferrite_tok::io::GPT2_ENDOFTEXT];
    for t in list.into_iter().flat_map(|l| l.split(',')) {
        if t.is_empty() {
            return Err("--special-tokens: empty token in the list".to_string());
        }
        if out.contains(&t) {
            return Err(format!("--special-tokens: {t:?} is listed twice"));
        }
        out.push(t);
    }
    Ok(out)
}

fn cmd_train_tokenizer(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &["no-separator"])?;
    f.check_known(&[
        "input",
        "vocab-size",
        "out",
        "sample-mb",
        "separator",
        "no-separator",
        "special-tokens",
    ])?;
    let input = f.need("input")?;
    let out = f.need("out")?;
    let vocab: usize = f.num("vocab-size", 0)?;
    if vocab == 0 {
        return Err(format!("missing --vocab-size\n{USAGE}"));
    }
    let sample_mb: f64 = f.num("sample-mb", 100.0)?;
    let sep = separator(&f);
    let specials = special_tokens(f.get("special-tokens"))?;
    let t0 = Instant::now();
    let docs =
        ferrite_data::sample_documents(Path::new(input), sep.as_deref(), (sample_mb * 1e6) as u64)
            .map_err(|e| e.0)?;
    let bytes: usize = docs.iter().map(String::len).sum();
    let read_s = t0.elapsed().as_secs_f64();
    println!(
        "sample: {} documents, {:.1} MB from {input} (read in {read_s:.1}s)",
        docs.len(),
        bytes as f64 / 1e6
    );
    let (tok, stats) = ferrite_tok::train_with_stats(&docs, vocab, &specials)
        .map_err(|e| format!("training the tokenizer: {e}"))?;
    tok.save(out).map_err(|e| format!("{out}: {e}"))?;
    println!(
        "trained vocab {} ({} merges): counting {:.1}s ({:.1} MB/s), merging {:.1}s ({:.0} merges/s); total {:.1}s",
        tok.vocab_size(),
        stats.merges,
        stats.count_secs,
        stats.count_mb_per_s(),
        stats.merge_secs,
        stats.merges_per_s(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "saved {out} (sha256 {})",
        ferrite_data::tokenizer_sha256(&tok)
    );
    Ok(())
}

fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &["no-separator", "no-eos", "force"])?;
    f.check_known(&[
        "tokenizer",
        "input",
        "out",
        "val-input",
        "val-every",
        "separator",
        "no-separator",
        "eos",
        "no-eos",
        "shard-tokens",
        "block-mb",
        "force",
    ])?;
    let tok = load_tokenizer(f.need("tokenizer")?)?;
    let out = PathBuf::from(f.need("out")?);
    if out.join(ferrite_data::manifest::FILE_NAME).exists() && !f.has("force") {
        return Err(format!(
            "{} already holds a dataset (manifest.json); pass --force to overwrite it",
            out.display()
        ));
    }
    let mut o = BuildOptions::new(f.need("input")?);
    o.val_input = f.get("val-input").map(PathBuf::from);
    o.val_every = f.num("val-every", 0)?;
    o.separator = separator(&f);
    o.eos_token = if f.has("no-eos") {
        None
    } else {
        Some(
            f.get("eos")
                .unwrap_or(ferrite_tok::io::GPT2_ENDOFTEXT)
                .to_string(),
        )
    };
    o.shard_tokens = f.num("shard-tokens", o.shard_tokens)?;
    let block_mb: usize = f.num("block-mb", 64)?;
    o.block_bytes = block_mb.max(1) << 20;
    println!(
        "tokenizing with vocab {} ({} threads) into {}",
        tok.vocab_size(),
        rayon::current_num_threads(),
        out.display()
    );
    let r = ferrite_data::build(&tok, &o, &out).map_err(|e| e.0)?;
    let m = &r.manifest;
    println!(
        "done in {:.1}s: {:.1} MB read, {:.2} MB/s",
        r.secs,
        r.bytes_read as f64 / 1e6,
        r.mb_per_s()
    );
    println!(
        "train: {} tokens, {} documents, {} shard(s); val: {} tokens, {} documents, {} shard(s); dtype {}; eos {:?}",
        m.train.tokens,
        m.train.documents,
        m.train.shards.len(),
        m.val.tokens,
        m.val.documents,
        m.val.shards.len(),
        m.dtype.name(),
        m.eos_id
    );
    if r.lossy_blocks > 0 {
        println!(
            "warning: {} block(s) held invalid UTF-8 (replaced with U+FFFD)",
            r.lossy_blocks
        );
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let dir = args
        .first()
        .ok_or_else(|| format!("missing dataset directory\n{USAGE}"))?;
    let ds = Dataset::open(dir).map_err(|e| e.0)?;
    let m = &ds.manifest;
    println!(
        "{dir}: vocab {}, dtype {}, eos {:?}, separator {:?}, tokenizer sha256 {}",
        m.vocab_size,
        m.dtype.name(),
        m.eos_id,
        m.separator,
        m.tokenizer_sha256
    );
    for s in &m.sources {
        println!(
            "  source {} ({} bytes, sha256 {}) -> {}",
            s.path, s.bytes, s.sha256, s.split
        );
    }
    println!(
        "  train {} tokens / {} docs / {} shards; val {} tokens / {} docs / {} shards",
        m.train.tokens,
        m.train.documents,
        m.train.shards.len(),
        m.val.tokens,
        m.val.documents,
        m.val.shards.len()
    );
    let t = Instant::now();
    ds.verify().map_err(|e| e.0)?;
    ds.tokenizer().map_err(|e| e.0)?;
    println!(
        "  verified every shard and the tokenizer in {:.1}s",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn config_from(args: &[String]) -> Result<TrainConfig, String> {
    let mut cfg = TrainConfig::default();
    if let Some(i) = args.iter().position(|a| a == "--config") {
        let path = args.get(i + 1).ok_or("--config needs a file")?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        cfg.apply_file_text(&text, path)?;
    }
    cfg.apply_flags(args)?;
    if cfg.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build_global()
            .map_err(|e| format!("threads = {}: {e}", cfg.threads))?;
    }
    Ok(cfg)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let cfg = config_from(args)?;
    let s = ferrite_train::train(&cfg, |l| println!("{l}"))?;
    report(&s, &cfg.out, "params");
    Ok(())
}

fn cmd_finetune(args: &[String]) -> Result<(), String> {
    let cfg = config_from(args)?;
    let s = ferrite_train::finetune::finetune(&cfg, |l| println!("{l}"))?;
    report(&s, &cfg.out, "adapter params");
    Ok(())
}

fn report(s: &ferrite_train::Summary, out: &str, what: &str) {
    println!(
        "{} steps {}..{} at {:.0} tokens/s (wall-clock incl. eval); best val loss {:.4}; {} {what}; run files in {}",
        if s.stopped {
            "stopped after"
        } else {
            "trained"
        },
        s.start_step,
        s.end_step,
        s.tokens_per_s,
        s.best_val,
        s.params,
        out
    );
    if !s.skipped.is_empty() {
        println!(
            "{} step(s) skipped for non-finite gradients: {:?}",
            s.skipped.len(),
            s.skipped
        );
    }
    if let Some(scale) = s.loss_scale {
        println!("fp16: final loss scale {scale}");
    }
}

fn cmd_merge(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &[])?;
    f.check_known(&["adapter", "out", "base", "tokenizer"])?;
    let adapter = f.need("adapter")?;
    let out = f.need("out")?;
    let b = ferrite_train::finetune::merge(adapter, f.get("base"), f.get("tokenizer"), out)?;
    println!(
        "merged {adapter} into its base: {} params ({}), saved {out}",
        b.model.num_params(),
        b.model.cfg.describe()
    );
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &["stream"])?;
    f.check_known(&[
        "run",
        "ckpt",
        "adapter",
        "tokenizer",
        "prompt",
        "prompt-file",
        "tokens",
        "temperature",
        "top-k",
        "top-p",
        "repetition-penalty",
        "stop-ids",
        "seed",
        "stream",
        "draft",
        "draft-k",
    ])?;
    // a finetune run directory holds adapters, not a full model
    let run_adapter = f.get("run").and_then(|run| {
        let a = Path::new(run).join("best_adapter.safetensors");
        (f.get("adapter").is_none() && f.get("ckpt").is_none() && a.exists())
            .then(|| a.to_string_lossy().into_owned())
    });
    let adapter = f.get("adapter").map(str::to_string).or(run_adapter);
    let ckpt = match (f.get("ckpt"), f.get("run")) {
        (Some(c), _) => Some(c.to_string()),
        (None, Some(_)) if adapter.is_some() && f.get("adapter").is_none() => None,
        (None, Some(run)) => {
            let best = Path::new(run).join("best.safetensors");
            let last = Path::new(run).join("ckpt.safetensors");
            Some(
                if best.exists() { best } else { last }
                    .to_string_lossy()
                    .into_owned(),
            )
        }
        (None, None) if adapter.is_some() => None,
        (None, None) => {
            return Err(format!(
                "generate needs --run DIR, --ckpt FILE or --adapter FILE\n{USAGE}"
            ));
        }
    };
    let prompts = match (f.get("prompt-file"), f.get("prompt")) {
        (Some(_), Some(_)) => return Err("give --prompt or --prompt-file, not both".into()),
        (Some(file), None) => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            let lines: Vec<String> = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_string)
                .collect();
            if lines.is_empty() {
                return Err(format!("{file} has no prompts (one per non-empty line)"));
            }
            Some(lines)
        }
        (None, _) => None,
    };
    let stop = match f.get("stop-ids") {
        None => Vec::new(),
        Some(list) => list
            .split(',')
            .map(|t| {
                t.trim()
                    .parse::<u32>()
                    .map_err(|_| format!("--stop-ids {list:?}: expected comma-separated token ids"))
            })
            .collect::<Result<Vec<u32>, String>>()?,
    };
    let (model, tok) = match &adapter {
        Some(a) => {
            let b =
                ferrite_train::finetune::load_finetuned(a, ckpt.as_deref(), f.get("tokenizer"))?;
            (InferenceModel::F32(b.model), b.tok)
        }
        None => load_inference_model(
            ModelSource::File(ckpt.as_deref().unwrap_or_default()),
            f.get("tokenizer"),
        )?,
    };
    let ckpt = adapter.or(ckpt).unwrap_or_default();
    let eos = tok.special_token_id(ferrite_tok::io::GPT2_ENDOFTEXT);
    let o = SampleOptions {
        tokens: f.num("tokens", 200)?,
        temperature: f.num("temperature", 0.8)?,
        top_k: f.num("top-k", 40)?,
        top_p: f.num("top-p", 1.0)?,
        repetition_penalty: f.num("repetition-penalty", 1.0)?,
        seed: f.num("seed", 0)?,
        eos,
        stop,
    };
    o.sampling_config()
        .validate()
        .map_err(|e| format!("invalid sampling settings: {e}"))?;
    let stream = f.has("stream");
    let t0 = Instant::now();
    let report = |t0: Instant| {
        eprintln!(
            "[{ckpt}: {} params, weights {}, {:.1}s]",
            model.num_params(),
            model.describe_weights(),
            t0.elapsed().as_secs_f64()
        );
    };
    let dec = model.decoder();
    if let Some(dpath) = f.get("draft") {
        if prompts.is_some() {
            return Err(
                "--draft decodes one sequence (speculative decoding is batch size 1); give --prompt, \
                 not --prompt-file"
                    .into(),
            );
        }
        let k: usize = f.num("draft-k", 4)?;
        if k == 0 {
            return Err("--draft-k must be at least 1".into());
        }
        let draft =
            ferrite_train::load_draft(ModelSource::File(dpath), &tok, model.config().vocab_size)?;
        eprintln!(
            "[target {ckpt}: {} params, weights {}; draft {dpath}: {} params, weights {}; k {k}]",
            model.num_params(),
            model.describe_weights(),
            draft.num_params(),
            draft.describe_weights()
        );
        let prompt = f.get("prompt").unwrap_or("Once upon a time");
        use std::io::Write;
        let mut out = std::io::stdout();
        let (text, st) = ferrite_train::generate_text_speculative_streaming(
            dec,
            draft.decoder(),
            k,
            &tok,
            prompt,
            &o,
            |piece| {
                if stream {
                    // a closed pipe only loses output; the generation itself still finishes
                    let _ = out.write_all(piece.as_bytes());
                    let _ = out.flush();
                }
            },
        )?;
        if stream {
            println!();
        } else {
            println!("{text}");
        }
        eprintln!(
            "[speculative: {} rounds, {} drafted, {} accepted (acceptance {:.3}), {:.2} tokens/round, \
             {} target passes, {} draft passes, {} target-only steps, {:.1}s]",
            st.rounds,
            st.drafted,
            st.accepted,
            st.acceptance_rate(),
            st.tokens_per_round(),
            st.target_calls,
            st.draft_calls,
            st.plain_steps,
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    match prompts {
        Some(prompts) => {
            let texts = generate_texts(dec, &tok, &prompts, &o)?;
            report(t0);
            for (i, t) in texts.iter().enumerate() {
                println!("=== {i} ===\n{t}");
            }
        }
        None => {
            let prompt = f.get("prompt").unwrap_or("Once upon a time");
            if stream {
                use std::io::Write;
                let mut out = std::io::stdout();
                generate_text_streaming(dec, &tok, prompt, &o, |piece| {
                    // a closed pipe only loses output; the generation itself still finishes
                    let _ = out.write_all(piece.as_bytes());
                    let _ = out.flush();
                })?;
                println!();
                report(t0);
            } else {
                let text = generate_text(dec, &tok, prompt, &o)?;
                report(t0);
                println!("{text}");
            }
        }
    }
    Ok(())
}

/// `--ckpt FILE` or `--hf-gpt2 FILE`, exactly one.
fn model_source(f: &Flags) -> Result<ModelSource<'_>, String> {
    match (f.get("ckpt"), f.get("hf-gpt2")) {
        (Some(c), None) => Ok(ModelSource::File(c)),
        (None, Some(h)) => Ok(ModelSource::HfGpt2(h)),
        _ => Err(format!(
            "give exactly one of --ckpt FILE or --hf-gpt2 FILE\n{USAGE}"
        )),
    }
}

fn bits_flag(f: &Flags, k: &str, default: u32, allow_f32: bool) -> Result<Option<Bits>, String> {
    let n: u32 = f.num(k, default)?;
    match (Bits::from_bits(n), n) {
        (Some(b), _) => Ok(Some(b)),
        (None, 32) if allow_f32 => Ok(None),
        _ => Err(format!(
            "--{k} {n}: expected 8 or 4{}",
            if allow_f32 { " (or 32 for f32)" } else { "" }
        )),
    }
}

fn cmd_quantize(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &[])?;
    f.check_known(&["ckpt", "hf-gpt2", "bits", "out", "group-size", "head-bits"])?;
    let src = model_source(&f)?;
    let out = f.need("out")?;
    f.need("bits")?;
    let bits = bits_flag(&f, "bits", 8, false)?.ok_or("--bits must be 8 or 4")?;
    let spec = QuantSpec {
        bits,
        group_size: f.num("group-size", 32)?,
        head: bits_flag(&f, "head-bits", 8, true)?,
    };
    let t0 = Instant::now();
    let r = ferrite_train::quantize(src, spec, out)?;
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!(
        "quantized {} params ({}) to {} in {:.1}s: {out} is {:.1} MiB ({} bytes; f32 tensors {:.1} MiB, {:.2}x smaller)",
        r.model.num_params(),
        r.model.config().describe(),
        spec.describe(),
        t0.elapsed().as_secs_f64(),
        mib(r.file_bytes),
        r.file_bytes,
        mib(r.f32_bytes),
        r.f32_bytes as f64 / r.file_bytes as f64
    );
    Ok(())
}

fn cmd_perplexity(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &[])?;
    f.check_known(&[
        "ckpt",
        "hf-gpt2",
        "tokenizer",
        "text",
        "data",
        "window",
        "max-tokens",
    ])?;
    let src = model_source(&f)?;
    let t_load = Instant::now();
    let (tokens, model, what) = match (f.get("text"), f.get("data")) {
        (Some(text), None) => {
            let (model, tok) = load_inference_model(src, f.get("tokenizer"))?;
            let s = std::fs::read_to_string(text).map_err(|e| format!("{text}: {e}"))?;
            let ids: Vec<usize> = tok
                .encode_ordinary(&s)
                .into_iter()
                .map(|i| i as usize)
                .collect();
            (ids, model, format!("text {text} ({} bytes)", s.len()))
        }
        (None, Some(dir)) => {
            let (model, meta) = load_inference_weights(src)?;
            let ds = Dataset::open(dir).map_err(|e| e.0)?;
            if let Some(want) = meta.get(ferrite_train::trainer::meta::TOKENIZER)
                && *want != ds.manifest.tokenizer_sha256
            {
                return Err(format!(
                    "{dir} was tokenized with tokenizer {}, the model with {want}",
                    ds.manifest.tokenizer_sha256
                ));
            }
            let ids = ds
                .split(ferrite_data::dataset::Which::Val)
                .read_all()
                .map_err(|e| e.0)?;
            let ids: Vec<usize> = ids.into_iter().map(|i| i as usize).collect();
            (ids, model, format!("validation split of {dir}"))
        }
        _ => {
            return Err(format!(
                "give exactly one of --text FILE or --data DIR\n{USAGE}"
            ));
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let mut tokens = tokens;
    let max: usize = f.num("max-tokens", 0)?;
    if max > 0 {
        tokens.truncate(max);
    }
    let window: usize = f.num("window", model.config().ctx_len)?;
    let t0 = Instant::now();
    let p = ferrite_nn::eval::perplexity(model.decoder(), &tokens, window)?;
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "perplexity {:.4} (mean nll {:.5}) over {} scored tokens of {} in {} windows of {window}; \
         weights {}; {what}; {secs:.1}s ({:.0} tokens/s), load {load_s:.1}s",
        p.ppl(),
        p.nll,
        p.scored,
        tokens.len(),
        p.windows,
        model.describe_weights(),
        p.scored as f64 / secs.max(1e-9)
    );
    println!(
        "RESULT {}",
        serde_json::json!({
            "ppl": p.ppl(),
            "nll": p.nll,
            "scored_tokens": p.scored,
            "tokens": tokens.len(),
            "windows": p.windows,
            "window": window,
            "tokens_fnv1a64": fnv1a64(&tokens),
            "weights": model.describe_weights(),
            "seconds": secs,
            "threads": rayon::current_num_threads(),
        })
    );
    Ok(())
}

/// FNV-1a (64-bit) over the ids as little-endian u32: a fingerprint of the scored tokens, so
/// another implementation can check it scored the same sequence.
fn fnv1a64(ids: &[usize]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &id in ids {
        for b in (id as u32).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

fn cmd_bench_decode(args: &[String]) -> Result<(), String> {
    let f = Flags::parse(args, &[])?;
    if f.has("draft") {
        return cmd_bench_spec(&f);
    }
    f.check_known(&[
        "ckpt",
        "hf-gpt2",
        "prompt-tokens",
        "tokens",
        "batch",
        "repeats",
    ])?;
    let src = model_source(&f)?;
    let (model, _) = load_inference_weights(src)?;
    let cfg = *model.config();
    let plen: usize = f.num("prompt-tokens", 32)?;
    let n: usize = f.num("tokens", 128)?;
    let batch: usize = f.num("batch", 1)?;
    let repeats: usize = f.num("repeats", 3)?;
    if plen == 0 || n < 2 || batch == 0 || repeats == 0 {
        return Err("--prompt-tokens, --batch, --repeats >= 1 and --tokens >= 2".into());
    }
    if plen + n > cfg.ctx_len {
        return Err(format!(
            "--prompt-tokens + --tokens = {} exceeds the context {} (the window would slide)",
            plen + n,
            cfg.ctx_len
        ));
    }
    // a fixed synthetic prompt per row: speed does not depend on the token values
    let prompts: Vec<Vec<usize>> = (0..batch)
        .map(|r| {
            (0..plen)
                .map(|i| (i * 7919 + r * 104_729 + 13) % cfg.vocab_size)
                .collect()
        })
        .collect();
    let sc = ferrite_nn::SamplingConfig::greedy(n);
    let dec = model.decoder();
    let run = || -> Result<(f64, f64, Vec<Vec<usize>>), String> {
        let mut st =
            ferrite_nn::generation::stream_batch(dec, &prompts, &sc).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        st.step(); // prefill + the first token
        let t1 = Instant::now();
        while !st.is_done() {
            st.step();
        }
        let t2 = Instant::now();
        let toks = (0..batch).map(|r| st.generated(r).to_vec()).collect();
        Ok(((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), toks))
    };
    let (_, _, first) = run()?; // warm-up
    let mut prefill = Vec::new();
    let mut decode = Vec::new();
    for _ in 0..repeats {
        let (p, d, toks) = run()?;
        if toks != first {
            return Err("greedy decoding gave different tokens between repeats".into());
        }
        prefill.push(p);
        decode.push(d);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (p, d) = (median(&mut prefill), median(&mut decode));
    let tps = (batch * (n - 1)) as f64 / d;
    println!(
        "bench-decode: weights {}, {} params, batch {batch}, prompt {plen}, {n} new tokens: \
         prefill {:.1} ms, decode {:.2} ms/step, {tps:.1} tokens/s (median of {repeats}, {} threads)",
        model.describe_weights(),
        model.num_params(),
        p * 1e3,
        d * 1e3 / (n - 1) as f64,
        rayon::current_num_threads()
    );
    println!(
        "RESULT {}",
        serde_json::json!({
            "weights": model.describe_weights(),
            "params": model.num_params(),
            "batch": batch,
            "prompt_tokens": plen,
            "new_tokens": n,
            "prefill_ms": p * 1e3,
            "decode_ms_per_step": d * 1e3 / (n - 1) as f64,
            "decode_tokens_per_s": tps,
            "repeats": repeats,
            "threads": rayon::current_num_threads(),
        })
    );
    Ok(())
}

/// Prompts from a file: a `.jsonl` file of objects with a `"prompt"` string (HumanEval's
/// format), otherwise one prompt per non-empty line.
fn read_prompts(path: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let lines = text.lines().filter(|l| !l.trim().is_empty());
    if !path.ends_with(".jsonl") {
        return Ok(lines.map(str::to_string).collect());
    }
    lines
        .enumerate()
        .map(|(i, l)| {
            let v: serde_json::Value =
                serde_json::from_str(l).map_err(|e| format!("{path} record {}: {e}", i + 1))?;
            v.get("prompt")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("{path} record {}: no \"prompt\" string", i + 1))
        })
        .collect()
}

/// The median of `v` (non-empty).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `bench-decode --draft`: speculative vs target-only (and draft-only) decoding on real prompts.
fn cmd_bench_spec(f: &Flags) -> Result<(), String> {
    use ferrite_nn::{SamplingConfig, SpecStats, generation, speculative};
    f.check_known(&[
        "ckpt",
        "hf-gpt2",
        "tokenizer",
        "draft",
        "draft-k",
        "prompt-file",
        "tokens",
        "max-prompts",
        "repeats",
        "temperature",
        "top-k",
        "seed",
    ])?;
    let src = model_source(f)?;
    let (model, tok) = load_inference_model(src, f.get("tokenizer"))?;
    let cfg = *model.config();
    let dpath = f.need("draft")?;
    let draft = ferrite_train::load_draft(ModelSource::File(dpath), &tok, cfg.vocab_size)?;
    let ks = f
        .get("draft-k")
        .unwrap_or("4")
        .split(',')
        .map(|x| match x.trim().parse::<usize>() {
            Ok(k) if k >= 1 => Ok(k),
            _ => Err(format!(
                "--draft-k {x:?}: expected draft lengths >= 1, comma-separated"
            )),
        })
        .collect::<Result<Vec<usize>, String>>()?;
    let n: usize = f.num("tokens", 128)?;
    let repeats: usize = f.num("repeats", 1)?;
    let max_prompts: usize = f.num("max-prompts", 0)?;
    let pf = f.need("prompt-file")?;
    let mut texts = read_prompts(pf)?;
    if max_prompts > 0 {
        texts.truncate(max_prompts);
    }
    if texts.is_empty() {
        return Err(format!("{pf} holds no prompts"));
    }
    if n == 0 || repeats == 0 || n >= cfg.ctx_len {
        return Err(format!(
            "--tokens must be in 1..{} (the context) and --repeats >= 1",
            cfg.ctx_len
        ));
    }
    // keep each prompt's last ctx - n tokens, so the target's window never slides
    let keep = cfg.ctx_len - n;
    let mut truncated = 0;
    let mut prompts = Vec::with_capacity(texts.len());
    for t in &texts {
        let mut ids: Vec<usize> = tok
            .encode_ordinary(t)
            .into_iter()
            .map(|i| i as usize)
            .collect();
        if ids.is_empty() {
            return Err(format!("{pf}: a prompt encodes to no tokens"));
        }
        if ids.len() > keep {
            truncated += 1;
            ids.drain(..ids.len() - keep);
        }
        prompts.push(ids);
    }
    let sc = SamplingConfig {
        temperature: f.num("temperature", 0.0)?,
        top_k: f.num("top-k", 0)?,
        max_new_tokens: n,
        seed: f.num("seed", 0)?,
        ..SamplingConfig::default()
    };
    sc.validate()
        .map_err(|e| format!("invalid sampling settings: {e}"))?;
    let greedy = sc.is_greedy();
    let mean_plen = prompts.iter().map(Vec::len).sum::<usize>() as f64 / prompts.len() as f64;
    let (td, dd) = (model.decoder(), draft.decoder());
    println!(
        "bench-spec: target weights {} ({} params, {}), draft {dpath} weights {} ({} params, {}); \
         {} prompts from {pf} (mean {mean_plen:.1} tokens, {truncated} cut to their last {keep}), \
         {n} new tokens each, {}, {} threads",
        model.describe_weights(),
        model.num_params(),
        cfg.describe(),
        draft.describe_weights(),
        draft.num_params(),
        draft.config().describe(),
        prompts.len(),
        if greedy {
            "greedy".to_string()
        } else {
            format!(
                "temperature {} top-k {} seed {}",
                sc.temperature, sc.top_k, sc.seed
            )
        },
        rayon::current_num_threads()
    );
    let err = |e: ferrite_nn::GenerateError| e.to_string();
    // one warm-up of every mode on the first prompt
    generation::generate_with(td, &prompts[0], &sc).map_err(err)?;
    generation::generate_with(dd, &prompts[0], &sc).map_err(err)?;
    for &k in &ks {
        speculative::generate(td, dd, &prompts[0], &sc, k).map_err(err)?;
    }

    let plain = |m: &dyn ferrite_nn::Decoder| -> Result<(f64, Vec<Vec<usize>>), String> {
        let mut secs = Vec::with_capacity(repeats);
        let mut outs = Vec::new();
        for _ in 0..repeats {
            outs.clear();
            let t0 = Instant::now();
            for p in &prompts {
                outs.push(generation::generate_with(m, p, &sc).map_err(err)?.tokens);
            }
            secs.push(t0.elapsed().as_secs_f64());
        }
        Ok((median(&mut secs), outs))
    };
    let report = |mode: &str, secs: f64, tokens: usize, extra: serde_json::Value| {
        let mut j = serde_json::json!({
            "mode": mode,
            "target_weights": model.describe_weights(),
            "draft_weights": draft.describe_weights(),
            "prompts": prompts.len(),
            "new_tokens": tokens,
            "seconds": secs,
            "tokens_per_s": tokens as f64 / secs.max(1e-9),
            "greedy": greedy,
            "temperature": sc.temperature,
            "top_k": sc.top_k,
            "repeats": repeats,
            "threads": rayon::current_num_threads(),
        });
        if let (Some(o), Some(e)) = (j.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        println!("RESULT {j}");
    };
    let count = |outs: &[Vec<usize>]| outs.iter().map(Vec::len).sum::<usize>();

    let (t_secs, t_outs) = plain(td)?;
    let t_tokens = count(&t_outs);
    let t_tps = t_tokens as f64 / t_secs.max(1e-9);
    println!(
        "bench-spec: target-only: {t_tokens} tokens in {t_secs:.2}s, {t_tps:.1} tokens/s \
         ({t_tokens} target passes + {} prefills)",
        prompts.len()
    );
    report("target", t_secs, t_tokens, serde_json::json!({}));
    let (d_secs, d_outs) = plain(dd)?;
    let d_tokens = count(&d_outs);
    println!(
        "bench-spec: draft-only: {d_tokens} tokens in {d_secs:.2}s, {:.1} tokens/s",
        d_tokens as f64 / d_secs.max(1e-9)
    );
    report("draft", d_secs, d_tokens, serde_json::json!({}));

    for &k in &ks {
        let mut secs = Vec::with_capacity(repeats);
        let mut outs = Vec::new();
        let mut st = SpecStats::default();
        for _ in 0..repeats {
            outs.clear();
            st = SpecStats::default();
            let t0 = Instant::now();
            for p in &prompts {
                let (g, s) = speculative::generate(td, dd, p, &sc, k).map_err(err)?;
                outs.push(g.tokens);
                st.rounds += s.rounds;
                st.drafted += s.drafted;
                st.accepted += s.accepted;
                st.plain_steps += s.plain_steps;
                st.target_calls += s.target_calls;
                st.draft_calls += s.draft_calls;
            }
            secs.push(t0.elapsed().as_secs_f64());
        }
        if greedy && let Some(i) = (0..prompts.len()).find(|&i| outs[i] != t_outs[i]) {
            return Err(format!(
                "speculative greedy output differs from the target's own greedy output on prompt \
                 {i} (k {k}): this is a bug"
            ));
        }
        let s = median(&mut secs);
        let tokens = count(&outs);
        let tps = tokens as f64 / s.max(1e-9);
        println!(
            "bench-spec: speculative k {k}: {tokens} tokens in {s:.2}s, {tps:.1} tokens/s \
             ({:.2}x target-only), acceptance {:.3} ({}/{}), {:.2} tokens/round, {} target passes, \
             {} draft passes, {} target-only steps{}",
            tps / t_tps,
            st.acceptance_rate(),
            st.accepted,
            st.drafted,
            st.tokens_per_round(),
            st.target_calls,
            st.draft_calls,
            st.plain_steps,
            if greedy {
                "; output identical to target-only greedy"
            } else {
                ""
            }
        );
        report(
            "speculative",
            s,
            tokens,
            serde_json::json!({
                "k": k,
                "speedup": tps / t_tps,
                "acceptance": st.acceptance_rate(),
                "accepted": st.accepted,
                "drafted": st.drafted,
                "rounds": st.rounds,
                "tokens_per_round": st.tokens_per_round(),
                "target_calls": st.target_calls,
                "draft_calls": st.draft_calls,
                "plain_steps": st.plain_steps,
                "identical_to_target": greedy,
            }),
        );
    }
    Ok(())
}

fn help() {
    println!("{USAGE}\n\ntraining keys (config file `key = value`, or flags `--key value`):");
    for (k, d, h) in KEYS {
        println!("  {k:<14} {:<18} {h}", format!("[{d}]"));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, rest) = match args.split_first() {
        Some((c, r)) => (c.as_str(), r),
        None => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    let r = match cmd {
        "train-tokenizer" => cmd_train_tokenizer(rest),
        "tokenize" => cmd_tokenize(rest),
        "train" => cmd_train(rest),
        "finetune" => cmd_finetune(rest),
        "merge" => cmd_merge(rest),
        "generate" => cmd_generate(rest),
        "quantize" => cmd_quantize(rest),
        "perplexity" => cmd_perplexity(rest),
        "bench-decode" => cmd_bench_decode(rest),
        "inspect" => cmd_inspect(rest),
        "help" | "--help" | "-h" => {
            help();
            Ok(())
        }
        o => Err(format!("unknown command {o:?}\n{USAGE}")),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
