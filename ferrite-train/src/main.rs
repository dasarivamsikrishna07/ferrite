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
//! ferrite-train finetune [--config FILE] --base FILE --sft-data FILE.jsonl [--key value ...]
//! ferrite-train merge --adapter FILE --out FILE [--base FILE] [--tokenizer PATH]
//! ferrite-train inspect DIR          (print a dataset manifest summary and verify the shards)
//! ```
//!
//! Errors are printed as `error: …` and exit with status 1.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ferrite_data::{BuildOptions, Dataset};
use ferrite_train::config::KEYS;
use ferrite_train::{
    SampleOptions, TrainConfig, generate_text, generate_text_streaming, generate_texts, load_model,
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
      generation stops at <|endoftext|> (if the tokenizer has it) or a --stop-ids token;
      --prompt-file generates one sample per non-empty line as one batch (line i: seed + i);
      --stream prints tokens as they are sampled; --adapter applies a LoRA adapter (a finetune
      run directory's best adapter is used automatically) to the --ckpt / --run model, or to the
      base recorded in the adapter file
  ferrite-train finetune [--config FILE] --base FILE --sft-data FILE.jsonl [--key value ...]
                         (LoRA SFT; keys as for train plus sft_* / lora_*)
  ferrite-train merge --adapter FILE --out FILE [--base FILE] [--tokenizer PATH]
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
            (b.model, b.tok)
        }
        None => load_model(ckpt.as_deref().unwrap_or_default(), f.get("tokenizer"))?,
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
            "[{ckpt}: {} params, {:.1}s]",
            model.num_params(),
            t0.elapsed().as_secs_f64()
        );
    };
    match prompts {
        Some(prompts) => {
            let texts = generate_texts(&model, &tok, &prompts, &o)?;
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
                generate_text_streaming(&model, &tok, prompt, &o, |piece| {
                    // a closed pipe only loses output; the generation itself still finishes
                    let _ = out.write_all(piece.as_bytes());
                    let _ = out.flush();
                })?;
                println!();
                report(t0);
            } else {
                let text = generate_text(&model, &tok, prompt, &o)?;
                report(t0);
                println!("{text}");
            }
        }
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
