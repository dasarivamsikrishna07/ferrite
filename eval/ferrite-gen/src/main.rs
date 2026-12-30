//! `ferrite-gen`: generate HumanEval / MBPP completions with a Ferrite model.
//!
//! ```text
//! ferrite-gen --problems FILE.jsonl --out FILE.jsonl
//!             (--ckpt FILE [--tokenizer PATH] | --hf-gpt2 model.safetensors --tokenizer GPT2_DIR)
//!             [--n 1] [--temperature 0] [--top-k 0] [--top-p 1.0] [--max-new-tokens 512]
//!             [--seed 0] [--batch 8] [--limit 0]
//! ```
//!
//! `--ckpt` takes a ferrite-train checkpoint or a quantized file from `ferrite-train quantize`
//! (INT8 / INT4 weights; the kind is read from the file, recorded in `<out>.meta.json` and never
//! converted). A quantized copy of GPT-2 weights records no tokenizer, so it needs `--tokenizer`.
//!
//! Why not `ferrite-train generate`: its `--prompt-file` takes one prompt per line (HumanEval
//! prompts span many lines) and it stops only on token ids, while these benchmarks stop on text
//! sequences such as `"\ndef"` that can span or split tokens. This driver reads the harness's
//! problem file, decodes each row's bytes as they are sampled, ends a row once its text holds one
//! of that problem's stop sequences, and writes the text before the earliest stop sequence (the
//! Python evaluator truncates again by the same rule, so every generator is cut identically).
//!
//! Work items are (problem, sample) pairs in order; item `i` samples with seed `seed + i`.
//! Consecutive items are decoded together on Ferrite's batched KV cache (`--batch` rows). A row
//! that hits a stop sequence is ignored from then on and the batch ends when every row has
//! stopped (stop sequence, `<|endoftext|>` or `--max-new-tokens`).
//!
//! Output: one JSON line per sample (`task_id`, `sample`, `completion`, `raw_completion`,
//! `finish_reason`, `new_tokens`) and `<out>.meta.json` with the model and sampling settings.

use std::io::{BufWriter, Write};
use std::time::Instant;

use ferrite_nn::{FinishReason, SamplingConfig};
use ferrite_tok::Tokenizer;
use ferrite_train::{InferenceModel, ModelSource};
use serde_json::{Value, json};

const USAGE: &str = "usage: ferrite-gen --problems FILE.jsonl --out FILE.jsonl
       (--ckpt FILE [--tokenizer PATH] | --hf-gpt2 model.safetensors --tokenizer GPT2_DIR)
       [--n 1] [--temperature 0] [--top-k 0] [--top-p 1.0] [--max-new-tokens 512]
       [--seed 0] [--batch 8] [--limit 0]";

const KEYS: &[&str] = &[
    "problems",
    "out",
    "ckpt",
    "hf-gpt2",
    "tokenizer",
    "n",
    "temperature",
    "top-k",
    "top-p",
    "max-new-tokens",
    "seed",
    "batch",
    "limit",
];

/// `--key value` pairs.
struct Args(Vec<(String, String)>);

impl Args {
    fn parse(args: &[String]) -> Result<Args, String> {
        let mut out = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let key = a
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {a:?}\n{USAGE}"))?;
            if !KEYS.contains(&key) {
                return Err(format!("unknown option --{key}\n{USAGE}"));
            }
            let v = it.next().ok_or_else(|| format!("--{key} needs a value"))?;
            out.push((key.to_string(), v.clone()));
        }
        Ok(Args(out))
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn need(&self, key: &str) -> Result<&str, String> {
        self.get(key)
            .ok_or_else(|| format!("--{key} is required\n{USAGE}"))
    }

    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{key}: cannot parse {v:?}")),
        }
    }
}

struct Problem {
    task_id: String,
    prompt: String,
    stops: Vec<String>,
}

fn read_problems(path: &str) -> Result<Vec<Problem>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (i, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        let s = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("{path}:{}: no string field {k:?}", i + 1))
        };
        let stops = match v.get("stop") {
            None => Vec::new(),
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| format!("{path}:{}: stop entries must be strings", i + 1))
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(format!("{path}:{}: stop must be a list", i + 1)),
        };
        out.push(Problem {
            task_id: s("task_id")?,
            prompt: s("prompt")?,
            stops,
        });
    }
    if out.is_empty() {
        return Err(format!("{path} has no problems"));
    }
    Ok(out)
}

/// Start of the earliest stop sequence that begins at or after `from`.
fn find_stop(bytes: &[u8], from: usize, stops: &[String]) -> Option<usize> {
    (from..bytes.len()).find(|&i| stops.iter().any(|s| bytes[i..].starts_with(s.as_bytes())))
}

fn load(a: &Args) -> Result<(InferenceModel, Tokenizer, Value), String> {
    match (a.get("ckpt"), a.get("hf-gpt2")) {
        (Some(c), None) => {
            let (m, t) =
                ferrite_train::load_inference_model(ModelSource::File(c), a.get("tokenizer"))?;
            let kind = match m {
                InferenceModel::F32(_) => "ferrite-train-checkpoint",
                InferenceModel::Quant(_) => "ferrite-quantized",
            };
            let meta = json!({
                "kind": kind,
                "path": c,
                "tokenizer_path": a.get("tokenizer"),
            });
            Ok((m, t, meta))
        }
        (None, Some(w)) => {
            let tp = a
                .get("tokenizer")
                .ok_or("--hf-gpt2 needs --tokenizer DIR (vocab.json + merges.txt)")?;
            let (m, t) = ferrite_train::load_inference_model(ModelSource::HfGpt2(w), Some(tp))?;
            let meta = json!({
                "kind": "huggingface-gpt2-weights-via-ferrite",
                "path": w,
                "tokenizer_path": tp,
            });
            Ok((m, t, meta))
        }
        _ => Err(format!(
            "give exactly one of --ckpt FILE or --hf-gpt2 FILE\n{USAGE}"
        )),
    }
}

fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let a = Args::parse(&argv)?;
    let problems_path = a.need("problems")?;
    let out_path = a.need("out")?;
    let n: usize = a.num("n", 1)?;
    let temperature: f32 = a.num("temperature", 0.0)?;
    let top_k: usize = a.num("top-k", 0)?;
    let top_p: f32 = a.num("top-p", 1.0)?;
    let max_new: usize = a.num("max-new-tokens", 512)?;
    let seed: u64 = a.num("seed", 0)?;
    let batch: usize = a.num("batch", 8)?;
    let limit: usize = a.num("limit", 0)?;
    if n == 0 || batch == 0 {
        return Err("--n and --batch must be at least 1".into());
    }
    let greedy = temperature <= 0.0;
    if greedy && n != 1 {
        return Err("greedy decoding (--temperature 0) gives one sample; use --n 1".into());
    }

    let mut problems = read_problems(problems_path)?;
    if limit > 0 {
        problems.truncate(limit);
    }
    let t_load = Instant::now();
    let (model, tok, mut model_meta) = load(&a)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let eos = tok.special_token_id(ferrite_tok::io::GPT2_ENDOFTEXT);
    model_meta["params"] = json!(model.num_params());
    model_meta["config"] = json!(model.config().describe());
    model_meta["weights"] = json!(model.describe_weights());
    model_meta["tokenizer_sha256"] = json!(ferrite_data::tokenizer_sha256(&tok));
    eprintln!(
        "[ferrite-gen] {} params ({}), weights {}, loaded in {load_s:.1}s; {} problems x {n} samples, batch {batch}",
        model.num_params(),
        model.config().describe(),
        model.describe_weights(),
        problems.len()
    );

    let encoded: Vec<Vec<usize>> = problems
        .iter()
        .map(|p| {
            let ids: Vec<usize> = tok
                .encode_ordinary(&p.prompt)
                .into_iter()
                .map(|i| i as usize)
                .collect();
            match (ids.is_empty(), eos) {
                (false, _) => Ok(ids),
                (true, Some(e)) => Ok(vec![e as usize]),
                (true, None) => Err(format!("{}: empty prompt and no EOS token", p.task_id)),
            }
        })
        .collect::<Result<_, String>>()?;
    let items: Vec<(usize, usize)> = (0..problems.len())
        .flat_map(|p| (0..n).map(move |s| (p, s)))
        .collect();

    let file = std::fs::File::create(out_path).map_err(|e| format!("{out_path}: {e}"))?;
    let mut w = BufWriter::new(file);
    let t0 = Instant::now();
    let mut new_tokens = 0usize;
    let mut prompt_tokens = 0usize;
    for (ci, chunk) in items.chunks(batch).enumerate() {
        let first = ci * batch;
        let prompts: Vec<&[usize]> = chunk.iter().map(|&(p, _)| encoded[p].as_slice()).collect();
        prompt_tokens += prompts.iter().map(|p| p.len()).sum::<usize>();
        // row r samples with cfg.seed + r = seed + (index of the item)
        let cfg = SamplingConfig {
            temperature: if greedy { 0.0 } else { temperature },
            top_k,
            top_p,
            repetition_penalty: 1.0,
            max_new_tokens: max_new,
            stop_tokens: eos.iter().map(|&e| e as usize).collect(),
            seed: seed.wrapping_add(first as u64),
        };
        let mut st = ferrite_nn::generation::stream_batch(model.decoder(), &prompts, &cfg)
            .map_err(|e| e.to_string())?;
        let b = chunk.len();
        let mut bytes: Vec<Vec<u8>> = vec![Vec::new(); b];
        let mut cut: Vec<Option<usize>> = vec![None; b];
        let max_stop: Vec<usize> = chunk
            .iter()
            .map(|&(p, _)| problems[p].stops.iter().map(String::len).max().unwrap_or(0))
            .collect();
        while (0..b).any(|r| cut[r].is_none() && st.finished()[r].is_none()) {
            let produced = st.step();
            for (r, t) in produced {
                if cut[r].is_some() {
                    continue;
                }
                let piece = tok.decode_bytes(&[t as u32]).map_err(|e| e.to_string())?;
                // a stop sequence completed by this token starts at most max_stop - 1 bytes back
                let from = bytes[r].len().saturating_sub(max_stop[r].saturating_sub(1));
                bytes[r].extend_from_slice(&piece);
                cut[r] = find_stop(&bytes[r], from, &problems[chunk[r].0].stops);
            }
        }
        for (r, &(p, s)) in chunk.iter().enumerate() {
            let gen_len = st.generated(r).len();
            new_tokens += gen_len;
            let finish = match (cut[r], st.finished()[r]) {
                (Some(_), _) => "stop_sequence",
                (None, Some(FinishReason::Stop(_))) => "eos",
                (None, _) => "length",
            };
            let end = cut[r].unwrap_or(bytes[r].len());
            let line = json!({
                "task_id": problems[p].task_id,
                "sample": s,
                "completion": String::from_utf8_lossy(&bytes[r][..end]),
                "raw_completion": String::from_utf8_lossy(&bytes[r]),
                "finish_reason": finish,
                "new_tokens": gen_len,
            });
            writeln!(w, "{line}").map_err(|e| format!("{out_path}: {e}"))?;
        }
        w.flush().map_err(|e| format!("{out_path}: {e}"))?;
        let done = first + b;
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[ferrite-gen] {done}/{} samples, {secs:.0}s, {:.1} new tokens/s",
            items.len(),
            new_tokens as f64 / secs.max(1e-9)
        );
    }
    let secs = t0.elapsed().as_secs_f64();
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let meta = json!({
        "model": model_meta,
        "generation": {
            "generator": "eval/ferrite-gen",
            "n": n,
            "decoding": if greedy { "greedy" } else { "sampling" },
            "temperature": if greedy { 0.0 } else { temperature },
            "top_k": if greedy { Value::Null } else { json!(top_k) },
            "top_p": if greedy { Value::Null } else { json!(top_p) },
            "repetition_penalty": 1.0,
            "max_new_tokens": max_new,
            "seed": seed,
            "seed_rule": "item i = (problem, sample) in order samples with seed + i",
            "batch": batch,
            "eos_token_id": eos,
            "stop_sequences": "per problem (problems file) + <|endoftext|> token; truncated post hoc",
            "prompt": "problem prompt verbatim (encode_ordinary), no added BOS",
            "limit": if limit > 0 { json!(limit) } else { Value::Null },
        },
        "timing": {
            "load_seconds": load_s,
            "seconds": secs,
            "prompt_tokens": prompt_tokens,
            "new_tokens": new_tokens,
            "new_tokens_per_s": new_tokens as f64 / secs.max(1e-9),
            "problems": problems.len(),
        },
        "machine": { "device": "cpu", "threads": threads, "os": std::env::consts::OS },
    });
    let meta_path = format!("{out_path}.meta.json");
    std::fs::write(
        &meta_path,
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{meta_path}: {e}"))?;
    eprintln!(
        "[ferrite-gen] done: {} samples in {secs:.0}s -> {out_path}",
        items.len()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::find_stop;

    #[test]
    fn earliest_stop_after_from() {
        let stops = ["\ndef".to_string(), "\n#".to_string()];
        let b = b"    return 1\n# x\ndef f";
        assert_eq!(find_stop(b, 0, &stops), Some(12));
        assert_eq!(find_stop(b, 13, &stops), Some(16));
        assert_eq!(find_stop(b"    x = 1\n    # ok", 0, &stops), None);
    }
}
