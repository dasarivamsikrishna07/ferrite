//! Continue a prompt with OpenAI's GPT-2 124M, loaded from Hugging Face's safetensors file.
//!
//!   cargo run -p ferrite-nn --release --example generate_gpt2 -- "Your prompt here" [options]
//!
//!   --weights PATH      model.safetensors  (default: $FERRITE_GPT2_WEIGHTS, else
//!                                           ferrite-nn/testdata/gpt2/model.safetensors)
//!   --vocab-dir DIR     vocab.json + merges.txt (default: ferrite-tok/testdata/gpt2)
//!   --tokens N          new tokens          (default 60)
//!   --temperature T     0 = greedy          (default 0.8)
//!   --top-k K                               (default 40)
//!   --seed S                                (default 0)
//!
//! The weights (548 MB) are not in the repository:
//!   https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors

use std::path::PathBuf;
use std::time::Instant;

use ferrite_nn::Gpt;
use ferrite_tok::Tokenizer;

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    opt(args, name).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{name}: cannot parse {v:?}"))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    // the prompt is the first argument that is neither an option nor an option's value
    let mut prompt = None;
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            prompt.get_or_insert(args[i].clone());
            i += 1;
        }
    }
    let prompt = prompt.unwrap_or_else(|| "The meaning of life is".to_string());
    let weights = opt(&args, "--weights")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("FERRITE_GPT2_WEIGHTS").map(PathBuf::from))
        .unwrap_or_else(|| root.join("testdata/gpt2/model.safetensors"));
    let vocab_dir = opt(&args, "--vocab-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("../ferrite-tok/testdata/gpt2"));
    let n: usize = num(&args, "--tokens", 60);
    let temperature: f32 = num(&args, "--temperature", 0.8);
    let top_k: usize = num(&args, "--top-k", 40);
    let seed: u64 = num(&args, "--seed", 0);

    if !weights.exists() {
        eprintln!(
            "GPT-2 weights not found at {}.\nDownload (548 MB) \
             https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors \
             there, or pass --weights / set FERRITE_GPT2_WEIGHTS.",
            weights.display()
        );
        std::process::exit(1);
    }
    let tok =
        Tokenizer::from_gpt2_files(vocab_dir.join("vocab.json"), vocab_dir.join("merges.txt"))
            .unwrap_or_else(|e| panic!("tokenizer files in {}: {e:?}", vocab_dir.display()));

    let t0 = Instant::now();
    let model =
        Gpt::from_hf_gpt2(&weights).unwrap_or_else(|e| panic!("{}: {e}", weights.display()));
    eprintln!(
        "loaded GPT-2 ({:.1}M params, {} layers, ctx {}) in {:.1}s",
        model.num_params() as f64 / 1e6,
        model.cfg.n_layer,
        model.cfg.ctx_len,
        t0.elapsed().as_secs_f32()
    );

    let ids: Vec<usize> = tok
        .encode(&prompt)
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let t0 = Instant::now();
    let out = model.generate(&ids, n, temperature, top_k, seed);
    let secs = t0.elapsed().as_secs_f64();
    let new: Vec<u32> = out[ids.len()..].iter().map(|&i| i as u32).collect();
    let text = String::from_utf8_lossy(&tok.decode_bytes(&new).expect("valid ids")).into_owned();
    println!("{prompt}{text}");
    eprintln!(
        "{n} tokens in {secs:.2}s ({:.1} tokens/s incl. a {}-token prefill; temperature {temperature}, top-k {top_k}, seed {seed})",
        n as f64 / secs,
        ids.len()
    );
}
