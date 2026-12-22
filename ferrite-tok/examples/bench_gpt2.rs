//! Encode a text file with the real GPT-2 vocabulary and report throughput.
//!
//! ```text
//! cargo run -p ferrite-tok --release --example bench_gpt2 -- <file> [gpt2_dir]
//! ```
//!
//! `gpt2_dir` defaults to `ferrite-tok/testdata/gpt2` and must hold `vocab.json` + `merges.txt`.
//! Prints the token count and an FNV-1a hash of the ids, so the output can be compared with
//! another implementation (e.g. tiktoken) on the same file.

use std::path::PathBuf;
use std::time::Instant;

use ferrite_tok::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = args.get(1).expect("usage: bench_gpt2 <file> [gpt2_dir]");
    let dir = args.get(2).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("gpt2")
    });
    let t = Instant::now();
    let tok = Tokenizer::from_gpt2_files(dir.join("vocab.json"), dir.join("merges.txt"))
        .expect("load GPT-2 vocab");
    println!(
        "loaded GPT-2 vocab ({} ids) in {:.2}s",
        tok.vocab_size(),
        t.elapsed().as_secs_f64()
    );

    let text = std::fs::read_to_string(file).expect("read input (must be UTF-8)");
    let mb = text.len() as f64 / 1e6;

    let mut best = f64::MAX;
    let mut ids = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        ids = tok.encode(&text); // fresh word cache every run
        best = best.min(t.elapsed().as_secs_f64());
    }
    let hash = ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &i| {
        (h ^ i as u64).wrapping_mul(0x0000_0100_0000_01b3)
    });
    println!(
        "1 thread : {mb:.2} MB -> {} tokens in {best:.3}s = {:.1} MB/s (fnv1a {hash:016x})",
        ids.len(),
        mb / best
    );

    // Parallel: documents separated by <|endoftext|> (or lines) encoded with encode_batch.
    let docs: Vec<&str> = if text.contains("<|endoftext|>") {
        text.split_inclusive("<|endoftext|>").collect()
    } else {
        text.split_inclusive('\n').collect()
    };
    let t = Instant::now();
    let batch = tok.encode_batch(&docs);
    let par = t.elapsed().as_secs_f64();
    let n: usize = batch.iter().map(Vec::len).sum();
    println!(
        "{} threads: {} docs -> {n} tokens in {par:.3}s = {:.1} MB/s",
        rayon::current_num_threads(),
        docs.len(),
        mb / par
    );
    assert_eq!(tok.decode(&ids).unwrap(), text, "round trip");
}
