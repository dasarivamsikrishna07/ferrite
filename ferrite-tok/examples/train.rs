//! Train a byte-level BPE tokenizer on a text file and measure training + encoding speed.
//!
//! ```text
//! cargo run -p ferrite-tok --release --example train -- <file> <vocab_size> [out.json]
//! ```
//!
//! The file is split into ~1 MB chunks (at a lone newline between visible characters, which
//! is always a pre-token boundary, so chunking does not change the word counts) so word
//! counting runs in parallel. `<|endoftext|>` is registered as a special token.

use std::time::Instant;

use ferrite_tok::{Tokenizer, train_with_stats};

fn chunk(text: &str, target: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + target).min(text.len());
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        // Advance to just after a lone "\n" between two visible ASCII chars ("x\ny"). Both
        // sides of it are pre-token boundaries whether or not the text is split there (a
        // longer whitespace run would be matched differently at the end of a chunk).
        let b = text.as_bytes();
        while end < text.len()
            && !(end >= 2
                && b[end - 1] == b'\n'
                && b[end - 2].is_ascii_graphic()
                && b[end].is_ascii_graphic())
        {
            end += 1;
        }
        out.push(&text[start..end]);
        start = end;
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: train <file> <vocab_size> [out.json]");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&args[1]).expect("read input (must be UTF-8)");
    let vocab_size: usize = args[2].parse().expect("vocab_size must be an integer");
    let out = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "tokenizer.json".to_string());
    let mb = text.len() as f64 / 1e6;
    let chunks = chunk(&text, 1 << 20);
    assert_eq!(chunks.concat().len(), text.len());
    println!(
        "input: {} ({mb:.2} MB, {} chunks), vocab_size {vocab_size}, {} threads",
        args[1],
        chunks.len(),
        rayon::current_num_threads()
    );

    let t = Instant::now();
    let (tok, s) = train_with_stats(&chunks, vocab_size, &["<|endoftext|>"])
        .unwrap_or_else(|e| panic!("training failed: {e}"));
    let total = t.elapsed().as_secs_f64();
    println!(
        "count : {} words, {} unique, {:.2}s ({:.1} MB/s)",
        s.total_words,
        s.unique_words,
        s.count_secs,
        s.count_mb_per_s()
    );
    println!(
        "merges: {} in {:.2}s ({:.0} merges/s); total train {total:.2}s",
        s.merges,
        s.merge_secs,
        s.merges_per_s()
    );
    tok.save(&out).expect("save tokenizer");
    let back = Tokenizer::load(&out).expect("reload tokenizer");
    assert_eq!(back.merges(), tok.merges());
    println!("saved {out} ({} ids)", tok.vocab_size());

    // Encoding speed. Cold = fresh word cache; warm = second pass with the cache filled.
    let mut enc = tok.encoder();
    let t = Instant::now();
    let ids = enc.encode(&text);
    let cold = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let ids2 = enc.encode(&text);
    let warm = t.elapsed().as_secs_f64();
    assert_eq!(ids, ids2);
    let t = Instant::now();
    let batch = tok.encode_batch(&chunks);
    let par = t.elapsed().as_secs_f64();
    assert_eq!(batch.concat().len(), ids.len());
    assert_eq!(tok.decode(&ids).unwrap(), text, "round trip");
    println!(
        "encode: {} tokens ({:.2} bytes/token); 1 thread cold {:.1} MB/s, warm {:.1} MB/s; \
         {} threads {:.1} MB/s",
        ids.len(),
        text.len() as f64 / ids.len() as f64,
        mb / cold,
        mb / warm,
        rayon::current_num_threads(),
        mb / par
    );
    let sample = "To be, or not to be, that is the question:";
    let sample_ids = tok.encode(sample);
    let pieces: Vec<String> = sample_ids
        .iter()
        .map(|&i| String::from_utf8_lossy(tok.token_bytes(i).unwrap()).into_owned())
        .collect();
    println!(
        "sample: {sample:?} -> {} tokens {pieces:?}",
        sample_ids.len()
    );
}
