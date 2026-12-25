//! tokstats NAME=TOKENIZER [NAME=TOKENIZER ...] -- VAL.txt INDENT.txt
//! TOKENIZER is a ferrite-tok JSON file or a GPT-2 dir (vocab.json + merges.txt).
//! Prints one JSON object: per tokenizer, tokens/byte on VAL and INDENT (documents split on
//! <|endoftext|>, encoded as ordinary text, no EOS), whitespace-token share, whitespace vocab,
//! and how newline + N spaces of indentation tokenizes.
use ferrite_tok::Tokenizer;
use serde_json::{Value, json};
use std::path::Path;

const SEP: &str = "<|endoftext|>";

fn load(p: &str) -> Tokenizer {
    let path = Path::new(p);
    if path.is_dir() {
        Tokenizer::from_gpt2_files(path.join("vocab.json"), path.join("merges.txt")).unwrap()
    } else {
        Tokenizer::load(path).unwrap()
    }
}

fn is_ws(b: &[u8]) -> bool {
    !b.is_empty() && b.iter().all(|c| matches!(c, b' ' | b'\n' | b'\t'))
}

fn corpus(tok: &Tokenizer, docs: &[&str]) -> Value {
    let enc: Vec<Vec<u32>> = {
        let mut e = tok.encoder();
        docs.iter().map(|d| e.encode_ordinary(d)).collect()
    };
    let bytes: usize = docs.iter().map(|d| d.len()).sum();
    let tokens: usize = enc.iter().map(Vec::len).sum();
    let (mut ws_tok, mut ws_bytes) = (0usize, 0usize);
    let (mut indent_tok, mut indent_bytes) = (0usize, 0usize);
    for ids in &enc {
        for &id in ids {
            let b = tok.token_bytes(id).unwrap();
            if is_ws(b) {
                ws_tok += 1;
                ws_bytes += b.len();
                if b.contains(&b' ') || b.contains(&b'\t') {
                    indent_tok += 1;
                    indent_bytes += b.len();
                }
            }
        }
    }
    let rt = docs
        .iter()
        .zip(&enc)
        .all(|(d, ids)| tok.decode(ids).unwrap() == *d);
    json!({
        "docs": docs.len(), "bytes": bytes, "tokens": tokens,
        "tokens_per_byte": tokens as f64 / bytes as f64,
        "bytes_per_token": bytes as f64 / tokens as f64,
        "whitespace_tokens": ws_tok, "whitespace_token_share": ws_tok as f64 / tokens as f64,
        "whitespace_bytes_per_ws_token": ws_bytes as f64 / ws_tok.max(1) as f64,
        "space_or_tab_ws_tokens": indent_tok,
        "space_or_tab_ws_bytes_per_token": indent_bytes as f64 / indent_tok.max(1) as f64,
        "roundtrip_ok": rt,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dash = args.iter().position(|a| a == "--").expect("missing --");
    let val = std::fs::read_to_string(&args[dash + 1]).unwrap();
    let ind = std::fs::read_to_string(&args[dash + 2]).unwrap();
    let val_docs: Vec<&str> = val.split(SEP).filter(|d| !d.is_empty()).collect();
    let ind_docs: Vec<&str> = ind.split(SEP).filter(|d| !d.is_empty()).collect();
    let mut out = serde_json::Map::new();
    for spec in &args[..dash] {
        let (name, path) = spec.split_once('=').unwrap();
        let tok = load(path);
        let mut ws_vocab: Vec<String> = Vec::new();
        for id in 0..tok.vocab_size() as u32 {
            if let Some(b) = tok.token_bytes(id)
                && is_ws(b)
                && b.len() > 1
            {
                ws_vocab.push(String::from_utf8_lossy(b).into_owned());
            }
        }
        ws_vocab.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let spaces_only = ws_vocab.iter().filter(|s| s.bytes().all(|c| c == b' ')).count();
        let nl_spaces = ws_vocab
            .iter()
            .filter(|s| s.starts_with('\n') && s[1..].bytes().all(|c| c == b' ') && s.len() > 1)
            .count();
        let mut indent = Vec::new();
        for n in [0usize, 4, 8, 12, 16, 20, 24, 32] {
            let text = format!("x = 1\n{}return x", " ".repeat(n));
            let ids = tok.encode_ordinary(&text);
            let pieces: Vec<String> = ids
                .iter()
                .map(|&i| String::from_utf8_lossy(tok.token_bytes(i).unwrap()).into_owned())
                .collect();
            indent.push(json!({"spaces": n, "text": text, "tokens": ids.len(), "pieces": pieces}));
        }
        let mut nested = String::new();
        for d in 0..8 {
            nested.push_str(&format!("{}if a{d}:\n", "    ".repeat(d)));
        }
        nested.push_str(&format!("{}pass\n", "    ".repeat(8)));
        let nested_tokens = tok.encode_ordinary(&nested).len();
        out.insert(name.to_string(), json!({
            "path": path, "vocab_size": tok.vocab_size(),
            "special_tokens": tok.special_tokens(),
            "val": corpus(&tok, &val_docs),
            "indent_heavy": corpus(&tok, &ind_docs),
            "multi_char_whitespace_vocab": ws_vocab.len(),
            "spaces_only_vocab": spaces_only,
            "newline_plus_spaces_vocab": nl_spaces,
            "longest_whitespace_tokens": ws_vocab.iter().take(8).collect::<Vec<_>>(),
            "indent_probe": indent,
            "nested_if_8_levels": {"bytes": nested.len(), "tokens": nested_tokens},
        }));
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).unwrap());
}
