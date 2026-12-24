#![allow(dead_code)]

use std::path::PathBuf;

use ferrite_tok::Tokenizer;

/// Deterministic xorshift64* RNG, so property tests are reproducible without a proptest dep.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Characters chosen to stress pre-tokenization: every regex class, contractions, Unicode
/// letters vs. combining marks (Devanagari vowel signs are Alphabetic but not \p{L}), letter
/// numbers (Ⅻ is \p{N} but alphabetic), exotic whitespace, emoji with ZWJ / modifiers.
const POOL: &[&str] = &[
    "a",
    "b",
    "Z",
    "s",
    "t",
    "e",
    "'",
    "'s",
    "'t",
    "'re",
    "'ve",
    "'m",
    "'ll",
    "'d",
    "'S",
    " ",
    " ",
    " ",
    "  ",
    "\n",
    "\n\n",
    "\t",
    "\r\n",
    "\u{a0}",
    "\u{3000}",
    "\u{2028}",
    "0",
    "7",
    "42",
    "½",
    "Ⅻ",
    "٣",
    ".",
    ",",
    "!",
    "?",
    "-",
    "_",
    "(",
    ")",
    "{",
    "}",
    "\"",
    "<|",
    "|>",
    "<|endoftext|>",
    "é",
    "ß",
    "Ж",
    "λ",
    "日",
    "本",
    "語",
    "ー",
    "क",
    "ि",
    "्",
    "ത",
    "\u{301}",
    "\u{200b}",
    "\u{200d}",
    "😀",
    "👍",
    "🏽",
    "👨\u{200d}👩\u{200d}👧",
    "🇮🇳",
    "€",
    "∑",
    "\u{0}",
    "\u{7f}",
    "\u{feff}",
    "\u{10ffff}",
    "\u{fffd}",
];

/// A random string of up to `max_pieces` pieces drawn from `POOL`, plus occasional random
/// code points from anywhere in Unicode.
pub fn random_string(rng: &mut Rng, max_pieces: usize) -> String {
    let n = rng.below(max_pieces + 1);
    let mut s = String::new();
    for _ in 0..n {
        if rng.below(8) == 0 {
            if let Some(c) = char::from_u32(rng.below(0x11_0000) as u32) {
                s.push(c);
            }
        } else {
            s.push_str(POOL[rng.below(POOL.len())]);
        }
    }
    s
}

pub fn testdata() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata")
}

/// OpenAI's GPT-2 tokenizer from the committed `testdata/gpt2/{vocab.json,merges.txt}`
/// (provenance and checksums: `testdata/README.md`). Panics if they are missing: these tests are
/// the evidence that ferrite-tok reproduces GPT-2, so they must never pass by skipping.
pub fn gpt2() -> Tokenizer {
    let dir = testdata().join("gpt2");
    let (v, m) = (dir.join("vocab.json"), dir.join("merges.txt"));
    assert!(
        v.exists() && m.exists(),
        "GPT-2 vocabulary files missing from {} (they are committed; see testdata/README.md)",
        dir.display()
    );
    Tokenizer::from_gpt2_files(v, m).expect("GPT-2 files load")
}
