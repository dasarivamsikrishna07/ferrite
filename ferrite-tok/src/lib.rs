//! # ferrite-tok — byte-level BPE, from scratch
//!
//! A GPT-2 style byte-level Byte-Pair-Encoding tokenizer: a trainer, an encoder/decoder, a
//! loader for the real GPT-2 vocabulary (`vocab.json` + `merges.txt`) that reproduces
//! OpenAI's ids exactly, and a small JSON save format. See `README.md` for a from-zero
//! explanation of the algorithm.
//!
//! ```
//! use ferrite_tok::train;
//! let corpus = ["the cat sat on the mat", "the cat ate the rat"];
//! let tok = train(&corpus, 256 + 10, &["<|endoftext|>"]).unwrap();
//! let ids = tok.encode("the cat<|endoftext|>");
//! assert_eq!(tok.decode(&ids).unwrap(), "the cat<|endoftext|>");
//! assert_eq!(*ids.last().unwrap(), tok.special_token_id("<|endoftext|>").unwrap());
//! ```
//!
//! Module map:
//! * [`bytes`] — GPT-2's printable byte <-> unicode mapping (storage encoding only).
//! * [`pretok`] — the GPT-2 split regex and special-token splitting.
//! * [`train`](mod@train) — the BPE trainer (incremental pair counts + lazy max-heap).
//! * [`io`] — load GPT-2 files; save/load ferrite-tok JSON.

pub mod bytes;
mod fxhash;
pub mod io;
pub mod pretok;
pub mod train;

pub use pretok::PreTokenizer;
pub use train::{TrainStats, train, train_with_stats};

use fxhash::FxHashMap;
use pretok::{Segment, split_specials};
use rayon::prelude::*;

/// Errors from building, loading or decoding a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(format!("io: {e}"))
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error(format!("json: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One BPE merge rule: the adjacent pair `(left, right)` becomes token `id`. A merge's rank is
/// its index in [`Tokenizer::merges`]; lower rank = learned earlier = applied first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Merge {
    pub left: u32,
    pub right: u32,
    pub id: u32,
}

/// A byte-level BPE tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// `tokens[id]` = the bytes token `id` stands for (for special tokens, their UTF-8 text).
    tokens: Vec<Vec<u8>>,
    /// The token id of each single byte (for our own vocabularies `byte_ids[b] == b`; GPT-2
    /// orders its base tokens differently).
    byte_ids: [u32; 256],
    merges: Vec<Merge>,
    /// `(left, right) -> (rank, merged id)` for O(1) lookup while encoding.
    merge_map: FxHashMap<(u32, u32), (u32, u32)>,
    /// Special tokens, sorted longest first (so `<|a|>x` can't shadow a longer `<|a|>xy`).
    specials: Vec<(String, u32)>,
    pretok: PreTokenizer,
}

/// Rejects special-token lists that would break encoding: an empty string matches everywhere
/// without consuming input (the special-token splitter would emit its id forever, growing memory
/// without bound), and a repeated string makes `special_token_id` ambiguous and cannot be stored
/// in the JSON format (one key per string).
pub(crate) fn validate_special_texts<'a>(texts: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for s in texts {
        if s.is_empty() {
            return Err(Error("special tokens must not be empty strings".into()));
        }
        if !seen.insert(s) {
            return Err(Error(format!("special token {s:?} is listed twice")));
        }
    }
    Ok(())
}

/// Per-word cache size limit; when exceeded the cache is cleared (simple and bounded).
const CACHE_LIMIT: usize = 1 << 20;

impl Tokenizer {
    /// Builds a tokenizer from its parts, validating that every merge's output token is the
    /// concatenation of its inputs and that every byte has a token.
    ///
    /// * `tokens[id]` — the bytes of each token id (must be dense: ids `0..tokens.len()`).
    /// * `merges` — merge rules in rank order.
    /// * `specials` — `(text, id)`; `tokens[id]` must equal `text`'s bytes. Texts must be
    ///   non-empty and distinct.
    pub fn from_parts(
        tokens: Vec<Vec<u8>>,
        merges: Vec<Merge>,
        specials: Vec<(String, u32)>,
    ) -> Result<Self> {
        let n = tokens.len() as u32;
        let mut byte_ids = [u32::MAX; 256];
        let special_ids: std::collections::HashSet<u32> = specials.iter().map(|s| s.1).collect();
        for (id, t) in tokens.iter().enumerate() {
            if t.len() == 1 && !special_ids.contains(&(id as u32)) {
                if byte_ids[t[0] as usize] != u32::MAX {
                    return Err(Error(format!("byte {} has two token ids", t[0])));
                }
                byte_ids[t[0] as usize] = id as u32;
            }
        }
        if let Some(b) = byte_ids.iter().position(|&i| i == u32::MAX) {
            return Err(Error(format!("byte {b} has no token")));
        }
        let mut merge_map = FxHashMap::default();
        merge_map.reserve(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if m.left >= n || m.right >= n || m.id >= n {
                return Err(Error(format!("merge {rank} references an unknown id")));
            }
            let (l, r) = (&tokens[m.left as usize], &tokens[m.right as usize]);
            if tokens[m.id as usize].len() != l.len() + r.len()
                || !tokens[m.id as usize].starts_with(l)
                || !tokens[m.id as usize].ends_with(r)
            {
                return Err(Error(format!(
                    "merge {rank}: token {} != left ++ right",
                    m.id
                )));
            }
            if merge_map
                .insert((m.left, m.right), (rank as u32, m.id))
                .is_some()
            {
                return Err(Error(format!("merge {rank} is a duplicate")));
            }
        }
        let mut specials = specials;
        validate_special_texts(specials.iter().map(|(s, _)| s.as_str()))?;
        for (s, id) in &specials {
            if *id >= n || tokens[*id as usize] != s.as_bytes() {
                return Err(Error(format!("special token {s:?} does not match id {id}")));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        Ok(Self {
            tokens,
            byte_ids,
            merges,
            merge_map,
            specials,
            pretok: PreTokenizer::new(),
        })
    }

    /// Number of token ids (bytes + merges + special tokens).
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The merge rules, in rank order.
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// The bytes of token `id`, if it exists.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(Vec::as_slice)
    }

    /// The id of each single byte.
    pub fn byte_ids(&self) -> &[u32; 256] {
        &self.byte_ids
    }

    /// Special tokens as `(text, id)`, longest first.
    pub fn special_tokens(&self) -> &[(String, u32)] {
        &self.specials
    }

    /// The id of a special token.
    pub fn special_token_id(&self, text: &str) -> Option<u32> {
        self.specials.iter().find(|s| s.0 == text).map(|s| s.1)
    }

    /// The pre-tokenizer (GPT-2 regex) this tokenizer uses.
    pub fn pretokenizer(&self) -> &PreTokenizer {
        &self.pretok
    }

    /// Encodes `text`, recognising special tokens (e.g. `<|endoftext|>`) wherever they appear.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encoder().encode(text)
    }

    /// Encodes `text` treating special-token strings as ordinary text.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.encoder().encode_ordinary(text)
    }

    /// Encodes many texts in parallel. The texts are split into a few contiguous groups per
    /// thread and each group gets one word cache, so the cache warms up instead of being
    /// recreated for every small rayon job. Output order matches input order.
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<u32>> {
        let group = texts
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(1);
        let groups: Vec<Vec<Vec<u32>>> = texts
            .par_chunks(group)
            .map(|g| {
                let mut enc = self.encoder();
                g.iter().map(|t| enc.encode(t.as_ref())).collect()
            })
            .collect();
        groups.into_iter().flatten().collect()
    }

    /// A stateful encoder that caches the encoding of every pre-token word it has seen. Reuse
    /// one when encoding a lot of text on one thread.
    pub fn encoder(&self) -> Encoder<'_> {
        Encoder {
            tok: self,
            cache: FxHashMap::default(),
        }
    }

    /// Concatenates the bytes of `ids`. Fails on an unknown id.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            match self.tokens.get(id as usize) {
                Some(t) => out.extend_from_slice(t),
                None => return Err(Error(format!("unknown token id {id}"))),
            }
        }
        Ok(out)
    }

    /// Decodes `ids` to a string. A token can end in the middle of a multi-byte character, so
    /// the bytes of an arbitrary id slice need not be valid UTF-8; invalid sequences become
    /// U+FFFD (as in tiktoken / HF). `decode(encode(s)) == s` always holds.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let bytes = self.decode_bytes(ids)?;
        Ok(match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        })
    }

    /// Runs BPE on one pre-token's bytes, appending the resulting ids to `out`.
    ///
    /// Algorithm (identical to tiktoken's): start from one token per byte; repeatedly find
    /// the adjacent pair with the lowest merge rank (leftmost on ties) and replace it with
    /// the merged token; stop when no adjacent pair is a known merge. `ranks[i]` caches the
    /// rank of pair `(syms[i], syms[i+1])`; after a merge only the two neighbouring entries
    /// change.
    fn bpe_word(&self, word: &[u8], out: &mut Vec<u32>) {
        if word.len() == 1 {
            out.push(self.byte_ids[word[0] as usize]);
            return;
        }
        let mut syms: Vec<u32> = word.iter().map(|&b| self.byte_ids[b as usize]).collect();
        let rank_of = |a: u32, b: u32| self.merge_map.get(&(a, b)).map_or(u32::MAX, |m| m.0);
        let mut ranks: Vec<u32> = syms.windows(2).map(|w| rank_of(w[0], w[1])).collect();
        loop {
            let mut best = (u32::MAX, 0usize);
            for (i, &r) in ranks.iter().enumerate() {
                if r < best.0 {
                    best = (r, i);
                }
            }
            if best.0 == u32::MAX {
                break;
            }
            let i = best.1;
            let merged = self.merges[best.0 as usize].id;
            syms[i] = merged;
            syms.remove(i + 1);
            ranks.remove(i);
            if i > 0 {
                ranks[i - 1] = rank_of(syms[i - 1], merged);
            }
            if i + 1 < syms.len() {
                ranks[i] = rank_of(merged, syms[i + 1]);
            }
        }
        out.extend_from_slice(&syms);
    }
}

/// An encoder with a per-word cache. Natural text is Zipfian — a few thousand distinct words
/// cover most of it — so after warm-up nearly every pre-token is a single hash lookup.
pub struct Encoder<'a> {
    tok: &'a Tokenizer,
    cache: FxHashMap<String, Vec<u32>>,
}

impl Encoder<'_> {
    pub fn encode(&mut self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        self.encode_into(text, &mut out, true);
        out
    }

    pub fn encode_ordinary(&mut self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        self.encode_into(text, &mut out, false);
        out
    }

    /// Appends the encoding of `text` to `out`. With `allow_special`, special-token strings
    /// are emitted as their ids; otherwise they are encoded like any other text.
    pub fn encode_into(&mut self, text: &str, out: &mut Vec<u32>, allow_special: bool) {
        let specials: &[(String, u32)] = if allow_special {
            &self.tok.specials
        } else {
            &[]
        };
        let tok = self.tok;
        split_specials(text, specials, |seg| match seg {
            Segment::Special(id) => out.push(id),
            Segment::Text(t) => tok.pretok.for_each(t, |word| {
                if let Some(ids) = self.cache.get(word) {
                    out.extend_from_slice(ids);
                } else {
                    let start = out.len();
                    tok.bpe_word(word.as_bytes(), out);
                    if self.cache.len() >= CACHE_LIMIT {
                        self.cache.clear();
                    }
                    self.cache.insert(word.to_owned(), out[start..].to_vec());
                }
            }),
        });
    }
}
