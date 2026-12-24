//! The BPE trainer.
//!
//! Training learns merges greedily: repeatedly find the most frequent adjacent token pair in
//! the corpus, give it a new id, and replace it everywhere. Done naively — re-scanning the whole
//! corpus for every merge — that costs O(corpus × merges), hours for a 50k vocabulary.
//!
//! This trainer is incremental:
//!
//! 1. **Count words once.** The corpus is pre-tokenized (in parallel with rayon) into a
//!    `word -> count` table. Merges never cross word boundaries, so the corpus *is* this
//!    table; natural text has far fewer distinct words than words.
//! 2. **Count pairs once.** `pair_counts[(a, b)]` = Σ over words of (occurrences of `a b` in
//!    the word × word count), plus an inverted index `pair -> words containing it`.
//! 3. **Pick the best pair with a lazy max-heap.** The heap holds `(count, pair)` entries that
//!    may be stale. Pop the top: if its count equals the pair's current count it is the true
//!    maximum (every pair always has an entry ≥ its current count); otherwise re-push it with
//!    the current count and pop again.
//! 4. **Update only what changed.** Merging `(a, b) -> z` touches only words that contain
//!    `a b` (found via the index). For each such word, subtract its old pairs, rewrite it,
//!    add its new pairs; push heap entries for pairs whose count went up (only pairs
//!    involving `z` can go up).
//!
//! Each merge costs time proportional to the words it touches, not to the corpus.
//!
//! Ties (equal counts) are broken by the smaller pair `(a, b)`, so training is deterministic.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

use rayon::prelude::*;

use crate::fxhash::{FxHashMap, FxHashSet};
use crate::pretok::{PreTokenizer, Segment, split_specials};
use crate::{Error, Merge, Result, Tokenizer, validate_special_texts};

/// Measurements from a training run.
#[derive(Debug, Clone, Default)]
pub struct TrainStats {
    /// Input size in bytes.
    pub input_bytes: usize,
    /// Pre-token words in the corpus (with repetition).
    pub total_words: u64,
    /// Distinct pre-token words.
    pub unique_words: usize,
    /// Merges learned (may be fewer than requested if the corpus runs out of pairs).
    pub merges: usize,
    /// Seconds spent pre-tokenizing and counting words.
    pub count_secs: f64,
    /// Seconds spent learning merges.
    pub merge_secs: f64,
}

impl TrainStats {
    /// Word-counting throughput in MB/s.
    pub fn count_mb_per_s(&self) -> f64 {
        self.input_bytes as f64 / 1e6 / self.count_secs.max(1e-9)
    }
    /// Merges learned per second.
    pub fn merges_per_s(&self) -> f64 {
        self.merges as f64 / self.merge_secs.max(1e-9)
    }
}

/// Trains a byte-level BPE tokenizer. See [`train_with_stats`].
pub fn train<S: AsRef<str> + Sync>(
    texts: &[S],
    vocab_size: usize,
    special_tokens: &[&str],
) -> Result<Tokenizer> {
    train_with_stats(texts, vocab_size, special_tokens).map(|(tok, _)| tok)
}

/// Trains a byte-level BPE tokenizer with `vocab_size` ids in total: ids `0..256` are the raw
/// bytes, then one id per learned merge, then the special tokens. Occurrences of special
/// tokens in `texts` are cut out before counting, so no merge ever spans one.
///
/// # Errors
/// Before doing any work, if `vocab_size < 256 + special_tokens.len()`, or if a special token
/// is the empty string (it would match everywhere and never advance) or is listed twice.
pub fn train_with_stats<S: AsRef<str> + Sync>(
    texts: &[S],
    vocab_size: usize,
    special_tokens: &[&str],
) -> Result<(Tokenizer, TrainStats)> {
    validate_special_texts(special_tokens.iter().copied())?;
    if vocab_size < 256 + special_tokens.len() {
        return Err(Error(format!(
            "vocab_size {vocab_size} must cover 256 bytes + {} special tokens",
            special_tokens.len()
        )));
    }
    let target_merges = vocab_size - 256 - special_tokens.len();
    let mut stats = TrainStats {
        input_bytes: texts.iter().map(|t| t.as_ref().len()).sum(),
        ..Default::default()
    };

    // --- 1. Count pre-token words (parallel map-reduce over texts). ---
    let t0 = Instant::now();
    let pretok = PreTokenizer::new();
    // Ids are irrelevant here: we only need the text between special tokens.
    let specials: Vec<(String, u32)> = special_tokens.iter().map(|s| (s.to_string(), 0)).collect();
    let word_counts: FxHashMap<String, u64> = texts
        .par_iter()
        .fold(
            FxHashMap::default,
            |mut counts: FxHashMap<String, u64>, text| {
                split_specials(text.as_ref(), &specials, |seg| {
                    if let Segment::Text(t) = seg {
                        pretok.for_each(t, |w| match counts.get_mut(w) {
                            Some(c) => *c += 1,
                            None => {
                                counts.insert(w.to_owned(), 1);
                            }
                        });
                    }
                });
                counts
            },
        )
        .reduce(FxHashMap::default, |mut a, b| {
            let (mut big, small) = if a.len() >= b.len() { (a, b) } else { (b, a) };
            for (w, c) in small {
                *big.entry(w).or_insert(0) += c;
            }
            a = big;
            a
        });
    // Sort for determinism independent of hash-map iteration order and thread scheduling.
    let mut word_list: Vec<(String, u64)> = word_counts.into_iter().collect();
    word_list.sort_unstable();
    stats.unique_words = word_list.len();
    stats.total_words = word_list.iter().map(|w| w.1).sum();
    stats.count_secs = t0.elapsed().as_secs_f64();

    // --- 2. Initial pair counts and the pair -> words index. ---
    let t1 = Instant::now();
    let mut words: Vec<Vec<u32>> = Vec::with_capacity(word_list.len());
    let mut counts: Vec<i64> = Vec::with_capacity(word_list.len());
    for (w, c) in &word_list {
        words.push(w.bytes().map(u32::from).collect());
        counts.push(*c as i64);
    }
    drop(word_list);
    let mut pair_counts: FxHashMap<(u32, u32), i64> = FxHashMap::default();
    let mut where_: FxHashMap<(u32, u32), FxHashSet<u32>> = FxHashMap::default();
    for (wi, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            let pair = (p[0], p[1]);
            *pair_counts.entry(pair).or_insert(0) += counts[wi];
            where_.entry(pair).or_default().insert(wi as u32);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> =
        pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();

    // --- 3./4. Merge loop. ---
    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut merges: Vec<Merge> = Vec::with_capacity(target_merges);
    let mut delta: FxHashMap<(u32, u32), i64> = FxHashMap::default();
    while merges.len() < target_merges {
        let Some((count, Reverse(pair))) = heap.pop() else {
            break;
        };
        let current = pair_counts.get(&pair).copied().unwrap_or(0);
        if current != count {
            if current > 0 {
                heap.push((current, Reverse(pair)));
            }
            continue;
        }
        if count <= 0 {
            break;
        }
        let new_id = tokens.len() as u32;
        let mut bytes = tokens[pair.0 as usize].clone();
        bytes.extend_from_slice(&tokens[pair.1 as usize]);
        tokens.push(bytes);
        merges.push(Merge {
            left: pair.0,
            right: pair.1,
            id: new_id,
        });

        let mut affected: Vec<u32> = where_
            .remove(&pair)
            .unwrap_or_default()
            .into_iter()
            .collect();
        affected.sort_unstable();
        delta.clear();
        for &wi in &affected {
            let word = &mut words[wi as usize];
            let c = counts[wi as usize];
            if !word.windows(2).any(|p| (p[0], p[1]) == pair) {
                continue; // stale index entry: an earlier merge already consumed the pair
            }
            for p in word.windows(2) {
                *delta.entry((p[0], p[1])).or_insert(0) -= c;
            }
            merge_in_place(word, pair, new_id);
            for p in word.windows(2) {
                let np = (p[0], p[1]);
                *delta.entry(np).or_insert(0) += c;
                if np.0 == new_id || np.1 == new_id {
                    where_.entry(np).or_default().insert(wi);
                }
            }
        }
        for (&p, &d) in &delta {
            if d == 0 {
                continue;
            }
            let e = pair_counts.entry(p).or_insert(0);
            *e += d;
            if d > 0 {
                heap.push((*e, Reverse(p)));
            }
        }
        pair_counts.remove(&pair);
    }
    stats.merges = merges.len();

    // Special tokens get the ids after the merges.
    let mut specials = Vec::with_capacity(special_tokens.len());
    for s in special_tokens {
        specials.push((s.to_string(), tokens.len() as u32));
        tokens.push(s.as_bytes().to_vec());
    }
    stats.merge_secs = t1.elapsed().as_secs_f64();
    let tok = Tokenizer::from_parts(tokens, merges, specials)?;
    Ok((tok, stats))
}

/// Replaces every non-overlapping occurrence of `pair` in `word` (scanning left to right) with
/// `id` — the same left-to-right rule the encoder applies.
fn merge_in_place(word: &mut Vec<u32>, pair: (u32, u32), id: u32) {
    let mut r = 0;
    let mut w = 0;
    while r < word.len() {
        if r + 1 < word.len() && word[r] == pair.0 && word[r + 1] == pair.1 {
            word[w] = id;
            r += 2;
        } else {
            word[w] = word[r];
            r += 1;
        }
        w += 1;
    }
    word.truncate(w);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_in_place_is_left_to_right() {
        let mut w = vec![1, 1, 1, 2, 1, 1];
        merge_in_place(&mut w, (1, 1), 9);
        assert_eq!(w, vec![9, 1, 2, 9]);
    }
}
