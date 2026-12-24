# ferrite-tok — a byte-level BPE tokenizer, from scratch

`ferrite-tok` is the tokenizer crate of Ferrite. It turns text into the integer ids a language model
reads, and back. It is a from-scratch Rust implementation of the algorithm GPT-2 uses
(byte-level Byte-Pair Encoding). It has three parts:

- **a trainer** that learns a vocabulary from your own text (incremental pair counts and a lazy
  max-heap, with word counting spread across threads by rayon);
- **an encoder/decoder** with special tokens (`<|endoftext|>`) and a per-word cache;
- **a GPT-2 loader** that reads OpenAI's `vocab.json` + `merges.txt` and produces **exactly the
  same ids as OpenAI's `tiktoken`**. This is checked on 29 hand-picked tricky strings and on
  whole corpora (22.5 MB of TinyStories gives the same 5,532,654 ids).

No tokenizer crates are used. The only dependencies are `rayon` for threads, `serde_json` for
the vocabulary files, and `fancy-regex`, which is used as a test oracle for the split pattern
(see [Why the regex](#3-why-the-regex-pre-tokenization)).

```rust
use ferrite_tok::{train, Tokenizer};

let tok = train(&texts, 8192, &["<|endoftext|>"])?;         // learn a vocabulary
let ids = tok.encode("Once upon a time<|endoftext|>");       // text -> ids
assert_eq!(tok.decode(&ids)?, "Once upon a time<|endoftext|>");
tok.save("tok.json")?;                                        // ferrite-tok JSON

let gpt2 = Tokenizer::from_gpt2_files("vocab.json", "merges.txt")?;
assert_eq!(gpt2.encode("Hello world"), vec![15496, 995]);
```

---

## 1. What a tokenizer does, and what BPE is

A neural network cannot read text directly. It reads a sequence of integers drawn from a fixed
vocabulary, such as 50,257 ids for GPT-2. The tokenizer decides what those integers stand for.

- **Characters as tokens** keep the vocabulary small, but sequences get long. Attention costs
  grow with the square of sequence length, and the model has to spend capacity learning to
  spell.
- **Whole words as tokens** give short sequences, but the vocabulary becomes enormous, and any
  word not seen in training (a typo, a new name, a new language) becomes "unknown".

**Byte-Pair Encoding** sits between the two. It starts from single symbols and repeatedly
*merges the most frequent adjacent pair* into a new symbol, until the vocabulary reaches the
size you asked for. Frequent words (`" the"`) end up as one token. Rare words are spelled with a
few sub-word pieces, such as a common stem plus a common suffix. Nothing is ever unknown,
because the single symbols are always in the vocabulary.

The **merge list**, in the order the merges were learned, is the tokenizer. To encode, the
encoder replays those merges on new text.

## 2. Why byte-level

If the starting symbols are Unicode characters, the base vocabulary is huge (about 150k
assigned code points), and an unseen emoji is still "unknown". GPT-2 starts instead from the
**256 possible byte values** of the UTF-8 encoding. Then:

- every possible string, in any language, emoji or binary junk, can be encoded, with zero
  unknown tokens;
- the base vocabulary is exactly 256;
- `decode(encode(s)) == s` holds exactly, because decoding is just concatenating bytes.

A single token can stop in the middle of a multi-byte character (for example 2 of the 4 bytes
of 😀). The bytes of a sequence that ends partway through a character are therefore not valid
UTF-8 on their own. `decode` handles this with U+FFFD replacement, as tiktoken does. The
bytes of a whole encoded string always decode exactly.

**The `Ġ` you see in GPT-2 files** is only a storage trick. `vocab.json` and `merges.txt` are
text files, and `merges.txt` puts a space between the two halves of a merge. A literal space
or control byte would make those files ambiguous, so GPT-2 maps each of the 256 bytes to a
printable character. Printable Latin-1 characters stay as themselves; the other 68 bytes map to
U+0100 and up, so the space byte becomes `Ġ` (U+0120). `Ġthe` therefore means the four bytes
`" the"`. [`src/bytes.rs`](src/bytes.rs) implements this mapping (`bytes_to_unicode`). The
tokenizer itself always works on raw bytes.

## 3. Why the regex (pre-tokenization)

Run BPE naively over raw text and it learns merges that cross word and punctuation
boundaries: `"dog."`, `"dog!"` and `"dog?"` each become separate tokens, wasting vocabulary on
combinations. So GPT-2 first splits text into **pre-tokens** ("words"). Merges never cross a
pre-token boundary. The split pattern is:

```
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

| alternative | matches | example |
|---|---|---|
| `'s` `'t` `'re` `'ve` `'m` `'ll` `'d` | English contractions | `it` `'s` |
| ` ?\p{L}+` | optional space + letters (any script) | `" world"`, `"日本語"` |
| ` ?\p{N}+` | optional space + digits | `" 2024"` |
| ` ?[^\s\p{L}\p{N}]+` | optional space + punctuation/symbols/emoji | `" !!"`, `"😀"` |
| `\s+(?!\S)` | whitespace not followed by a non-space | the trailing `"   "` |
| `\s+` | any other whitespace | |

The leading ` ?` attaches a space to the *front* of the following word. That is why GPT-2 has
separate tokens for `"the"` (start of line) and `" the"` (mid-sentence).

The lookahead `\s+(?!\S)` is the subtle part. In `"a   b"`, the whitespace run gives up its
**last** space so that the `b` can take it: `"a"`, `"  "`, `" b"`. This keeps `" b"` the same
token it is in ordinary text, no matter how many spaces come before it.

**How ferrite-tok implements it.** Rust's standard `regex` crate does not support lookahead,
because it guarantees linear-time matching. `fancy-regex`, the engine tiktoken uses, does. A
first version ran the pattern through `fancy-regex` for every word. It measured about
7 MB/s, and threads did not scale, because they contended on the regex's shared internal cache.
The shipped hot path is therefore a ~60-line hand-written scanner for the pattern
([`src/pretok.rs`](src/pretok.rs)). Each alternative is just "optional space + a run of one
character class". Two things guarantee the scanner and the regex agree:

1. **The same Unicode tables.** The character classes `\p{L}`, `\p{N}` and `\s` are extracted
   once, at first use, by running `fancy-regex` over a string containing every Unicode
   character. Rust's `char::is_alphabetic` is *not* `\p{L}`: it also accepts combining marks
   such as the Devanagari vowel sign ि. Using it would mis-split Hindi.
2. **An oracle test.** `split_reference` runs the exact pattern above through `fancy-regex`.
   A seeded property test checks that the scanner and the regex produce identical splits on
   20,000 random strings built from contractions, exotic whitespace, combining marks, ZWJ emoji
   and random code points.

**Special tokens** such as `<|endoftext|>` are cut out *before* the regex runs. Otherwise the
regex would split them into `<|`, `endoftext`, `|>`. `encode` emits their reserved id, while
`encode_ordinary` treats them as plain text. During training, special tokens are removed from
the corpus, so no merge ever spans one. An empty special token (it would match everywhere and
never advance) or a duplicate is rejected with an error by `train`, `Tokenizer::from_parts` and
`Tokenizer::from_json`; `train` also returns an error, not a panic, when `vocab_size` is smaller
than 256 plus the number of special tokens.

## 4. Training, and why it is fast

The naive algorithm repeats the following for each of `V − 256` merges: scan the entire corpus,
count every adjacent pair, merge the best pair everywhere. That is
O(corpus × merges): for 1 GB and 50k merges, about 5·10¹³ steps.

`ferrite-tok` ([`src/train.rs`](src/train.rs)) does it incrementally:

1. **Count words once, in parallel.** Merges never cross pre-token boundaries, so the corpus
   reduces to a `word → count` table. Natural text is Zipfian: 22.5 MB of TinyStories is
   5.4M words but only 13,111 distinct ones. Rayon splits the texts across threads, each
   thread builds a local table, and the tables are reduced into one.
2. **Count pairs once.** `pair_counts[(a,b)]` is the sum over words of (occurrences of `a b`)
   × (word count). An inverted index `pair → {words containing it}` is built alongside.
3. **Pick the best pair with a lazy max-heap.** The heap holds `(count, pair)` entries that are
   allowed to be stale. Pop the top entry. If its count equals the pair's current count, it is
   the true maximum, because every pair always has an entry ≥ its current count. Otherwise,
   push it back with the current count and pop again. Ties go to the smaller `(a, b)`, so
   training is deterministic: the same merges come out on 1 thread or 12 (this is tested).
4. **Update only what changed.** Merging `(a,b) → z` visits only the words in `index[(a,b)]`.
   For each such word: subtract its old pairs, rewrite it, add its new pairs (all × count).
   Only pairs that contain `z` can increase, so only those get new heap entries.

The cost of each merge is proportional to the words it touches, not to the corpus. In practice,
time is dominated by step 1, which is linear in the corpus and parallel. The merge loop learns
tens of thousands of merges per second.

## 5. How encoding works

1. Split off special tokens.
2. Pre-tokenize each remaining piece with the scanner.
3. For each word, look it up in a **per-word cache**. Because text is Zipfian, after warm-up
   nearly every word is a single hash lookup.
4. On a cache miss, run BPE on the word's bytes. This is the same rule tiktoken uses: start
   with one token per byte; repeatedly find the adjacent pair with the **lowest merge rank**
   (the earliest-learned merge; leftmost on ties) and merge it; stop when no adjacent pair is
   in the merge table. The encoder keeps an array of per-position pair ranks, so each merge
   only re-looks-up its two neighbours.

Lowest rank first is what makes encoding reproduce training. The trainer applied the merges in
rank order, so replaying them in rank order rebuilds the same segmentation.
`Tokenizer::encode_batch` encodes many documents in parallel, with one cache per rayon worker.

## 6. A worked toy example

Train on the single word `aaabdaaabac` (the classic Wikipedia example) with 3 merges. In ids,
`a`=97, `b`=98, `c`=99, `d`=100.

| step | word (as tokens) | pair counts (top) | merge learned |
|---|---|---|---|
| 0 | `a a a b d a a a b a c` | `a a`=4, `a b`=2, rest 1 | `a a` → **256** (`"aa"`) |
| 1 | `[aa] a b d [aa] a b a c` | `[aa] a`=2, `a b`=2 (tie) | tie → smaller pair `(97,98)`: `a b` → **257** |
| 2 | `[aa][ab] d [aa][ab] a c` | `[aa][ab]`=2 | `[aa][ab]` → **258** (`"aaab"`) |
| 3 | `[aaab] d [aaab] a c` | | |

In step 0, `aaa` contains `a a` twice when counting (positions 0–1 and 1–2), but the merge
rewrites left-to-right without overlap: `aaa` → `[aa] a`.

Encoding `aaabdaaabac` with this tokenizer replays merge 256, then 257, then 258, and gives
`[258, 100, 258, 97, 99]`. 11 bytes become 5 tokens. The `known_merges_wikipedia_example`
test in [`tests/trainer.rs`](tests/trainer.rs) checks exactly this.

With GPT-2's real vocabulary, `"Hello world's  end"` pre-tokenizes to
`"Hello" " world" "'s" " " " end"` and encodes to `[15496, 995, 338, 220, 886]`.

## 7. Files and formats

| file | |
|---|---|
| `src/lib.rs` | `Tokenizer`, `Encoder` (cached), encode/decode, BPE merge loop |
| `src/train.rs` | the trainer |
| `src/pretok.rs` | GPT-2 split scanner, Unicode class tables, regex oracle, special-token splitting |
| `src/bytes.rs` | GPT-2 byte ↔ printable-unicode mapping |
| `src/io.rs` | GPT-2 `vocab.json`/`merges.txt` loader; ferrite-tok JSON save/load |
| `src/fxhash.rs` | small fast hasher for `(u32,u32)` keys (deterministic, unseeded) |
| `examples/train.rs` | train on a file, save, report throughput |
| `examples/bench_gpt2.rs` | encode a file with GPT-2, print MB/s and a hash of the ids |
| `testdata/expected_gpt2.json` | reference ids from tiktoken (committed) |
| `testdata/gpt2/` | OpenAI's GPT-2 `vocab.json` and `merges.txt`, with SHA-256 sums and licence (committed; provenance in [`testdata/README.md`](testdata/README.md)) |

**ferrite-tok JSON** stores `vocab` (printable-mapped bytes → id, the same convention as GPT-2),
`merges` as `[left, right, result]` id triples in rank order, and `special_tokens`. Storing
the result id makes the file self-checking: loading verifies `result == left ++ right` for
every merge.

## 8. Running it

PowerShell, from the workspace root:

```powershell
# The GPT-2 vocabulary (vocab.json, merges.txt) is committed in testdata\gpt2 (see
# testdata\README.md for its source, licence and SHA-256). Optional, gitignored: a corpus to
# train and benchmark on
$c = "ferrite-tok\testdata\corpus"; mkdir -Force $c
iwr https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt -OutFile $c\tinystories-valid.txt

cargo test -p ferrite-tok           # includes the exact-match tests against OpenAI's GPT-2 ids
cargo run -p ferrite-tok --release --example train -- $c\tinystories-valid.txt 8192 tok.json
cargo run -p ferrite-tok --release --example bench_gpt2 -- $c\tinystories-valid.txt
```

**Regenerating `expected_gpt2.json`.** Create a throwaway venv *outside* the repo with
`pip install tiktoken`, then for each test string record
`tiktoken.get_encoding("gpt2").encode(text, allowed_special={"<|endoftext|>"})`. The file
records the tiktoken version that produced it.

## 9. Measured performance

Measured on a 12th-gen Intel Core i5-1235U laptop (10 cores / 12 threads, Windows, release
build). Other jobs were sharing the machine during these runs, so treat the figures as rough
lower bounds.

**Exactness vs tiktoken 0.14.0 (`gpt2`).** All 29 cases in `expected_gpt2.json` match. On
whole files, ferrite-tok and tiktoken produce the same number of ids and the same FNV-1a hash of
the id sequence:

| file | size | GPT-2 tokens | id hash (both) |
|---|---|---|---|
| TinyStories V2 valid | 22.50 MB | 5,532,654 | `61639abc572e5781` |
| tiny-shakespeare | 1.12 MB | 338,025 | `b547ad363c19676e` |

**Encoding with the GPT-2 vocabulary** (`bench_gpt2`, best of 3 runs, cold cache each run):

| | TinyStories 22.5 MB | tiny-shakespeare 1.1 MB |
|---|---|---|
| ferrite-tok, 1 thread | 20.9–27.0 MB/s | 15.4 MB/s |
| ferrite-tok, `encode_batch`, 12 threads | 154 MB/s | 34 MB/s |
| first version (regex per word), 1 thread | 7.2 MB/s | 4.2 MB/s |
| tiktoken (Python), 1 thread, same machine | 0.6 MB/s* | 4.6 MB/s |

\* tiktoken was run on the 22.5 MB file as a single string. That is an unfavourable case for
tiktoken, and the machine was under load at the time. Take this as "measured once here", not
as a fair comparison. Shakespeare is the closer like-for-like figure.

**Training** (`examples/train`, 12 threads):

| corpus | words / unique | vocab | word counting | merge loop | total |
|---|---|---|---|---|---|
| TinyStories valid 22.5 MB | 5.42M / 13,111 | 8,192 | 0.45 s (49.9 MB/s) | 7,935 merges in 0.08 s (~100k/s) | 0.67 s |
| tiny-shakespeare 1.1 MB | 298k / 15,057 | 4,096 | 0.40 s** | 3,839 merges in 0.11 s (~34k/s) | 0.52 s |

\*\* The counting time includes the one-time Unicode class table build (first use in the
process). On a 1 MB input, that build dominates.

The trained 8k TinyStories tokenizer averages 4.11 bytes per token. Encoding with it ran at
23 MB/s on 1 thread and 119 MB/s on 12 threads.

## 10. Limitations

- Pre-tokenization is GPT-2's pattern only. GPT-4's `cl100k` pattern (case-insensitive
  contractions, 1–3 digit number groups) would need its own scanner.
- The trainer holds the word table and the pair index in memory. That is fine for the
  multi-GB corpora Ferrite targets, because the table grows with *distinct* words, not with
  corpus size.
- Unicode class tables come from the `regex` crate's Unicode version. tiktoken also uses the
  Rust regex stack, so the two agree. A Python implementation built on the third-party
  `regex` module could differ on newly assigned characters.
