//! Pre-tokenization: splitting text into "words" before BPE runs, and carving out special
//! tokens first.
//!
//! GPT-2 never lets a merge cross a pre-token boundary. The boundaries come from this regex:
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! i.e. English contractions, an optional space + a run of letters, an optional space + a run
//! of digits, an optional space + a run of "other" characters (punctuation, symbols, emoji),
//! and whitespace. The `\s+(?!\S)` alternative is the subtle one: a run of whitespace that is
//! followed by a non-space character gives up its *last* character, so that a space can be
//! glued to the next word (`"a   b"` -> `"a"`, `"  "`, `" b"`).
//!
//! # Implementation: a hand-written scanner, checked against `fancy-regex`
//!
//! The lookahead `(?!\S)` is not supported by the `regex` crate (it guarantees linear time and
//! so has no look-around). `fancy-regex` supports it with a backtracking VM; it is also what
//! OpenAI's `tiktoken` uses for this pattern. That is why `fancy-regex` is a dependency.
//!
//! Running the pattern through a regex engine for every word was measured at ~7 MB/s, and a
//! shared `Regex` serialises rayon threads on its internal cache pool. So the hot path,
//! [`PreTokenizer::for_each`], is a direct scanner for the pattern above (it is small: each
//! alternative is "optional space + run of one character class"). Two things keep it honest:
//!
//! * **Same Unicode tables.** The classes `\p{L}`, `\p{N}`, `\s` are not taken from Rust's
//!   `char` methods (whose Unicode version can differ from the regex crate's, and whose
//!   `is_alphabetic` is *not* `\p{L}`: it includes combining marks like Devanagari vowel
//!   signs). They are extracted once, at first use, by running `fancy-regex` over a string
//!   containing every Unicode scalar value — so the scanner and the regex agree by
//!   construction.
//! * **An oracle.** [`PreTokenizer::split_reference`] runs the exact GPT-2 pattern through
//!   `fancy-regex`; a seeded property test checks both produce identical splits.

use std::sync::OnceLock;

use fancy_regex::Regex;

/// The exact GPT-2 pre-tokenization pattern (as in OpenAI's `encoder.py`).
pub const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// The character classes the GPT-2 pattern distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter, // \p{L}
    Number, // \p{N}
    Space,  // \s
    Other,  // [^\s\p{L}\p{N}]
}

struct ClassTable {
    ascii: [Class; 128],
    /// Sorted, disjoint inclusive code point ranges of non-ASCII Letter/Number/Space chars;
    /// anything not covered is `Other`.
    ranges: Vec<(u32, u32, Class)>,
}

impl ClassTable {
    fn build() -> Self {
        let mut ranges = Vec::new();
        // Two strings so that no match can span the surrogate gap (D800..=DFFF).
        let low: String = (0x80u32..0xD800).filter_map(char::from_u32).collect();
        let high: String = (0xE000u32..=0x10FFFF).filter_map(char::from_u32).collect();
        for (pat, class) in [
            (r"\p{L}+", Class::Letter),
            (r"\p{N}+", Class::Number),
            (r"\s+", Class::Space),
        ] {
            let re = Regex::new(pat).expect("valid class regex");
            for s in [&low, &high] {
                for m in re.find_iter(s) {
                    let m = m.expect("simple class regex cannot fail");
                    let first = m.as_str().chars().next().unwrap() as u32;
                    let last = m.as_str().chars().next_back().unwrap() as u32;
                    ranges.push((first, last, class));
                }
            }
        }
        ranges.sort_unstable_by_key(|r| r.0);
        let mut ascii = [Class::Other; 128];
        let ascii_re = |p: &str| Regex::new(p).expect("valid");
        let (l, n, s) = (
            ascii_re(r"^\p{L}$"),
            ascii_re(r"^\p{N}$"),
            ascii_re(r"^\s$"),
        );
        for (b, slot) in ascii.iter_mut().enumerate() {
            let c = (b as u8 as char).to_string();
            *slot = if l.is_match(&c).unwrap() {
                Class::Letter
            } else if n.is_match(&c).unwrap() {
                Class::Number
            } else if s.is_match(&c).unwrap() {
                Class::Space
            } else {
                Class::Other
            };
        }
        Self { ascii, ranges }
    }

    #[inline]
    fn class(&self, c: char) -> Class {
        let u = c as u32;
        if u < 128 {
            return self.ascii[u as usize];
        }
        // Last range starting at or before `u`.
        let i = self.ranges.partition_point(|r| r.0 <= u);
        match i.checked_sub(1).map(|i| self.ranges[i]) {
            Some((_, end, class)) if u <= end => class,
            _ => Class::Other,
        }
    }
}

fn table() -> &'static ClassTable {
    static TABLE: OnceLock<ClassTable> = OnceLock::new();
    TABLE.get_or_init(ClassTable::build)
}

/// Decodes the char starting at byte `i` (which must be a char boundary).
#[inline]
fn char_at(text: &str, i: usize) -> char {
    let b = text.as_bytes()[i];
    if b < 128 {
        b as char
    } else {
        text[i..].chars().next().unwrap()
    }
}

/// Splits text into GPT-2 pre-tokens.
#[derive(Clone)]
pub struct PreTokenizer {
    table: &'static ClassTable,
}

impl Default for PreTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PreTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PreTokenizer(gpt2)")
    }
}

impl PreTokenizer {
    /// Creates a pre-tokenizer. The first call in a process builds the Unicode class table
    /// (tens of milliseconds); later calls are free.
    pub fn new() -> Self {
        Self { table: table() }
    }

    /// End (byte offset) of the run of `class` characters starting at byte `j`.
    #[inline]
    fn run_end(&self, text: &str, mut j: usize, class: Class) -> usize {
        let bytes = text.as_bytes();
        while j < bytes.len() {
            let c = char_at(text, j);
            if self.table.class(c) != class {
                break;
            }
            j += c.len_utf8();
        }
        j
    }

    /// Length in bytes of the pre-token starting at byte `i` (`i < text.len()`). Mirrors the
    /// regex alternatives in order (the regex is leftmost-first, so the first alternative that
    /// matches at `i` wins).
    #[inline]
    fn next_end(&self, text: &str, i: usize) -> usize {
        let bytes = text.as_bytes();
        let c = char_at(text, i);
        let next = i + c.len_utf8();
        // 's|'t|'re|'ve|'m|'ll|'d
        if c == '\'' {
            let rest = &bytes[next..];
            if let Some(&b) = rest.first()
                && matches!(b, b's' | b't' | b'm' | b'd')
            {
                return next + 1;
            }
            if rest.starts_with(b"re") || rest.starts_with(b"ve") || rest.starts_with(b"ll") {
                return next + 2;
            }
        }
        // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: a space followed by a non-space char
        // joins the run of that char's class.
        if c == ' ' && next < bytes.len() {
            let class = self.table.class(char_at(text, next));
            if class != Class::Space {
                return self.run_end(text, next, class);
            }
        }
        let class = self.table.class(c);
        if class != Class::Space {
            return self.run_end(text, i, class);
        }
        // `\s+(?!\S)|\s+`: the whole whitespace run if it reaches the end of the text;
        // otherwise (it is followed by a non-space char) all but its last char, unless it is a
        // single char, which `\s+` then matches on its own.
        let end = self.run_end(text, i, Class::Space);
        if end == bytes.len() {
            return end;
        }
        let mut last = end - 1;
        while !text.is_char_boundary(last) {
            last -= 1;
        }
        if last > i { last } else { end }
    }

    /// Calls `f` with each pre-token of `text`, in order. The pre-tokens concatenate back to
    /// `text` exactly.
    pub fn for_each<'t>(&self, text: &'t str, mut f: impl FnMut(&'t str)) {
        let mut i = 0;
        while i < text.len() {
            let end = self.next_end(text, i);
            f(&text[i..end]);
            i = end;
        }
    }

    /// Returns the pre-tokens of `text` as a vector.
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        self.for_each(text, |p| out.push(p));
        out
    }

    /// Splits with the exact GPT-2 regex (lookahead included) via `fancy-regex`. Slow; it is
    /// the oracle the scanner is tested against.
    pub fn split_reference<'t>(&self, text: &'t str) -> Vec<&'t str> {
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new(GPT2_PATTERN).expect("valid pattern"))
            .find_iter(text)
            .map(|m| m.expect("no backtracking limit hit").as_str())
            .collect()
    }
}

/// One segment of text after special-token splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment<'t> {
    /// Ordinary text, to be pre-tokenized and BPE-encoded.
    Text(&'t str),
    /// A special token, given as its id.
    Special(u32),
}

/// Splits `text` around occurrences of special tokens. At each step the earliest occurrence
/// wins, and among occurrences at the same position the longest token wins. Empty strings in
/// `specials` are ignored (they would match everywhere without consuming input).
pub fn split_specials<'t>(
    text: &'t str,
    specials: &[(String, u32)],
    mut f: impl FnMut(Segment<'t>),
) {
    if specials.is_empty() {
        if !text.is_empty() {
            f(Segment::Text(text));
        }
        return;
    }
    let mut rest = text;
    loop {
        let mut best: Option<(usize, usize, u32)> = None; // (start, len, id)
        for (s, id) in specials {
            if s.is_empty() {
                // would match at 0 without consuming anything and loop forever; `Tokenizer` and
                // `train` reject empty special tokens, this guards direct callers
                continue;
            }
            if let Some(i) = rest.find(s.as_str())
                && best.is_none_or(|(bi, bl, _)| i < bi || (i == bi && s.len() > bl))
            {
                best = Some((i, s.len(), *id));
            }
        }
        match best {
            None => {
                if !rest.is_empty() {
                    f(Segment::Text(rest));
                }
                return;
            }
            Some((i, len, id)) => {
                if i > 0 {
                    f(Segment::Text(&rest[..i]));
                }
                f(Segment::Special(id));
                rest = &rest[i + len..];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_gpt2() {
        let p = PreTokenizer::new();
        assert_eq!(
            p.split("Hello world's  end\n\n  x"),
            vec!["Hello", " world", "'s", " ", " end", "\n\n ", " x"]
        );
        assert_eq!(p.split("a   "), vec!["a", "   "]);
        assert_eq!(p.split("12345 abc!!"), vec!["12345", " abc", "!!"]);
        assert_eq!(p.split(" 's !'s"), vec![" '", "s", " !'", "s"]);
        assert_eq!(p.split("\n\nx"), vec!["\n", "\n", "x"]);
    }

    #[test]
    fn class_table_matches_known_chars() {
        let t = table();
        assert_eq!(t.class('a'), Class::Letter);
        assert_eq!(t.class('日'), Class::Letter);
        assert_eq!(t.class('\u{93f}'), Class::Other); // Devanagari vowel sign i: Mc, not \p{L}
        assert_eq!(t.class('Ⅻ'), Class::Number); // Nl
        assert_eq!(t.class('½'), Class::Number); // No
        assert_eq!(t.class('\u{3000}'), Class::Space);
        assert_eq!(t.class('\u{a0}'), Class::Space);
        assert_eq!(t.class('😀'), Class::Other);
    }

    #[test]
    fn special_split() {
        let specials = vec![
            ("<|endoftext|>".to_string(), 7u32),
            ("<|e|>".to_string(), 8),
        ];
        let mut segs = Vec::new();
        split_specials("a<|endoftext|>b<|e|><|endoftext", &specials, |s| {
            segs.push(s)
        });
        assert_eq!(
            segs,
            vec![
                Segment::Text("a"),
                Segment::Special(7),
                Segment::Text("b"),
                Segment::Special(8),
                Segment::Text("<|endoftext"),
            ]
        );
    }
}
