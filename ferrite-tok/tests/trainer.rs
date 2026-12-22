//! Trainer tests: a hand-checked merge sequence, determinism, special tokens, save/load.

mod common;

use ferrite_tok::{Merge, Tokenizer, train, train_with_stats};

const A: u32 = b'a' as u32;
const B: u32 = b'b' as u32;

/// The classic Wikipedia BPE example, worked by hand:
///
/// `aaabdaaabac` — pair counts: aa=4, ab=2, others 1 → merge `a a` (256).
/// Word becomes `[aa] a b d [aa] a b a c`; now `[aa] a`=2 and `a b`=2 tie, and the tie goes to
/// the smaller pair `(97, 98)` → merge `a b` (257). Word `[aa][ab] d [aa][ab] a c`; the top
/// pair `[aa][ab]`=2 → merge (258). Result: `X d X a c`.
#[test]
fn known_merges_wikipedia_example() {
    let tok = train(&["aaabdaaabac"], 256 + 3, &[]);
    assert_eq!(
        tok.merges(),
        &[
            Merge {
                left: A,
                right: A,
                id: 256
            },
            Merge {
                left: A,
                right: B,
                id: 257
            },
            Merge {
                left: 256,
                right: 257,
                id: 258
            },
        ]
    );
    assert_eq!(
        tok.encode("aaabdaaabac"),
        vec![258, b'd' as u32, 258, A, b'c' as u32]
    );
    assert_eq!(tok.token_bytes(258), Some(&b"aaab"[..]));
}

#[test]
fn merges_never_cross_pretoken_boundaries() {
    // " the" is one pre-token; "e t" never occurs inside a pre-token, only across one.
    let tok = train(&["the the the the"], 256 + 10, &[]);
    for m in tok.merges() {
        let bytes = tok.token_bytes(m.id).unwrap();
        assert!(
            !bytes[1..].contains(&b' '),
            "merge crosses a word boundary: {bytes:?}"
        );
    }
    assert_eq!(tok.encode(" the").len(), 1);
}

#[test]
fn training_is_deterministic() {
    let mut rng = common::Rng::new(99);
    let corpus: Vec<String> = (0..2000)
        .map(|_| common::random_string(&mut rng, 80))
        .collect();
    let a = train(&corpus, 256 + 500, &["<|endoftext|>"]);
    let b = train(&corpus, 256 + 500, &["<|endoftext|>"]);
    assert_eq!(a.merges(), b.merges());
    // A different thread count changes the map-reduce schedule but not the result.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let c = pool.install(|| train(&corpus, 256 + 500, &["<|endoftext|>"]));
    assert_eq!(a.merges(), c.merges());
    assert_eq!(a.to_json(), c.to_json());
}

#[test]
fn special_tokens_are_excluded_from_merges_and_encoded_whole() {
    let text = "hello<|endoftext|>hello<|endoftext|>hello<|endoftext|>";
    let (tok, stats) = train_with_stats(&[text], 256 + 20, &["<|endoftext|>"]);
    let eot = tok.special_token_id("<|endoftext|>").unwrap();
    assert_eq!(eot as usize, tok.vocab_size() - 1);
    for m in tok.merges() {
        let b = tok.token_bytes(m.id).unwrap();
        assert!(!b.contains(&b'<') && !b.contains(&b'|'), "{b:?}");
    }
    assert_eq!(stats.total_words, 3);
    let ids = tok.encode(text);
    assert_eq!(ids.iter().filter(|&&i| i == eot).count(), 3);
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

#[test]
fn stops_early_when_corpus_has_no_more_pairs() {
    let (tok, stats) = train_with_stats(&["ab"], 256 + 100, &[]);
    assert_eq!(stats.merges, 1);
    assert_eq!(tok.vocab_size(), 257);
}

#[test]
fn save_and_load_round_trip() {
    let mut rng = common::Rng::new(5);
    let corpus: Vec<String> = (0..300)
        .map(|_| common::random_string(&mut rng, 50))
        .collect();
    let tok = train(&corpus, 256 + 200, &["<|endoftext|>", "<|pad|>"]);
    let path = std::env::temp_dir().join(format!("ferrite-tok-test-{}.json", std::process::id()));
    tok.save(&path).unwrap();
    let back = Tokenizer::load(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(back.merges(), tok.merges());
    assert_eq!(back.special_tokens(), tok.special_tokens());
    for t in &corpus {
        assert_eq!(back.encode(t), tok.encode(t));
    }
}

#[test]
fn rejects_corrupt_json() {
    let tok = train(&["aaabdaaabac"], 256 + 3, &[]);
    let bad = tok.to_json().replace("[256,257,258]", "[257,256,258]");
    assert!(Tokenizer::from_json(&bad).is_err());
    assert!(Tokenizer::from_json("{}").is_err());
}
