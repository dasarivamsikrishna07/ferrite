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
    let tok = train(&["aaabdaaabac"], 256 + 3, &[]).unwrap();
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
    let tok = train(&["the the the the"], 256 + 10, &[]).unwrap();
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
    let a = train(&corpus, 256 + 500, &["<|endoftext|>"]).unwrap();
    let b = train(&corpus, 256 + 500, &["<|endoftext|>"]).unwrap();
    assert_eq!(a.merges(), b.merges());
    // A different thread count changes the map-reduce schedule but not the result.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let c = pool.install(|| train(&corpus, 256 + 500, &["<|endoftext|>"]).unwrap());
    assert_eq!(a.merges(), c.merges());
    assert_eq!(a.to_json(), c.to_json());
}

#[test]
fn special_tokens_are_excluded_from_merges_and_encoded_whole() {
    let text = "hello<|endoftext|>hello<|endoftext|>hello<|endoftext|>";
    let (tok, stats) = train_with_stats(&[text], 256 + 20, &["<|endoftext|>"]).unwrap();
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
    let (tok, stats) = train_with_stats(&["ab"], 256 + 100, &[]).unwrap();
    assert_eq!(stats.merges, 1);
    assert_eq!(tok.vocab_size(), 257);
}

#[test]
fn save_and_load_round_trip() {
    let mut rng = common::Rng::new(5);
    let corpus: Vec<String> = (0..300)
        .map(|_| common::random_string(&mut rng, 50))
        .collect();
    let tok = train(&corpus, 256 + 200, &["<|endoftext|>", "<|pad|>"]).unwrap();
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
    let tok = train(&["aaabdaaabac"], 256 + 3, &[]).unwrap();
    let bad = tok.to_json().replace("[256,257,258]", "[257,256,258]");
    assert!(Tokenizer::from_json(&bad).is_err());
    assert!(Tokenizer::from_json("{}").is_err());
}

/// Runs `f` on another thread and fails the test if it does not finish within 10 s (the audit's
/// empty-special-token probe hung forever instead of returning).
fn within_10s<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()).ok());
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("did not return within 10 s (hang?)")
}

#[test]
fn empty_special_token_is_rejected_promptly() {
    let err = within_10s(|| train(&["hello"], 258, &[""]).err())
        .expect("an empty special token must be an error");
    assert!(err.to_string().contains("empty"), "{err}");
    let err = within_10s(|| train_with_stats(&["hello"], 300, &["<|a|>", ""]).err())
        .expect("an empty special token must be an error");
    assert!(err.to_string().contains("empty"), "{err}");
}

#[test]
fn duplicate_special_token_is_rejected() {
    let err = train(&["hello"], 300, &["<|eot|>", "<|eot|>"])
        .expect_err("a repeated special token must be an error");
    assert!(err.to_string().contains("twice"), "{err}");
}

#[test]
fn too_small_vocab_is_an_error_not_a_panic() {
    assert!(train(&["hello"], 255, &[]).is_err());
    assert!(train(&["hello"], 256, &["<|eot|>"]).is_err());
    assert!(train(&["hello"], 257, &["<|eot|>"]).is_ok());
}

#[test]
fn from_parts_rejects_empty_and_duplicate_specials() {
    let base: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut with_empty = base.clone();
    with_empty.push(Vec::new());
    let err = within_10s(move || {
        Tokenizer::from_parts(with_empty, vec![], vec![(String::new(), 256)]).err()
    })
    .expect("empty special must be rejected");
    assert!(err.to_string().contains("empty"), "{err}");

    let mut dup = base.clone();
    dup.push(b"<|x|>".to_vec());
    dup.push(b"<|x|>".to_vec());
    let err = Tokenizer::from_parts(
        dup,
        vec![],
        vec![("<|x|>".into(), 256), ("<|x|>".into(), 257)],
    )
    .expect_err("duplicate special must be rejected");
    assert!(err.to_string().contains("twice"), "{err}");

    // the JSON loader goes through from_parts, so an empty special in a file is rejected too
    let tok = train(&["aaabdaaabac"], 256 + 3 + 1, &["<|e|>"]).unwrap();
    let bad = tok.to_json().replace("\"<|e|>\"", "\"\"");
    assert!(within_10s(move || Tokenizer::from_json(&bad).is_err()));
}

#[test]
fn split_specials_ignores_empty_strings() {
    let specials = vec![(String::new(), 1u32), ("<|e|>".to_string(), 2)];
    let segs = within_10s(move || {
        let mut out = Vec::new();
        ferrite_tok::pretok::split_specials("ab<|e|>c", &specials, |s| out.push(format!("{s:?}")));
        out
    });
    assert_eq!(segs, ["Text(\"ab\")", "Special(2)", "Text(\"c\")"]);
}
