//! Seeded property tests: pre-tokenizer equivalence and decode(encode(x)) == x.

mod common;

use common::{Rng, random_string};
use ferrite_tok::{PreTokenizer, train};

#[test]
fn fast_pretokenizer_matches_exact_gpt2_regex() {
    let p = PreTokenizer::new();
    let mut rng = Rng::new(42);
    for i in 0..20_000 {
        let s = random_string(&mut rng, 30);
        let fast = p.split(&s);
        let reference = p.split_reference(&s);
        assert_eq!(fast, reference, "case {i}: {s:?}");
        assert_eq!(fast.concat(), s);
    }
}

#[test]
fn trained_tokenizer_round_trips_random_unicode() {
    let mut rng = Rng::new(7);
    let corpus: Vec<String> = (0..500).map(|_| random_string(&mut rng, 60)).collect();
    let tok = train(&corpus, 256 + 300, &["<|endoftext|>"]).unwrap();
    for _ in 0..5000 {
        let s = random_string(&mut rng, 50);
        let ids = tok.encode(&s);
        assert_eq!(tok.decode(&ids).unwrap(), s);
        let ids = tok.encode_ordinary(&s);
        assert_eq!(tok.decode(&ids).unwrap(), s);
    }
}
