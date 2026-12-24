//! Exact-match tests against OpenAI's GPT-2 tokenizer.
//!
//! `testdata/expected_gpt2.json` was generated with `tiktoken.get_encoding("gpt2")` (see the
//! README for the script). The vocabulary files are committed under `testdata/gpt2/` (provenance,
//! licence and SHA-256 in `testdata/README.md`; CI verifies the checksums), so these tests run on CI
//! and fail, rather than skip, if the files are missing.

mod common;

use serde_json::Value;

fn expected_cases() -> Vec<(String, Vec<u32>)> {
    let raw = std::fs::read_to_string(common::testdata().join("expected_gpt2.json")).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let text = c["text"].as_str().unwrap().to_string();
            let ids = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i.as_u64().unwrap() as u32)
                .collect();
            (text, ids)
        })
        .collect()
}

#[test]
fn gpt2_vocab_shape() {
    let tok = common::gpt2();
    assert_eq!(tok.vocab_size(), 50257);
    assert_eq!(tok.merges().len(), 50000);
    assert_eq!(tok.special_token_id("<|endoftext|>"), Some(50256));
    // "Ġthe" is GPT-2 token 262.
    assert_eq!(tok.token_bytes(262), Some(&b" the"[..]));
}

#[test]
fn gpt2_matches_tiktoken_exactly() {
    let tok = common::gpt2();
    let cases = expected_cases();
    assert!(cases.len() >= 20);
    let mut failures = Vec::new();
    for (text, want) in &cases {
        let got = tok.encode(text);
        if &got != want {
            failures.push(format!("{text:?}\n  got  {got:?}\n  want {want:?}"));
        }
        assert_eq!(&tok.decode(&got).unwrap(), text);
    }
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn gpt2_encode_ordinary_does_not_emit_special() {
    let tok = common::gpt2();
    let ids = tok.encode_ordinary("<|endoftext|>");
    assert!(!ids.contains(&50256));
    assert_eq!(tok.decode(&ids).unwrap(), "<|endoftext|>");
}

#[test]
fn gpt2_round_trips_random_unicode() {
    let tok = common::gpt2();
    let mut rng = common::Rng::new(0x6770_7432);
    let texts: Vec<String> = (0..2000)
        .map(|_| common::random_string(&mut rng, 40))
        .collect();
    let encoded = tok.encode_batch(&texts);
    for (t, ids) in texts.iter().zip(&encoded) {
        assert_eq!(&tok.decode(ids).unwrap(), t);
        assert_eq!(ids, &tok.encode(t), "batch and single encode agree");
    }
}

#[test]
fn gpt2_json_round_trip() {
    let tok = common::gpt2();
    let back = ferrite_tok::Tokenizer::from_json(&tok.to_json()).unwrap();
    for (text, want) in expected_cases() {
        assert_eq!(back.encode(&text), want);
    }
}
