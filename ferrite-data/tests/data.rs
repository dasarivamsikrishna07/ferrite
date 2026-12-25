//! Shards, manifests, the streaming builder, train/val splits and the sampler, on small
//! synthetic corpora (no downloads).

use std::fs;
use std::path::{Path, PathBuf};

use ferrite_data::shard::{ShardReader, ShardWriter};
use ferrite_data::{BuildOptions, Dataset, Dtype, Manifest, Sampler, SamplerState, Which, build};
use ferrite_tok::Tokenizer;

const EOT: &str = "<|endoftext|>";

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrite-data-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// Distinct, deterministic documents (doc i mentions its own number, so all differ).
fn docs(n: usize) -> Vec<String> {
    let words = [
        "the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "happy", "Lily", "Tom",
    ];
    let mut s = 12345u64;
    (0..n)
        .map(|i| {
            let len = 5 + (i * 7) % 23;
            let mut d = format!("Story {i}:");
            for _ in 0..len {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                d.push(' ');
                d.push_str(words[(s % words.len() as u64) as usize]);
            }
            d.push_str(".\nThe end é.");
            d
        })
        .collect()
}

/// The TinyStories layout: documents separated by a line holding `<|endoftext|>`.
fn corpus(docs: &[String]) -> String {
    let mut s = String::new();
    for d in docs {
        s.push_str(d);
        s.push('\n');
        s.push_str(EOT);
        s.push('\n');
    }
    s
}

fn tokenizer(docs: &[String], vocab: usize) -> Tokenizer {
    ferrite_tok::train(docs, vocab, &[EOT]).unwrap()
}

/// Split a token stream at EOS and decode every document.
fn decode_docs(tok: &Tokenizer, ids: &[u32], eos: u32) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for &i in ids {
        if i == eos {
            out.push(tok.decode(&cur).unwrap());
            cur.clear();
        } else {
            cur.push(i);
        }
    }
    assert!(cur.is_empty(), "stream must end with EOS");
    out
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, text).unwrap();
    p
}

#[test]
fn shard_round_trip_u16_and_u32() {
    let dir = tmp("shard");
    for (dtype, ids) in [
        (Dtype::U16, vec![0u32, 1, 65535, 300, 7]),
        (Dtype::U32, vec![0u32, 70_000, u32::MAX, 5]),
    ] {
        let name = format!("{}.bin", dtype.name());
        let mut w = ShardWriter::create(&dir, &name, dtype).unwrap();
        w.push(&ids[..2]).unwrap();
        w.push(&ids[2..]).unwrap();
        let info = w.finish().unwrap();
        assert_eq!(info.tokens, ids.len() as u64);
        assert!(
            !dir.join(format!("{name}.tmp")).exists(),
            "tmp file renamed away"
        );
        let r = ShardReader::open(&dir.join(&name), dtype, ids.len() as u64).unwrap();
        assert_eq!(r.read_all().unwrap(), ids);
        let mut part = Vec::new();
        r.read(1, 2, &mut part).unwrap();
        assert_eq!(part, ids[1..3]);
        assert!(
            r.read(3, 5, &mut part).is_err(),
            "read past the end is an error"
        );
        assert_eq!(r.payload_sha256().unwrap(), info.sha256);
        let len = fs::metadata(dir.join(&name)).unwrap().len();
        assert_eq!(len, 32 + (ids.len() * dtype.bytes()) as u64);
    }
    // a u16 shard refuses ids that do not fit, instead of truncating them
    let mut w = ShardWriter::create(&dir, "bad.bin", Dtype::U16).unwrap();
    let e = w.push(&[1, 65536]).unwrap_err();
    assert!(e.0.contains("does not fit a u16"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn build_round_trips_documents_across_shards() {
    let dir = tmp("build");
    let d = docs(60);
    let tok = tokenizer(&d, 300);
    let eos = tok.special_token_id(EOT).unwrap();
    let train_p = write(&dir, "train.txt", &corpus(&d[..50]));
    let val_p = write(&dir, "val.txt", &corpus(&d[50..]));
    let mut o = BuildOptions::new(&train_p);
    o.val_input = Some(val_p);
    o.shard_tokens = 97; // many shards, documents spanning shard boundaries
    let out = dir.join("ds");
    let r = build(&tok, &o, &out).unwrap();
    let m = &r.manifest;
    assert_eq!(m.dtype, Dtype::U16);
    assert_eq!((m.train.documents, m.val.documents), (50, 10));
    assert!(m.train.shards.len() > 3, "{} shards", m.train.shards.len());
    assert!(
        m.train.shards[..m.train.shards.len() - 1]
            .iter()
            .all(|s| s.tokens == 97)
    );

    let ds = Dataset::open(&out).unwrap();
    ds.verify().unwrap();
    assert_eq!(
        ds.manifest, *m,
        "the saved manifest parses back to the same value"
    );
    let tok2 = ds.tokenizer().unwrap();
    let train = ds.split(Which::Train).read_all().unwrap();
    let val = ds.split(Which::Val).read_all().unwrap();
    assert_eq!(train.len() as u64, m.train.tokens);
    assert_eq!(decode_docs(&tok2, &train, eos), d[..50]);
    assert_eq!(decode_docs(&tok2, &val, eos), d[50..]);
    // each document is exactly its ordinary encoding + EOS
    let mut expect = Vec::new();
    for doc in &d[..50] {
        expect.extend(tok.encode_ordinary(doc));
        expect.push(eos);
    }
    assert_eq!(train, expect);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn block_size_does_not_change_the_shards() {
    let dir = tmp("blocks");
    let d = docs(200);
    let tok = tokenizer(&d, 320);
    let p = write(&dir, "all.txt", &corpus(&d));
    let mut hashes = Vec::new();
    for (i, block) in [1usize << 10, 4 << 10, 64 << 20].into_iter().enumerate() {
        let mut o = BuildOptions::new(&p);
        o.val_every = 7;
        o.block_bytes = block;
        let m = build(&tok, &o, &dir.join(format!("ds{i}")))
            .unwrap()
            .manifest;
        hashes.push((
            m.train.shards[0].sha256.clone(),
            m.val.shards[0].sha256.clone(),
        ));
    }
    assert!(hashes.windows(2).all(|w| w[0] == w[1]), "{hashes:?}");

    // without a separator: one stream, cut only at safe newlines, identical to encoding it whole
    let text = d.join("\n");
    let p = write(&dir, "stream.txt", &text);
    let v = write(&dir, "stream_val.txt", "Story x: the cat.\nThe end.");
    for block in [1usize << 10, 64 << 20] {
        let mut o = BuildOptions::new(&p);
        o.separator = None;
        o.eos_token = None;
        o.val_input = Some(v.clone());
        o.block_bytes = block;
        let out = dir.join(format!("stream{block}"));
        build(&tok, &o, &out).unwrap();
        let ids = Dataset::open(&out)
            .unwrap()
            .split(Which::Train)
            .read_all()
            .unwrap();
        assert_eq!(ids, tok.encode_ordinary(&text), "block {block}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn val_every_holds_out_exactly_every_nth_document() {
    let dir = tmp("split");
    let d = docs(100);
    let tok = tokenizer(&d, 300);
    let eos = tok.special_token_id(EOT).unwrap();
    let p = write(&dir, "all.txt", &corpus(&d));
    let mut o = BuildOptions::new(&p);
    o.val_every = 4;
    o.block_bytes = 2 << 10; // document indices must carry across blocks
    let out = dir.join("ds");
    let m = build(&tok, &o, &out).unwrap().manifest;
    assert_eq!((m.train.documents, m.val.documents), (75, 25));
    assert_eq!(m.sources[0].split, "train+val");
    let ds = Dataset::open(&out).unwrap();
    let train = decode_docs(&tok, &ds.split(Which::Train).read_all().unwrap(), eos);
    let val = decode_docs(&tok, &ds.split(Which::Val).read_all().unwrap(), eos);
    let want_val: Vec<String> = d.iter().skip(3).step_by(4).cloned().collect();
    let want_train: Vec<String> = d
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 4 != 3)
        .map(|(_, s)| s.clone())
        .collect();
    assert_eq!(val, want_val);
    assert_eq!(train, want_train);
    assert!(
        train.iter().all(|t| !val.contains(t)),
        "no document in both splits"
    );
    assert_eq!(
        m.train.tokens + m.val.tokens,
        d.iter()
            .map(|s| tok.encode_ordinary(s).len() as u64 + 1)
            .sum::<u64>()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bad_inputs_are_clear_errors() {
    let dir = tmp("badinputs");
    let d = docs(10);
    let tok = tokenizer(&d, 270);
    let p = write(&dir, "all.txt", &corpus(&d));
    let mut o = BuildOptions::new(&p);
    let e = build(&tok, &o, &dir.join("a")).unwrap_err();
    assert!(e.0.contains("no validation data"), "{e}");
    o.val_every = 2;
    o.eos_token = Some("<|nope|>".into());
    let e = build(&tok, &o, &dir.join("b")).unwrap_err();
    assert!(e.0.contains("no special token \"<|nope|>\""), "{e}");
    o.eos_token = Some(EOT.into());
    o.separator = Some(String::new());
    let e = build(&tok, &o, &dir.join("c")).unwrap_err();
    assert!(e.0.contains("must not be empty"), "{e}");
    o.separator = None;
    let e = build(&tok, &o, &dir.join("d")).unwrap_err();
    assert!(e.0.contains("without a separator"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

/// Build a small dataset and return its directory.
fn small_dataset(dir: &Path) -> (PathBuf, Tokenizer) {
    let d = docs(40);
    let tok = tokenizer(&d, 290);
    let p = write(dir, "all.txt", &corpus(&d));
    let mut o = BuildOptions::new(&p);
    o.val_every = 5;
    o.shard_tokens = 200;
    let out = dir.join("ds");
    build(&tok, &o, &out).unwrap();
    (out, tok)
}

#[test]
fn manifest_and_shard_validation_errors() {
    let dir = tmp("validate");
    let (ds_dir, tok) = small_dataset(&dir);
    let manifest_p = ds_dir.join("manifest.json");
    let good = fs::read_to_string(&manifest_p).unwrap();
    let m = Manifest::from_json(&good).unwrap();

    // a different tokenizer
    let other = tokenizer(&docs(40), 291);
    let e = m.check_tokenizer(&other).unwrap_err();
    assert!(e.0.contains("tokenizer mismatch"), "{e}");
    m.check_tokenizer(&tok).unwrap();

    let with = |from: &str, to: &str| -> String {
        assert!(good.contains(from), "{from} not in manifest");
        let bad = good.replacen(from, to, 1);
        fs::write(&manifest_p, &bad).unwrap();
        let e = Dataset::open(&ds_dir).err().expect("must fail").0;
        fs::write(&manifest_p, &good).unwrap();
        e
    };
    // wrong dtype: the shards say u16
    let e = with("\"dtype\": \"u16\"", "\"dtype\": \"u32\"");
    assert!(
        e.contains("shard stores u16 tokens, the manifest says u32"),
        "{e}"
    );
    let e = with("\"dtype\": \"u16\"", "\"dtype\": \"i8\"");
    assert!(e.contains("unknown dtype \"i8\""), "{e}");
    // vocab larger than the dtype can hold
    let e = with(
        &format!("\"vocab_size\": {}", m.vocab_size),
        "\"vocab_size\": 70000",
    );
    assert!(e.contains("does not fit dtype u16"), "{e}");
    // malformed hash
    let sha = &m.train.shards[0].sha256;
    let e = with(sha, "abc");
    assert!(e.contains("not 64 lowercase hex"), "{e}");
    // token counts that do not add up
    let mut v: serde_json::Value = serde_json::from_str(&good).unwrap();
    v["splits"]["train"]["tokens"] = (m.train.tokens + 1).into();
    let e = Manifest::from_json(&v.to_string()).unwrap_err();
    assert!(e.0.contains("shards hold"), "{e}");
    let e = with("\"version\": 1", "\"version\": 9");
    assert!(e.contains("version Some(9)"), "{e}");
    // path traversal in a shard name
    let e = with("\"file\": \"train_000000.bin\"", "\"file\": \"../x.bin\"");
    assert!(e.contains("plain file name"), "{e}");

    // a wrong shard hash in the manifest: open succeeds (headers fine), verify catches it
    let flipped: String = sha
        .chars()
        .map(|c| if c == '0' { '1' } else { '0' })
        .collect();
    fs::write(&manifest_p, good.replacen(sha.as_str(), &flipped, 1)).unwrap();
    let e = Dataset::open(&ds_dir).unwrap().verify().unwrap_err();
    assert!(e.0.contains("payload sha256"), "{e}");
    fs::write(&manifest_p, &good).unwrap();

    // corrupt payload byte
    let shard = ds_dir.join(&m.train.shards[0].file);
    let orig = fs::read(&shard).unwrap();
    let mut bytes = orig.clone();
    bytes[40] ^= 0xff;
    fs::write(&shard, &bytes).unwrap();
    let e = Dataset::open(&ds_dir).unwrap().verify().unwrap_err();
    assert!(e.0.contains("corrupt"), "{e}");
    // truncated shard
    fs::write(&shard, &orig[..orig.len() - 2]).unwrap();
    let e = Dataset::open(&ds_dir).err().expect("truncated").0;
    assert!(e.contains("truncated"), "{e}");
    // not a shard at all
    fs::write(&shard, b"hello, this is not a shard file at all").unwrap();
    let e = Dataset::open(&ds_dir).err().expect("bad magic").0;
    assert!(e.contains("bad magic"), "{e}");
    fs::write(&shard, &orig).unwrap();
    Dataset::open(&ds_dir).unwrap().verify().unwrap();

    // tokenizer file swapped
    fs::write(ds_dir.join("tokenizer.json"), other.to_json()).unwrap();
    let ds = Dataset::open(&ds_dir).unwrap();
    assert!(ds.verify().unwrap_err().0.contains("tokenizer.json"));
    assert!(ds.tokenizer().unwrap_err().0.contains("tokenizer mismatch"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sampler_is_deterministic_resumable_and_microbatch_invariant() {
    let dir = tmp("sampler");
    let (ds_dir, _) = small_dataset(&dir);
    let ds = Dataset::open(&ds_dir).unwrap();
    let data = ds.split(Which::Train);
    let shards = data.shard_tokens();
    let window = 9;
    let a = Sampler::new(&shards, window, 7).unwrap();
    let b = Sampler::new(&shards, window, 7).unwrap(); // "after a restart"
    let c = Sampler::new(&shards, window, 8).unwrap();
    let all = data.read_all().unwrap();
    let mut differs = false;
    for step in 0..50u64 {
        let (x, y) = a.batch(data, step, 0, 8).unwrap();
        assert_eq!((x.clone(), y.clone()), b.batch(data, step, 0, 8).unwrap());
        // micro-batches of 2 rows give the same rows as one batch of 8
        let mut xm = Vec::new();
        for m in 0..4 {
            xm.extend(a.batch(data, step, m * 2, 2).unwrap().0);
        }
        assert_eq!(xm, x);
        // targets are inputs shifted by one, inside one shard
        for r in 0..8 {
            let (shard, off) = a.position(step, r);
            assert!(off + window as u64 <= shards[shard]);
            let base: u64 = shards[..shard].iter().sum::<u64>() + off;
            let w = &all[base as usize..base as usize + window];
            let row = r as usize * (window - 1);
            assert!(
                x[row..row + window - 1]
                    .iter()
                    .zip(&w[..window - 1])
                    .all(|(&p, &q)| p == q as usize)
            );
            assert!(
                y[row..row + window - 1]
                    .iter()
                    .zip(&w[1..])
                    .all(|(&p, &q)| p == q as usize)
            );
        }
        differs |= c.batch(data, step, 0, 8).unwrap().0 != x;
    }
    assert!(differs, "a different seed gives different windows");

    // resume from a saved state = the same stream
    let st = SamplerState { seed: 7, step: 23 };
    assert_eq!(SamplerState::decode(&st.encode()).unwrap(), st);
    assert!(SamplerState::decode("7").is_err());
    let resumed = Sampler::new(&shards, window, st.seed).unwrap();
    for step in st.step..st.step + 5 {
        assert_eq!(resumed.position(step, 3), a.position(step, 3));
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sampler_covers_every_start_including_the_last() {
    // shards of 5, 2 (shorter than a window: no starts) and 4 tokens, window 3
    let s = Sampler::new(&[5, 2, 4], 3, 1).unwrap();
    assert_eq!(s.num_windows(), 3 + 2);
    let mut seen = std::collections::BTreeSet::new();
    for step in 0..400 {
        let p = s.position(step, 0);
        assert!(p.0 != 1, "the short shard has no window");
        seen.insert(p);
    }
    let want: std::collections::BTreeSet<_> = [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1)]
        .into_iter()
        .collect();
    assert_eq!(seen, want);
    let e = Sampler::new(&[2, 2], 3, 1).unwrap_err();
    assert!(e.0.contains("no shard holds a full window"), "{e}");
}
