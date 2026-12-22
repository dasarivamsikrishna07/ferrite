//! The KV-cache inference path against the full (autograd) forward.

use ferrite_nn::{Config, Gpt, KvCache};

/// Small: every loop of the cached path runs on the calling thread.
fn model() -> Gpt {
    let cfg = Config {
        vocab_size: 300,
        ctx_len: 64,
        n_embd: 128,
        n_head: 4,
        n_layer: 3,
    };
    Gpt::new(cfg, 7)
}

/// Wide enough (MLP 512×2048, head 2048×512, 48² × 512 attention prefill) that the parallel
/// branches run too: column-split matvec, parallel heads, parallel output head.
fn wide_model() -> Gpt {
    let cfg = Config {
        vocab_size: 2048,
        ctx_len: 64,
        n_embd: 512,
        n_head: 8,
        n_layer: 1,
    };
    Gpt::new(cfg, 8)
}

fn ids(n: usize, vocab: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 37 + 11) % vocab).collect()
}

/// Worst |cached − full| / max(|full|, 1e-3) over all elements, and how many differ at all.
fn compare(cached: &[f32], full: &[f32]) -> (f32, usize) {
    assert_eq!(cached.len(), full.len());
    let mut worst = 0.0f32;
    let mut differ = 0;
    for (&a, &b) in cached.iter().zip(full) {
        assert!(a.is_finite(), "non-finite cached logit");
        if a != b {
            differ += 1;
        }
        worst = worst.max((a - b).abs() / b.abs().max(1e-3));
    }
    (worst, differ)
}

#[test]
fn cached_logits_match_full_forward_at_every_position() {
    check_logits(&model());
    check_logits(&wide_model());
}

fn check_logits(m: &Gpt) {
    let (t, v) = (48, m.cfg.vocab_size);
    let seq = ids(t, v);
    let full = ferrite_core::no_grad(|| m.forward(&seq, 1, t).to_vec());

    // three ways through the cache: one prefill, one token at a time, and a prefill then singles
    // (the prefill uses the shared row-blocked matmul, single tokens the column-split one)
    let mut c = KvCache::new(&m.cfg);
    let all_at_once = m.forward_cached(&seq, &mut c);
    assert_eq!(c.len(), t);

    let mut c = KvCache::new(&m.cfg);
    let mut one_by_one = Vec::new();
    for &id in &seq {
        one_by_one.extend(m.forward_cached(&[id], &mut c));
    }

    let mut c = KvCache::new(&m.cfg);
    let mut mixed = m.forward_cached(&seq[..7], &mut c);
    mixed.extend(m.forward_cached(&seq[7..9], &mut c));
    for &id in &seq[9..] {
        mixed.extend(m.forward_cached(&[id], &mut c));
    }

    for (name, got) in [
        ("prefill", &all_at_once),
        ("one token at a time", &one_by_one),
        ("prefill 7 + 2 + singles", &mixed),
    ] {
        let (worst, differ) = compare(got, &full);
        eprintln!(
            "n_embd {}: {name}: worst relative error {worst:.2e}, {differ} of {} logits not bit-identical",
            m.cfg.n_embd,
            full.len()
        );
        assert!(worst <= 1e-5, "{name}: relative error {worst}");
    }

    // last-position-only variant
    let mut c = KvCache::new(&m.cfg);
    let last = m.next_logits(&seq, &mut c);
    let (worst, _) = compare(&last, &full[(t - 1) * v..]);
    assert!(worst <= 1e-5);
}

#[test]
fn cached_generate_gives_identical_tokens() {
    let m = model();
    let prompt = ids(5, m.cfg.vocab_size);
    // greedy, then sampled (same RNG stream), each running well past the 64-token context so the
    // sliding-window re-prefill path is exercised too
    for (temperature, top_k) in [(0.0, 1), (0.8, 20), (1.0, 300)] {
        let fast = m.generate(&prompt, 80, temperature, top_k, 3);
        let slow = m.generate_uncached(&prompt, 80, temperature, top_k, 3);
        assert_eq!(fast.len(), 85);
        assert_eq!(fast, slow, "temperature {temperature}, top-k {top_k}");
    }
    assert_eq!(m.generate(&prompt, 0, 0.0, 1, 0), prompt);

    let w = wide_model();
    let prompt = ids(48, w.cfg.vocab_size);
    assert_eq!(
        w.generate(&prompt, 24, 0.0, 1, 0),
        w.generate_uncached(&prompt, 24, 0.0, 1, 0)
    );
}

#[test]
fn prompt_longer_than_context_uses_last_window() {
    let m = model();
    let prompt = ids(100, m.cfg.vocab_size);
    assert_eq!(
        m.generate(&prompt, 6, 0.0, 1, 0),
        m.generate_uncached(&prompt, 6, 0.0, 1, 0)
    );
}

#[test]
#[should_panic(expected = "exceeds context")]
fn cache_refuses_to_overflow_context() {
    let m = model();
    let mut c = KvCache::new(&m.cfg);
    m.forward_cached(&ids(60, 300), &mut c);
    assert_eq!(c.remaining(), 4);
    m.forward_cached(&ids(5, 300), &mut c);
}
