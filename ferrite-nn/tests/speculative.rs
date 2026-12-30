//! Speculative decoding ([`ferrite_nn::speculative`]): greedy output token-for-token equal to the
//! target's own greedy decoding (f32 and quantized models in every combination, drafts of other
//! shapes and context lengths, the sliding window, stop tokens, repetition penalty), the sampled
//! output distribution equal to the target's (chi-square against exact probabilities), KV-cache
//! rollback, counters and errors.

use ferrite_nn::quant::{Bits, QuantGpt, QuantSpec};
use ferrite_nn::sampling::{apply_repetition_penalty, filtered_distribution};
use ferrite_nn::{
    Arch, BatchKvCache, Config, Decoder, FinishReason, GenerateError, Gpt, KvCache, Module,
    SamplingConfig, generation, speculative,
};

fn cfg(vocab: usize, ctx: usize, embd: usize, layers: usize, arch: Arch) -> Config {
    Config {
        vocab_size: vocab,
        ctx_len: ctx,
        n_embd: embd,
        n_head: 4,
        n_layer: layers,
        arch,
    }
}

fn llama_gqa() -> Arch {
    Arch {
        n_kv_head: Some(2),
        ..Arch::LLAMA
    }
}

/// The target: Llama-style with GQA, vocab 300, context 48.
fn target() -> Gpt {
    Gpt::new(cfg(300, 48, 64, 2, llama_gqa()), 9)
}

fn ids(n: usize, salt: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 37 + 11 + salt * 101) % 300).collect()
}

fn greedy(n: usize) -> SamplingConfig {
    SamplingConfig::greedy(n)
}

/// Speculative greedy output equals plain greedy output of `t`, for several prompts and k.
/// Returns the summed counters.
fn assert_greedy_equal(
    t: &dyn Decoder,
    d: &dyn Decoder,
    sc: &SamplingConfig,
    ks: &[usize],
) -> speculative::SpecStats {
    let mut total = speculative::SpecStats::default();
    for (salt, plen) in [(0, 1), (1, 5), (2, 17)] {
        let prompt = ids(plen, salt);
        let want = generation::generate_with(t, &prompt, sc).unwrap();
        for &k in ks {
            let (got, st) = speculative::generate(t, d, &prompt, sc, k).unwrap();
            assert_eq!(got, want, "prompt {plen} tokens, k {k}");
            assert!(st.accepted <= st.drafted);
            assert!(st.rounds + st.plain_steps <= got.tokens.len() + 1);
            total.rounds += st.rounds;
            total.drafted += st.drafted;
            total.accepted += st.accepted;
            total.plain_steps += st.plain_steps;
            total.target_calls += st.target_calls;
            total.draft_calls += st.draft_calls;
        }
    }
    total
}

const KS: &[usize] = &[1, 2, 3, 5, 8];

/// A random model that disagrees with [`target`]. (Two random-init models with tied embeddings
/// tend to agree: each mostly predicts its input token again, the output head being the
/// embedding table. Flipping the signs of half the final norm's gains breaks that.)
fn contrary_draft(ctx: usize) -> Gpt {
    let d = Gpt::new(cfg(300, ctx, 32, 1, Arch::LLAMA), 3);
    for (name, p) in d.named_parameters() {
        if name.starts_with("lnf") {
            p.update_data(|w| {
                for (j, x) in w.iter_mut().enumerate() {
                    if j % 2 == 1 {
                        *x = -*x;
                    }
                }
            });
        }
    }
    d
}

#[test]
fn greedy_equals_target_greedy_with_a_random_draft() {
    let t = target();
    // different weights, depth and width: proposals are mostly rejected
    let d = contrary_draft(48);
    let st = assert_greedy_equal(&t, &d, &greedy(20), KS);
    assert!(st.drafted > 0 && st.accepted < st.drafted, "{st:?}");
}

#[test]
fn greedy_self_draft_accepts_everything() {
    let t = target();
    // the target drafting for itself: its one-row decode logits are bit-identical to the rows of
    // the verification pass, so every proposal is accepted (and every round gets a bonus token)
    let st = assert_greedy_equal(&t, &t, &greedy(20), KS);
    assert!(st.drafted > 0);
    assert_eq!(st.accepted, st.drafted, "{st:?}");
}

#[test]
fn greedy_equals_target_greedy_for_quantized_models_in_every_combination() {
    let t = target();
    let q8 = QuantGpt::quantize(&t, QuantSpec::new(Bits::Int8)).unwrap();
    let q4 = QuantGpt::quantize(&t, QuantSpec::new(Bits::Int4)).unwrap();
    let other = contrary_draft(48);
    let other4 = QuantGpt::quantize(&other, QuantSpec::new(Bits::Int4)).unwrap();
    let models: [(&str, &dyn Decoder); 5] = [
        ("f32", &t),
        ("int8", &q8),
        ("int4", &q4),
        ("other f32", &other),
        ("other int4", &other4),
    ];
    for (tn, tm) in &models[..3] {
        for (dn, dm) in &models {
            let st = assert_greedy_equal(*tm, *dm, &greedy(16), &[1, 4]);
            eprintln!(
                "target {tn}, draft {dn}: acceptance {:.3} ({}/{})",
                st.acceptance_rate(),
                st.accepted,
                st.drafted
            );
            if tn == dn {
                assert_eq!(st.accepted, st.drafted, "{tn} drafting for itself");
            }
        }
    }
    // an INT4 copy of the target agrees with it often, but this test only needs it to be valid
}

#[test]
fn greedy_equal_with_penalty_stop_tokens_and_gpt2_arch() {
    let t = Gpt::new(cfg(300, 48, 64, 2, Arch::GPT2), 7);
    let d = QuantGpt::quantize(&t, QuantSpec::new(Bits::Int4)).unwrap();
    let mut sc = greedy(24);
    sc.repetition_penalty = 1.3;
    assert_greedy_equal(&t, &d, &sc, KS);
    // stop at a token plain greedy produces mid-way
    let prompt = ids(4, 3);
    let plain = generation::generate_with(&t, &prompt, &greedy(24)).unwrap();
    let stop = plain.tokens[7];
    let mut sc = greedy(24);
    sc.stop_tokens = vec![stop];
    let want = generation::generate_with(&t, &prompt, &sc).unwrap();
    assert_eq!(want.finish, FinishReason::Stop(stop));
    for k in KS {
        let (got, _) = speculative::generate(&t, &d, &prompt, &sc, *k).unwrap();
        assert_eq!(got, want, "k {k}");
    }
}

#[test]
fn greedy_equal_past_the_context_and_with_a_shorter_draft_context() {
    let t = target(); // ctx 48
    // a draft with a 20-token context: once its window is full the target decodes alone
    let d = contrary_draft(20);
    for (plen, n) in [(10, 60), (45, 10), (60, 5)] {
        let prompt = ids(plen, 4);
        let want = generation::generate_with(&t, &prompt, &greedy(n)).unwrap();
        for k in [1, 3, 6] {
            for draft in [&d as &dyn Decoder, &t] {
                let (got, st) = speculative::generate(&t, draft, &prompt, &greedy(n), k).unwrap();
                assert_eq!(got, want, "prompt {plen}, {n} tokens, k {k}");
                assert!(st.plain_steps > 0, "{st:?}");
            }
        }
    }
}

#[test]
fn streaming_yields_the_same_tokens() {
    let t = target();
    let d = QuantGpt::quantize(&t, QuantSpec::new(Bits::Int4)).unwrap();
    let prompt = ids(6, 1);
    let sc = SamplingConfig {
        temperature: 0.9,
        top_k: 50,
        max_new_tokens: 30,
        seed: 11,
        ..SamplingConfig::default()
    };
    let (whole, st) = speculative::generate(&t, &d, &prompt, &sc, 4).unwrap();
    let mut seen = Vec::new();
    let (cb, st2) =
        speculative::generate_streaming(&t, &d, &prompt, &sc, 4, |tok| seen.push(tok)).unwrap();
    assert_eq!(cb, whole);
    assert_eq!(st, st2);
    assert_eq!(seen, whole.tokens);
    let mut s = speculative::stream(&t, &d, &prompt, &sc, 4).unwrap();
    assert_eq!(s.draft_len(), 4);
    let first: Vec<usize> = s.by_ref().take(5).collect();
    assert_eq!(first, whole.tokens[..5]);
    assert_eq!(s.generated(), &whole.tokens[..5]);
    assert_eq!(s.ids().len(), prompt.len() + 5);
    assert_eq!(s.finish_reason(), None);
    let (rest, _) = s.finish();
    assert_eq!(rest, whole);
    // seeded: the same seed reproduces the run
    assert_eq!(
        speculative::generate(&t, &d, &prompt, &sc, 4).unwrap().0,
        whole
    );
}

#[test]
fn errors() {
    let t = target();
    let d = Gpt::new(cfg(301, 48, 32, 1, Arch::LLAMA), 3);
    let e = speculative::generate(&t, &d, &[1, 2], &greedy(4), 3).unwrap_err();
    assert_eq!(
        e,
        GenerateError::VocabMismatch {
            target: 300,
            draft: 301
        }
    );
    assert!(e.to_string().contains("301"), "{e}");
    assert!(matches!(
        speculative::generate(&t, &t, &[1, 2], &greedy(4), 0),
        Err(GenerateError::Config(_))
    ));
    assert_eq!(
        speculative::generate(&t, &t, &[], &greedy(4), 2).unwrap_err(),
        GenerateError::EmptyPrompt(0)
    );
    assert_eq!(
        speculative::generate(&t, &t, &[300], &greedy(4), 2).unwrap_err(),
        GenerateError::TokenOutOfVocab(0, 300, 300)
    );
    let bad = SamplingConfig {
        top_p: 0.0,
        ..SamplingConfig::default()
    };
    assert!(matches!(
        speculative::generate(&t, &t, &[1], &bad, 2),
        Err(GenerateError::Config(_))
    ));
    // zero new tokens: nothing generated, no model call
    let (g, st) = speculative::generate(&t, &t, &[1, 2], &greedy(0), 2).unwrap();
    assert!(g.tokens.is_empty());
    assert_eq!(g.finish, FinishReason::Length);
    assert_eq!(st.target_calls + st.draft_calls, 0);
}

#[test]
fn kv_cache_truncate_rolls_back_exactly() {
    let t = target();
    let seq = ids(12, 2);
    let v = t.cfg.vocab_size;
    let mut full = KvCache::new(&t.cfg);
    let want = t.forward_cached(&seq, &mut full);
    let mut c = KvCache::new(&t.cfg);
    t.forward_cached(&seq[..9], &mut c);
    c.truncate(20); // past the end: no-op
    assert_eq!(c.len(), 9);
    c.truncate(5);
    assert_eq!(c.len(), 5);
    // rewrite positions 5.. with other tokens, roll back, then the real ones: same bits
    t.forward_cached(&ids(4, 7), &mut c);
    c.truncate(5);
    let got = t.forward_cached(&seq[5..], &mut c);
    let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want[5 * v..]));
    c.truncate(0);
    assert!(c.is_empty());

    let mut b = BatchKvCache::new(&t.cfg, 2);
    t.batch_forward_cached(&[(0, &seq[..8]), (1, &seq[..3])], &mut b);
    b.truncate_row(0, 4);
    assert_eq!((b.row(0).len(), b.row(1).len()), (4, 3));
    let got = t.batch_forward_cached(&[(0, &seq[4..])], &mut b);
    assert_eq!(bits(&got[0]), bits(&want[4 * v..]));
}

// ---------------------------------------------------------------- the sampled distribution

/// A tiny model with a peaked next-token distribution: the tied embedding is scaled up until
/// the most likely first token after `prompt` has probability at least 0.3.
fn peaked(seed: u64, prompt: &[usize]) -> Gpt {
    let m = Gpt::new(cfg(8, 16, 16, 1, Arch::LLAMA), seed);
    for _ in 0..12 {
        let mut c = KvCache::new(&m.cfg);
        let z = m.next_logits(prompt, &mut c);
        let p = filtered_distribution(&z, 1.0, 0, 1.0);
        if p[0].1 >= 0.3 {
            break;
        }
        m.wte
            .weight
            .update_data(|w| w.iter_mut().for_each(|x| *x *= 2.0));
    }
    m
}

/// The sampler's distribution for the token after `history` under `sc` (dense over the vocab).
fn next_dist(m: &dyn Decoder, history: &[usize], sc: &SamplingConfig) -> Vec<f64> {
    let mut c = KvCache::new(m.config());
    let mut z = m.next_logits(history, &mut c);
    apply_repetition_penalty(&mut z, history, sc.repetition_penalty);
    let mut p = vec![0.0f64; m.config().vocab_size];
    for (i, pi) in filtered_distribution(&z, sc.temperature, sc.top_k, sc.top_p) {
        p[i] = pi as f64;
    }
    p
}

/// Exact probability of every pair (first, second) of new tokens.
fn pair_dist(m: &dyn Decoder, prompt: &[usize], sc: &SamplingConfig) -> Vec<f64> {
    let v = m.config().vocab_size;
    let p1 = next_dist(m, prompt, sc);
    let mut out = vec![0.0; v * v];
    for (a, (&pa, row)) in p1.iter().zip(out.chunks_mut(v)).enumerate() {
        if pa == 0.0 {
            continue;
        }
        let mut h = prompt.to_vec();
        h.push(a);
        let p2 = next_dist(m, &h, sc);
        for (o, &pb) in row.iter_mut().zip(&p2) {
            *o = pa * pb;
        }
    }
    out
}

/// Pearson chi-square of `counts` against `probs`, merging cells with expected count < 5 into
/// one; cells of probability 0 must be empty. Returns (statistic, degrees of freedom).
fn chi_square(counts: &[u64], probs: &[f64]) -> (f64, usize) {
    let n: u64 = counts.iter().sum();
    let (mut stat, mut cells) = (0.0, 0usize);
    let (mut small_o, mut small_e) = (0u64, 0.0f64);
    for (i, (&o, &p)) in counts.iter().zip(probs).enumerate() {
        if p == 0.0 {
            assert_eq!(o, 0, "cell {i} has probability 0 but was drawn {o} times");
            continue;
        }
        let e = p * n as f64;
        if e < 5.0 {
            small_o += o;
            small_e += e;
        } else {
            stat += (o as f64 - e).powi(2) / e;
            cells += 1;
        }
    }
    if small_e > 0.0 {
        stat += (small_o as f64 - small_e).powi(2) / small_e;
        cells += 1;
    }
    (stat, cells.saturating_sub(1))
}

/// The chi-square value exceeded with probability 0.001 (Wilson–Hilferty approximation).
fn chi_square_critical(df: usize) -> f64 {
    let (d, z) = (df as f64, 3.090_232);
    d * (1.0 - 2.0 / (9.0 * d) + z * (2.0 / (9.0 * d)).sqrt()).powi(3)
}

fn total_variation(a: &[f64], b: &[f64]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
}

/// The first two tokens of `runs` speculative runs (seeds 0..runs) are distributed as the
/// target's, and measurably not as the draft's.
fn check_distribution(sc: SamplingConfig, k: usize, runs: u64) {
    let prompt = [1, 5, 2];
    let t = peaked(21, &prompt);
    let d = peaked(4, &prompt);
    let v = t.cfg.vocab_size;
    let p = pair_dist(&t, &prompt, &sc);
    let q = pair_dist(&d, &prompt, &sc);
    let tv_models = total_variation(&p, &q);
    assert!(
        tv_models > 0.1,
        "draft too close to the target: TV {tv_models}"
    );

    let mut counts = vec![0u64; v * v];
    let mut st_sum = speculative::SpecStats::default();
    for seed in 0..runs {
        let s = SamplingConfig { seed, ..sc.clone() };
        let (g, st) = speculative::generate(&t, &d, &prompt, &s, k).unwrap();
        assert_eq!(g.tokens.len(), s.max_new_tokens);
        counts[g.tokens[0] * v + g.tokens[1]] += 1;
        st_sum.drafted += st.drafted;
        st_sum.accepted += st.accepted;
        st_sum.rounds += st.rounds;
    }
    let (stat, df) = chi_square(&counts, &p);
    let crit = chi_square_critical(df);
    let emp: Vec<f64> = counts.iter().map(|&c| c as f64 / runs as f64).collect();
    let (tv_t, tv_d) = (total_variation(&emp, &p), total_variation(&emp, &q));
    let (stat_d, df_d) = chi_square_lenient(&counts, &q);
    eprintln!(
        "{sc:?} k {k}: chi2 {stat:.1} (df {df}, 0.001 critical {crit:.1}); TV to target {tv_t:.4}, \
         to draft {tv_d:.4} (models {tv_models:.4}); chi2 vs draft {stat_d:.0} (df {df_d}); \
         acceptance {:.3}, {:.2} tokens/round",
        st_sum.acceptance_rate(),
        st_sum.tokens_per_round()
    );
    assert!(stat < crit, "chi-square {stat} >= {crit} (df {df})");
    // the same test rejects the draft's distribution by a wide margin
    assert!(
        stat_d > 3.0 * chi_square_critical(df_d),
        "chi2 vs draft {stat_d}"
    );
    // rejections and full acceptances both happened
    assert!(st_sum.accepted > 0 && st_sum.accepted < st_sum.drafted);
}

/// [`chi_square`] without the zero-probability assertion (for the draft's distribution, whose
/// support can differ from the target's): such cells count as a large deviation.
fn chi_square_lenient(counts: &[u64], probs: &[f64]) -> (f64, usize) {
    let n: u64 = counts.iter().sum();
    let mut stat = 0.0;
    let mut cells = 0usize;
    for (&o, &p) in counts.iter().zip(probs) {
        let e = (p * n as f64).max(0.5);
        if p * n as f64 >= 5.0 || o > 0 {
            stat += (o as f64 - e).powi(2) / e;
            cells += 1;
        }
    }
    (stat, cells.saturating_sub(1))
}

#[test]
fn sampled_output_has_the_target_distribution() {
    let sc = SamplingConfig {
        temperature: 1.0,
        max_new_tokens: 4,
        ..SamplingConfig::default()
    };
    check_distribution(sc, 3, 20_000);
}

#[test]
fn sampled_output_has_the_target_distribution_with_filters_and_penalty() {
    let sc = SamplingConfig {
        temperature: 0.8,
        top_k: 5,
        top_p: 0.9,
        repetition_penalty: 1.3,
        max_new_tokens: 3,
        ..SamplingConfig::default()
    };
    check_distribution(sc, 2, 20_000);
}

#[test]
fn sampled_self_draft_accepts_everything() {
    // p == q bit for bit, so the acceptance test u · q < p (u < 1) always passes
    let t = target();
    let q8 = QuantGpt::quantize(&t, QuantSpec::new(Bits::Int8)).unwrap();
    for m in [&t as &dyn Decoder, &q8] {
        let sc = SamplingConfig {
            temperature: 1.0,
            max_new_tokens: 25,
            seed: 3,
            ..SamplingConfig::default()
        };
        let (g, st) = speculative::generate(m, m, &ids(5, 0), &sc, 4).unwrap();
        assert_eq!(g.tokens.len(), 25);
        assert_eq!(st.accepted, st.drafted, "{st:?}");
        assert!(st.rounds > 0);
    }
    // and the counters add up: every round decides accepted + 1 tokens
    let sc = SamplingConfig {
        temperature: 1.0,
        max_new_tokens: 25,
        ..SamplingConfig::default()
    };
    let d = contrary_draft(48);
    let (g, st) = speculative::generate(&t, &d, &ids(5, 0), &sc, 4).unwrap();
    assert_eq!(st.accepted + st.rounds + st.plain_steps, g.tokens.len());
    // (near-uniform random models at temperature 1 accept almost everything; rejections are
    // covered by the distribution tests above)
}
