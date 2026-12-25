//! Sampling (top-k, top-p, temperature, repetition penalty, seeds), streaming, stop tokens and
//! batched generation on the batched KV cache.

use ferrite_nn::sampling::{
    apply_repetition_penalty, argmax, filtered_distribution, sample_filtered, sample_next,
};
use ferrite_nn::{
    Arch, BatchKvCache, Config, FinishReason, GenerateError, Gpt, KvCache, SampleRng,
    SamplingConfig,
};

fn model_with(arch: Arch, seed: u64) -> Gpt {
    let cfg = Config {
        vocab_size: 300,
        ctx_len: 64,
        n_embd: 64,
        n_head: 4,
        n_layer: 2,
        arch,
    };
    Gpt::new(cfg, seed)
}

fn model() -> Gpt {
    model_with(Arch::GPT2, 7)
}

fn llama_gqa() -> Gpt {
    model_with(
        Arch {
            n_kv_head: Some(2),
            ..Arch::LLAMA
        },
        9,
    )
}

fn ids(n: usize, salt: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 37 + 11 + salt * 101) % 300).collect()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-6 * b.abs().max(1.0)
}

/// Worst |a − b| / max(|b|, 1e-3).
fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            assert!(x.is_finite());
            (x - y).abs() / y.abs().max(1e-3)
        })
        .fold(0.0, f32::max)
}

// ---------------------------------------------------------------- filters on hand-made logits

#[test]
fn top_k_keeps_the_k_largest_with_renormalised_softmax() {
    let z = [1.0f32, 3.0, 2.0, 0.0, 2.0];
    // k = 3: 3.0 (id 1), then the tie 2.0 broken by index (ids 2, 4)
    let d = filtered_distribution(&z, 1.0, 3, 1.0);
    let ids: Vec<usize> = d.iter().map(|p| p.0).collect();
    assert_eq!(ids, [1, 2, 4]);
    let total = 1.0 + 2.0 * (-1.0f32).exp();
    assert!(close(d[0].1, 1.0 / total), "{d:?}");
    assert!(close(d[1].1, (-1.0f32).exp() / total), "{d:?}");
    assert!(close(d[2].1, d[1].1));
    // k = 0 and k >= V keep everything
    assert_eq!(filtered_distribution(&z, 1.0, 0, 1.0).len(), 5);
    assert_eq!(filtered_distribution(&z, 1.0, 99, 1.0).len(), 5);
    // k = 1 is greedy
    assert_eq!(filtered_distribution(&z, 1.0, 1, 1.0), [(1, 1.0)]);
    // the sampler never draws outside the top k
    let mut rng = SampleRng::new(3);
    for _ in 0..2000 {
        let t = sample_filtered(&z, 1.0, 3, 1.0, &mut rng);
        assert!([1, 2, 4].contains(&t), "{t}");
    }
}

#[test]
fn top_p_keeps_the_smallest_prefix_reaching_p() {
    // probabilities 0.5, 0.3, 0.15, 0.05 (shuffled ids)
    let p = [0.15f32, 0.5, 0.05, 0.3];
    let z: Vec<f32> = p.iter().map(|x| x.ln()).collect();
    let kept = |top_p: f32| -> Vec<usize> {
        filtered_distribution(&z, 1.0, 0, top_p)
            .iter()
            .map(|t| t.0)
            .collect()
    };
    assert_eq!(kept(0.2), [1]); // the top token alone already exceeds p
    assert_eq!(kept(0.5 - 1e-3), [1]);
    assert_eq!(kept(0.6), [1, 3]);
    assert_eq!(kept(0.79), [1, 3]);
    assert_eq!(kept(0.81), [1, 3, 0]);
    assert_eq!(kept(0.96), [1, 3, 0, 2]);
    assert_eq!(kept(1.0), [1, 3, 0, 2]);
    // renormalised over the nucleus
    let d = filtered_distribution(&z, 1.0, 0, 0.7);
    assert!(
        close(d[0].1, 0.5 / 0.8) && close(d[1].1, 0.3 / 0.8),
        "{d:?}"
    );
    // top-k first, then top-p over the top-k distribution: k = 2 leaves 0.5/0.8 and 0.3/0.8,
    // so p = 0.6 keeps only the first (0.625 >= 0.6)
    assert_eq!(
        filtered_distribution(&z, 1.0, 2, 0.6)
            .iter()
            .map(|t| t.0)
            .collect::<Vec<_>>(),
        [1]
    );
    // the sampler draws only from the nucleus, about in proportion
    let mut rng = SampleRng::new(11);
    let mut counts = [0usize; 4];
    for _ in 0..20_000 {
        counts[sample_filtered(&z, 1.0, 0, 0.7, &mut rng)] += 1;
    }
    assert_eq!(counts[0] + counts[2], 0, "{counts:?}");
    let f = counts[1] as f32 / 20_000.0;
    assert!((f - 0.625).abs() < 0.02, "{counts:?}");
}

#[test]
fn temperature_scales_the_distribution_and_tends_to_greedy() {
    let z = [0.0f32, 1.0, 0.5];
    // T = 2: softmax(z / 2)
    let d = filtered_distribution(&z, 2.0, 0, 1.0);
    // sorted ids 1, 2, 0 have z / T = 0.5, 0.25, 0
    let w: Vec<f32> = [0.5f32, 0.25, 0.0]
        .iter()
        .map(|&x| (x - 0.5f32).exp())
        .collect();
    let total: f32 = w.iter().sum();
    assert_eq!(d[0].0, 1);
    assert!(close(d[0].1, w[0] / total), "{d:?}");
    // T → 0 concentrates on the arg-max, and T <= 0 is exactly greedy
    let d = filtered_distribution(&z, 1e-3, 0, 1.0);
    assert!(d[0].0 == 1 && d[0].1 > 0.999_999, "{d:?}");
    assert_eq!(filtered_distribution(&z, 0.0, 0, 1.0), [(1, 1.0)]);
    // on many random vectors with a clear maximum, a tiny temperature samples exactly the
    // greedy choice, and greedy does not consume randomness
    let mut s = SampleRng::new(5);
    for case in 0..500 {
        let v = 2 + (s.next_u64() % 60) as usize;
        let mut z: Vec<f32> = (0..v).map(|_| (s.next_u64() % 50) as f32 * 0.1).collect();
        let top = (s.next_u64() % v as u64) as usize;
        z[top] = 10.0;
        let mut r = SampleRng::new(case);
        let before = r;
        assert_eq!(sample_filtered(&z, 0.0, 7, 0.5, &mut r), top);
        assert_eq!(r, before, "greedy must not advance the RNG");
        for t in [1e-3f32, 1e-5] {
            assert_eq!(
                sample_filtered(&z, t, 0, 1.0, &mut r),
                top,
                "case {case}, T {t}"
            );
        }
        assert_eq!(argmax(&z), Some(top));
    }
}

#[test]
fn repetition_penalty_matches_the_ctrl_formula() {
    let mut z = vec![2.0f32, -1.0, 0.5, 3.0, 0.0];
    // id 0 twice is penalised once; 4 (z = 0) stays 0; 99 is outside the vocabulary
    apply_repetition_penalty(&mut z, &[0, 1, 0, 4, 99], 2.0);
    assert_eq!(z, [1.0, -2.0, 0.5, 3.0, 0.0]);
    // < 1 encourages repeats instead
    let mut z = vec![2.0f32, -1.0];
    apply_repetition_penalty(&mut z, &[0, 1], 0.5);
    assert_eq!(z, [4.0, -0.5]);
    // 1.0 is a no-op
    let mut z = vec![2.0f32, -1.0];
    apply_repetition_penalty(&mut z, &[0, 1], 1.0);
    assert_eq!(z, [2.0, -1.0]);
    // it changes the greedy choice: 3.0 / 1.2 = 2.5 < 2.9
    let cfg = SamplingConfig {
        repetition_penalty: 1.2,
        ..SamplingConfig::greedy(1)
    };
    let mut r = SampleRng::new(0);
    assert_eq!(sample_next(&[3.0, 2.9], &[], &cfg, &mut r), 0);
    assert_eq!(sample_next(&[3.0, 2.9], &[0], &cfg, &mut r), 1);
}

#[test]
fn rng_stream_is_pinned() {
    // xorshift64 (13, 7, 17) from seed · 0x2545F4914F6CDD1D | 1, computed independently
    let mut r = SampleRng::new(0);
    assert_eq!(
        [r.next_u64(), r.next_u64(), r.next_u64()],
        [0x4082_2041, 0x1000_4106_0c01_1441, 0x9b1e_842f_6e86_2629]
    );
    let mut r = SampleRng::new(42);
    assert_eq!(
        [r.next_u64(), r.next_u64(), r.next_u64()],
        [
            0xa398_52e6_8b06_2e8e,
            0xbd95_8e15_c0ec_4153,
            0x3c87_28cb_0275_ad11
        ]
    );
    let mut r = SampleRng::new(1);
    for _ in 0..1000 {
        let u = r.next_f32();
        assert!((0.0..=1.0).contains(&u));
    }
}

#[test]
fn invalid_requests_are_errors() {
    let m = model();
    let bad = |f: fn(&mut SamplingConfig)| {
        let mut c = SamplingConfig::default();
        f(&mut c);
        m.generate_with(&[1, 2], &c)
    };
    assert!(matches!(
        bad(|c| c.top_p = 0.0),
        Err(GenerateError::Config(_))
    ));
    assert!(matches!(
        bad(|c| c.top_p = 1.5),
        Err(GenerateError::Config(_))
    ));
    assert!(matches!(
        bad(|c| c.top_p = f32::NAN),
        Err(GenerateError::Config(_))
    ));
    assert!(matches!(
        bad(|c| c.repetition_penalty = 0.0),
        Err(GenerateError::Config(_))
    ));
    assert!(matches!(
        bad(|c| c.temperature = f32::NAN),
        Err(GenerateError::Config(_))
    ));
    let c = SamplingConfig::default();
    assert_eq!(m.generate_with(&[], &c), Err(GenerateError::EmptyPrompt(0)));
    assert_eq!(
        m.generate_with(&[1, 300], &c).unwrap_err(),
        GenerateError::TokenOutOfVocab(0, 300, 300)
    );
    let e = m
        .generate_batch(&[vec![1], vec![]], &c)
        .err()
        .expect("an empty row is refused");
    assert_eq!(e, GenerateError::EmptyPrompt(1));
    assert!(e.to_string().contains("prompt 1 is empty"));
    assert!(m.stream_batch::<Vec<usize>>(&[], &c).unwrap().is_done());
}

// ---------------------------------------------------------------- generation on a model

/// The `Gpt::generate` loop as it was before the generation API existed (KV cache, temperature +
/// top-k only), so the tests can show the new code reproduces it token for token.
fn legacy_generate(
    m: &Gpt,
    prompt: &[usize],
    n: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
) -> Vec<usize> {
    let ctx = m.cfg.ctx_len;
    let mut ids = prompt.to_vec();
    if n == 0 {
        return ids;
    }
    let mut rng = SampleRng::new(seed);
    let mut cache = KvCache::new(&m.cfg);
    let mut logits = m.next_logits(&ids[ids.len().saturating_sub(ctx)..], &mut cache);
    for step in 0..n {
        let next = sample_filtered(&logits, temp, top_k, 1.0, &mut rng);
        ids.push(next);
        if step + 1 == n {
            break;
        }
        logits = if ids.len() <= ctx {
            m.next_logits(&[next], &mut cache)
        } else {
            cache.clear();
            m.next_logits(&ids[ids.len() - ctx..], &mut cache)
        };
    }
    ids
}

#[test]
fn legacy_generate_is_reproduced_exactly() {
    let m = model();
    // 10 + 80 tokens passes the 64-token context, so the sliding window is covered too
    let prompt = ids(10, 0);
    for (temp, top_k) in [(0.0, 1), (0.8, 40), (1.0, 0), (1.3, 5)] {
        for seed in [0, 7] {
            let want = legacy_generate(&m, &prompt, 80, temp, top_k, seed);
            assert_eq!(m.generate(&prompt, 80, temp, top_k, seed), want);
            let cfg = SamplingConfig {
                temperature: temp,
                top_k,
                max_new_tokens: 80,
                seed,
                ..SamplingConfig::default()
            };
            let g = m.generate_with(&prompt, &cfg).unwrap();
            assert_eq!(g.tokens, want[10..]);
            assert_eq!(g.finish, FinishReason::Length);
        }
    }
}

fn rich(seed: u64, n: usize) -> SamplingConfig {
    SamplingConfig {
        temperature: 0.9,
        top_k: 50,
        top_p: 0.9,
        repetition_penalty: 1.3,
        max_new_tokens: n,
        stop_tokens: Vec::new(),
        seed,
    }
}

#[test]
fn cached_generation_equals_full_recompute() {
    for m in [model(), llama_gqa()] {
        for prompt in [ids(1, 1), ids(12, 2), ids(63, 3)] {
            for cfg in [SamplingConfig::greedy(70), rich(4, 70)] {
                let fast = m.generate_with(&prompt, &cfg).unwrap();
                let slow = m.generate_uncached_with(&prompt, &cfg).unwrap();
                assert_eq!(fast, slow, "prompt {}, {cfg:?}", prompt.len());
                assert_eq!(fast.tokens.len(), 70);
            }
        }
    }
}

#[test]
fn seeds_are_deterministic() {
    let m = model();
    let prompt = ids(5, 4);
    let a = m.generate_with(&prompt, &rich(1, 40)).unwrap();
    assert_eq!(a, m.generate_with(&prompt, &rich(1, 40)).unwrap());
    // a fresh model built from the same weights seed too
    assert_eq!(a, model().generate_with(&prompt, &rich(1, 40)).unwrap());
    let b = m.generate_with(&prompt, &rich(2, 40)).unwrap();
    assert_ne!(
        a.tokens, b.tokens,
        "different seeds should sample differently"
    );
    // greedy ignores the seed
    let g = |s| {
        m.generate_with(
            &prompt,
            &SamplingConfig {
                seed: s,
                ..SamplingConfig::greedy(20)
            },
        )
        .unwrap()
    };
    assert_eq!(g(1), g(99));
}

#[test]
fn stop_tokens_end_generation_and_are_not_returned() {
    let m = model();
    let prompt = ids(4, 5);
    let free = m.generate_with(&prompt, &rich(3, 40)).unwrap();
    assert_eq!(free.finish, FinishReason::Length);
    // stop at the token first sampled at step 6
    let stop = free.tokens[6];
    let first = free.tokens.iter().position(|&t| t == stop).unwrap();
    let cfg = SamplingConfig {
        stop_tokens: vec![1000, stop],
        ..rich(3, 40)
    };
    let g = m.generate_with(&prompt, &cfg).unwrap();
    assert_eq!(g.finish, FinishReason::Stop(stop));
    assert_eq!(g.tokens, free.tokens[..first]);
    assert_eq!(m.generate_uncached_with(&prompt, &cfg).unwrap(), g);
    // a stop token never sampled changes nothing; max_new_tokens = 0 generates nothing
    let cfg = SamplingConfig {
        stop_tokens: vec![1000],
        ..rich(3, 40)
    };
    assert_eq!(m.generate_with(&prompt, &cfg).unwrap(), free);
    let none = m.generate_with(&prompt, &rich(3, 0)).unwrap();
    assert_eq!((none.tokens.len(), none.finish), (0, FinishReason::Length));
}

#[test]
fn streaming_yields_the_same_tokens_one_at_a_time() {
    let m = model();
    let prompt = ids(6, 6);
    let cfg = rich(8, 30);
    let whole = m.generate_with(&prompt, &cfg).unwrap();

    let mut seen = Vec::new();
    let g = m
        .generate_streaming(&prompt, &cfg, |t| seen.push(t))
        .unwrap();
    assert_eq!(g, whole);
    assert_eq!(seen, whole.tokens);

    let mut s = m.stream(&prompt, &cfg).unwrap();
    let head: Vec<usize> = s.by_ref().take(5).collect();
    assert_eq!(head, whole.tokens[..5]);
    assert_eq!(s.generated(), &whole.tokens[..5]);
    assert_eq!(s.ids().len(), prompt.len() + 5);
    assert_eq!(s.finish_reason(), None);
    // resuming the iterator continues the same sequence
    assert_eq!(s.finish(), whole);
}

// ---------------------------------------------------------------- batched generation

#[test]
fn batched_logits_equal_single_sequence_and_full_forward() {
    for m in [model(), llama_gqa()] {
        let v = m.cfg.vocab_size;
        let prompts = [ids(3, 0), ids(17, 1), ids(1, 2), ids(9, 3)];
        let mut batch = BatchKvCache::new(&m.cfg, prompts.len());
        let mut singles: Vec<KvCache> = prompts.iter().map(|_| KvCache::new(&m.cfg)).collect();

        // prefill all rows at once (out of row order on purpose), all positions
        let inputs: Vec<(usize, &[usize])> = [2, 0, 3, 1]
            .iter()
            .map(|&r| (r, prompts[r].as_slice()))
            .collect();
        let got = m.batch_forward_cached(&inputs, &mut batch);
        for (&(r, p), g) in inputs.iter().zip(&got) {
            let want = m.forward_cached(p, &mut singles[r]);
            assert_eq!(g.len(), p.len() * v);
            assert!(rel_err(g, &want) <= 1e-6, "row {r} prefill");
            let full = ferrite_core::no_grad(|| m.forward(p, 1, p.len()).to_vec());
            assert!(rel_err(g, &full) <= 1e-5, "row {r} prefill vs full forward");
            assert_eq!(batch.row(r).len(), p.len());
        }

        // a mixed step: rows 0 and 3 decode one token, row 1 adds a 4-token chunk, row 2 rests
        let mut seqs: Vec<Vec<usize>> = prompts.to_vec();
        let adds: [(usize, Vec<usize>); 3] =
            [(0, vec![5]), (1, vec![8, 9, 10, 11]), (3, vec![299])];
        let inputs: Vec<(usize, &[usize])> = adds.iter().map(|(r, a)| (*r, a.as_slice())).collect();
        let got = m.batch_next_logits(&inputs, &mut batch);
        for ((r, a), g) in adds.iter().zip(&got) {
            let want = m.next_logits(a, &mut singles[*r]);
            assert!(rel_err(g, &want) <= 1e-6, "row {r} step");
            seqs[*r].extend(a);
            let s = &seqs[*r];
            let full = ferrite_core::no_grad(|| m.forward(s, 1, s.len()).to_vec());
            assert!(
                rel_err(g, &full[(s.len() - 1) * v..]) <= 1e-5,
                "row {r} step vs full forward"
            );
        }
        assert_eq!(batch.row(2).len(), 1);
        assert_eq!(batch.row(1).len(), 21);
        batch.clear_row(1);
        assert!(batch.row(1).is_empty());
        batch.clear();
        assert!((0..4).all(|r| batch.row(r).is_empty()));
    }
}

#[test]
fn batched_generation_equals_per_sequence_generation() {
    for m in [model(), llama_gqa()] {
        // different lengths; the 50-token prompt passes the 64-token context and slides
        let prompts = vec![ids(1, 0), ids(7, 1), ids(50, 2), ids(20, 3), ids(7, 1)];
        for cfg in [SamplingConfig::greedy(30), rich(5, 30)] {
            let batch = m.generate_batch(&prompts, &cfg).unwrap();
            assert_eq!(batch.len(), prompts.len());
            for (r, (p, got)) in prompts.iter().zip(&batch).enumerate() {
                let single = SamplingConfig {
                    seed: cfg.seed.wrapping_add(r as u64),
                    ..cfg.clone()
                };
                assert_eq!(
                    *got,
                    m.generate_with(p, &single).unwrap(),
                    "row {r}, {cfg:?}"
                );
            }
        }
    }
}

#[test]
fn batch_rows_finish_independently() {
    let m = model();
    let prompts = vec![ids(2, 0), ids(9, 1), ids(4, 2)];
    let cfg = rich(2, 25);
    let free = m.generate_batch(&prompts, &cfg).unwrap();
    // stop on row 1's 4th token: row 1 (and any row that samples it) stops early
    let stop = free[1].tokens[3];
    let cfg = SamplingConfig {
        stop_tokens: vec![stop],
        ..cfg
    };
    let mut s = m.stream_batch(&prompts, &cfg).unwrap();
    assert_eq!(s.batch_size(), 3);
    let mut streamed: Vec<Vec<usize>> = vec![Vec::new(); 3];
    let mut steps = 0;
    while !s.is_done() {
        for (r, t) in s.step() {
            streamed[r].push(t);
        }
        steps += 1;
        assert!(steps <= 26);
    }
    assert!(s.step().is_empty());
    let first = free[1].tokens.iter().position(|&t| t == stop).unwrap();
    assert_eq!(s.finished()[1], Some(FinishReason::Stop(stop)));
    assert_eq!(s.generated(1), &free[1].tokens[..first]);
    for (r, st) in streamed.iter().enumerate() {
        assert_eq!(s.generated(r), st.as_slice());
        assert_eq!(s.ids(r).len(), prompts[r].len() + st.len());
        let single = SamplingConfig {
            seed: cfg.seed + r as u64,
            ..cfg.clone()
        };
        let want = m.generate_with(&prompts[r], &single).unwrap();
        assert_eq!(*st, want.tokens, "row {r}");
        assert_eq!(s.finished()[r], Some(want.finish), "row {r}");
    }
    let outs = s.finish();
    assert_eq!(outs[1].finish, FinishReason::Stop(stop));
}

#[test]
#[should_panic(expected = "appears twice")]
fn batch_rejects_a_repeated_row() {
    let m = model();
    let mut c = BatchKvCache::new(&m.cfg, 2);
    m.batch_next_logits(&[(0, &[1][..]), (0, &[2][..])], &mut c);
}
