//! Regression tests for the Milestone 1 robustness fixes (audit D4, D5, D7, D13):
//! non-finite gradient guard, shape-checked weight loading, sampler `top_k = 0`, atomic saves.

use ferrite_core::{Tensor, safetensors};
use ferrite_nn::{AdamW, Arch, Config, Gpt, checkpoint, clip_grad_norm};

const CFG: Config = Config {
    vocab_size: 23,
    ctx_len: 8,
    n_embd: 16,
    n_head: 2,
    n_layer: 2,
    arch: Arch::GPT2,
};

fn tmp(tag: &str) -> String {
    std::env::temp_dir()
        .join(format!(
            "ferrite_robust_{tag}_{}.safetensors",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

fn params_of(m: &Gpt) -> Vec<Tensor> {
    m.parameters().into_iter().map(|(_, t)| t).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One forward/backward on fixed data, leaving gradients in the parameters.
fn backward_once(m: &Gpt) {
    let t = CFG.ctx_len;
    let x: Vec<usize> = (0..2 * t).map(|i| (i * 7 + 3) % CFG.vocab_size).collect();
    let y: Vec<usize> = (0..2 * t).map(|i| (i * 5 + 1) % CFG.vocab_size).collect();
    m.loss(&x, &y, 2, t).backward();
}

/// Weight bits per parameter, (m, v) moment bits per parameter, Adam step counter.
type Snapshot = (Vec<Vec<u32>>, Vec<(Vec<u32>, Vec<u32>)>, u64);

fn snapshot(m: &Gpt, o: &AdamW) -> Snapshot {
    (
        m.parameters()
            .iter()
            .map(|(_, t)| bits(&t.to_vec()))
            .collect(),
        o.moments()
            .iter()
            .map(|(a, b)| (bits(a), bits(b)))
            .collect(),
        o.steps_taken(),
    )
}

// ---------------------------------------------------------------- D7: non-finite gradients

#[test]
fn nan_gradient_is_reported_and_the_step_is_skipped() {
    let m = Gpt::new(CFG, 1);
    let params = params_of(&m);
    let mut opt = AdamW::new(&params, 0.1);
    // a couple of real steps first, so the moments and step counter are non-trivial
    for _ in 0..2 {
        backward_once(&m);
        clip_grad_norm(&params, 1.0).unwrap();
        opt.step(&params, 1e-3);
        params.iter().for_each(|p| p.zero_grad());
    }
    backward_once(&m);
    // poison one gradient value of one parameter
    let victim = 3;
    let mut g = params[victim].grad().unwrap();
    g[1] = f32::NAN;
    params[victim].set_grad(g);
    let grads_before: Vec<_> = params.iter().map(|p| p.grad().map(|g| bits(&g))).collect();
    let before = snapshot(&m, &opt);

    let err = clip_grad_norm(&params, 1.0).expect_err("NaN gradient must be reported");
    assert!(err.norm.is_nan(), "{err}");
    assert_eq!(err.params, vec![victim]);
    assert!(err.to_string().contains("non-finite"));
    // the gradients were not scaled
    let grads_after: Vec<_> = params.iter().map(|p| p.grad().map(|g| bits(&g))).collect();
    assert_eq!(grads_before, grads_after);

    // the checked step refuses too, and touches nothing
    let err2 = opt.step_checked(&params, 1e-3).expect_err("must refuse");
    assert_eq!(err2.params, vec![victim]);
    assert_eq!(snapshot(&m, &opt), before, "weights/moments/step changed");

    // +inf and -inf are caught the same way
    for bad in [f32::INFINITY, f32::NEG_INFINITY] {
        let mut g = params[0].grad().unwrap();
        g[0] = bad;
        params[0].set_grad(g);
        assert!(clip_grad_norm(&params, 1.0).is_err());
        assert!(opt.step_checked(&params, 1e-3).is_err());
    }
    assert_eq!(snapshot(&m, &opt), before);
}

#[test]
fn finite_clipping_is_bit_identical_to_the_original_formula() {
    for max_norm in [1e-3f32, 1.0, 1e6] {
        let m = Gpt::new(CFG, 2);
        let params = params_of(&m);
        backward_once(&m);
        let grads: Vec<Vec<f32>> = params.iter().map(|p| p.grad().unwrap()).collect();
        // the pre-fix implementation, verbatim
        let total: f64 = grads
            .iter()
            .map(|g| g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
            .sum();
        let norm = total.sqrt() as f32;
        let want: Vec<Vec<f32>> = if norm > max_norm {
            let s = max_norm / (norm + 1e-6);
            grads
                .iter()
                .map(|g| g.iter().map(|x| x * s).collect())
                .collect()
        } else {
            grads.clone()
        };
        let got_norm = clip_grad_norm(&params, max_norm).unwrap();
        assert_eq!(got_norm.to_bits(), norm.to_bits());
        for (p, w) in params.iter().zip(&want) {
            assert_eq!(bits(&p.grad().unwrap()), bits(w));
        }
    }
}

#[test]
fn step_checked_equals_step_for_finite_gradients() {
    let run = |checked: bool| {
        let m = Gpt::new(CFG, 3);
        let params = params_of(&m);
        let mut opt = AdamW::new(&params, 0.1);
        for _ in 0..3 {
            backward_once(&m);
            if checked {
                opt.step_checked(&params, 1e-3).unwrap();
            } else {
                opt.step(&params, 1e-3);
            }
            params.iter().for_each(|p| p.zero_grad());
        }
        snapshot(&m, &opt)
    };
    assert_eq!(run(true), run(false));
}

// ---------------------------------------------------------------- D4: shape-checked loading

/// Save `m`'s parameters with `edit` applied to the (name, tensor) list.
fn save_edited(path: &str, m: &Gpt, edit: impl FnOnce(&mut Vec<(String, Tensor)>)) {
    let mut owned = m.parameters();
    edit(&mut owned);
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    safetensors::save(path, &refs, &[]).unwrap();
}

fn weights_bits(m: &Gpt) -> Vec<Vec<u32>> {
    m.parameters()
        .iter()
        .map(|(_, t)| bits(&t.to_vec()))
        .collect()
}

#[test]
fn transposed_weight_is_rejected_with_its_name_and_shapes() {
    let path = tmp("transposed");
    let src = Gpt::new(CFG, 4);
    let c = CFG.n_embd;
    save_edited(&path, &src, |p| {
        let (_, t) = p.iter_mut().find(|(n, _)| n == "h0.attn.qkv.w").unwrap();
        assert_eq!(t.shape(), &[c, 3 * c]);
        // same element count, transposed shape
        *t = Tensor::from_vec(t.to_vec(), &[3 * c, c]);
    });
    let dst = Gpt::new(CFG, 5);
    let before = weights_bits(&dst);
    let err = dst
        .load_weights(&path)
        .expect_err("transposed qkv must be rejected");
    let msg = err.to_string();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(msg.contains("h0.attn.qkv.w"), "{msg}");
    assert!(
        msg.contains("[48, 16]") && msg.contains("[16, 48]"),
        "{msg}"
    );
    // nothing was written, not even the tensors that came before the bad one
    assert_eq!(weights_bits(&dst), before);
    std::fs::remove_file(&path).ok();
}

#[test]
fn wrong_element_count_is_an_error_not_a_panic() {
    let path = tmp("count");
    let src = Gpt::new(CFG, 4);
    save_edited(&path, &src, |p| {
        let (_, t) = p.iter_mut().find(|(n, _)| n == "lnf.w").unwrap();
        *t = Tensor::zeros(&[CFG.n_embd + 1]);
    });
    let dst = Gpt::new(CFG, 5);
    let err = dst
        .load_weights(&path)
        .expect_err("wrong size must be rejected");
    assert!(err.to_string().contains("lnf.w"), "{err}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn missing_and_unexpected_tensors_are_all_named() {
    let path = tmp("names");
    let src = Gpt::new(CFG, 4);
    save_edited(&path, &src, |p| {
        p.retain(|(n, _)| n != "h1.mlp.fc.b" && n != "wpe");
        p.push(("h0.surprise".into(), Tensor::zeros(&[2])));
    });
    let dst = Gpt::new(CFG, 5);
    let before = weights_bits(&dst);
    let msg = dst.load_weights(&path).unwrap_err().to_string();
    for name in ["h1.mlp.fc.b", "wpe", "h0.surprise"] {
        assert!(msg.contains(name), "{name} not named in: {msg}");
    }
    assert_eq!(weights_bits(&dst), before);

    // only missing tensors: NotFound (as before the fix)
    save_edited(&path, &src, |p| p.retain(|(n, _)| n != "wte"));
    let err = dst.load_weights(&path).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn round_trip_still_loads() {
    let path = tmp("roundtrip");
    let src = Gpt::new(CFG, 6);
    src.save(&path, &[]).unwrap();
    assert!(
        !std::path::Path::new(&format!("{path}.tmp")).exists(),
        "save leaves no temporary file"
    );
    let dst = Gpt::new(CFG, 7);
    dst.load_weights(&path).unwrap();
    assert_eq!(weights_bits(&dst), weights_bits(&src));
    // saving again over an existing file replaces it (the rename must overwrite, also on Windows)
    let other = Gpt::new(CFG, 8);
    other.save(&path, &[]).unwrap();
    dst.load_weights(&path).unwrap();
    assert_eq!(weights_bits(&dst), weights_bits(&other));
    std::fs::remove_file(&path).ok();
}

#[test]
fn checkpoint_with_misshaped_moments_is_rejected_without_side_effects() {
    let path = tmp("moments");
    let m = Gpt::new(CFG, 9);
    let params = params_of(&m);
    let mut owned = m.parameters();
    for (name, p) in m.parameters() {
        let shape = if name == "h0.ln1.w" {
            vec![p.numel() + 1] // wrong
        } else {
            p.shape().to_vec()
        };
        let n: usize = shape.iter().product();
        owned.push((format!("opt.m.{name}"), Tensor::zeros(&shape)));
        owned.push((
            format!("opt.v.{name}"),
            Tensor::from_vec(vec![0.0; n], &shape),
        ));
    }
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let cfg_s = CFG.describe();
    safetensors::save(
        &path,
        &refs,
        &[
            ("step", "1"),
            ("rng", "2"),
            ("adam_step", "1"),
            ("model_config", &cfg_s),
        ],
    )
    .unwrap();
    let dst = Gpt::new(CFG, 10);
    let mut opt = AdamW::new(&params_of(&dst), 0.1);
    let before = snapshot(&dst, &opt);
    let err = checkpoint::load(&path, &dst, &mut opt)
        .err()
        .expect("misshaped moment must be rejected (and must not panic)");
    assert!(err.to_string().contains("opt.m.h0.ln1.w"), "{err}");
    assert_eq!(snapshot(&dst, &opt), before);
    drop(params);
    std::fs::remove_file(&path).ok();
}

// ---------------------------------------------------------------- D5: sampler

#[test]
fn top_k_zero_samples_the_full_distribution() {
    let m = Gpt::new(CFG, 11);
    let prompt = [1usize, 2, 3];
    let greedy = m.generate(&prompt, 24, 0.0, 0, 5);
    let full = m.generate(&prompt, 24, 1.0, 0, 5);
    // 0 means "no filter": the same as a k that covers the whole vocabulary
    assert_eq!(full, m.generate(&prompt, 24, 1.0, CFG.vocab_size, 5));
    assert_eq!(full, m.generate(&prompt, 24, 1.0, 10 * CFG.vocab_size, 5));
    // and no longer greedy (an untrained model is close to uniform over 23 tokens)
    assert_ne!(full, greedy, "top_k = 0 must not mean greedy");
    // temperature <= 0 stays greedy whatever top_k is
    assert_eq!(greedy, m.generate(&prompt, 24, 0.0, 1, 5));
    assert_eq!(greedy, m.generate(&prompt, 24, -1.0, 7, 5));
    // cached and uncached agree for the new setting too
    assert_eq!(full, m.generate_uncached(&prompt, 24, 1.0, 0, 5));
}
