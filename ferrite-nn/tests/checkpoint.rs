//! A run that stops and resumes from a checkpoint must be bit-identical to one that never stopped.
//! This catches forgotten state: AdamW moments, the Adam step (bias correction), the data sampler.

use ferrite_core::{Tensor, safetensors};
use ferrite_nn::{AdamW, Arch, Config, Gpt, Norm, Pos, checkpoint, clip_grad_norm, cosine_lr};

const CFG: Config = Config {
    vocab_size: 23,
    ctx_len: 8,
    n_embd: 16,
    n_head: 2,
    n_layer: 2,
    arch: Arch::GPT2,
};
const TOTAL: u64 = 12;

fn next(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// Train steps `from..to`, returning the losses and the final sampler state.
fn train(model: &Gpt, opt: &mut AdamW, from: u64, to: u64, mut rng: u64) -> (Vec<f32>, u64) {
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let (b, t) = (2, CFG.ctx_len);
    let mut losses = Vec::new();
    for step in from..to {
        let ids: Vec<usize> = (0..b * (t + 1))
            .map(|_| (next(&mut rng) % CFG.vocab_size as u64) as usize)
            .collect();
        let (x, y): (Vec<usize>, Vec<usize>) = ids
            .chunks(t + 1)
            .flat_map(|c| c[..t].iter().copied().zip(c[1..].iter().copied()))
            .unzip();
        let loss = model.loss(&x, &y, b, t);
        loss.backward();
        clip_grad_norm(&params, 1.0).expect("finite gradients");
        opt.step(&params, cosine_lr(step, 3, TOTAL, 3e-3, 3e-4));
        params.iter().for_each(|p| p.zero_grad());
        losses.push(loss.item());
    }
    (losses, rng)
}

fn fresh() -> (Gpt, AdamW) {
    fresh_with(CFG)
}

fn fresh_with(cfg: Config) -> (Gpt, AdamW) {
    let model = Gpt::new(cfg, 42);
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let opt = AdamW::new(&params, 0.1);
    (model, opt)
}

#[test]
fn resume_is_bit_identical() {
    resume_is_bit_identical_for(CFG);
}

#[test]
fn resume_is_bit_identical_llama_style() {
    resume_is_bit_identical_for(Config {
        arch: Arch {
            n_kv_head: Some(1),
            ..Arch::LLAMA
        },
        ..CFG
    });
}

fn tmp(tag: &str) -> String {
    std::env::temp_dir()
        .join(format!(
            "ferrite_ckpt_{tag}_{}.safetensors",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

/// A checkpoint never resumes as a different architecture, even one whose tensors would fit.
#[test]
fn resume_with_a_different_arch_is_refused() {
    let path = tmp("arch");
    let (m, o) = fresh();
    checkpoint::save(&path, &m, &o, 3, 9, &[]).unwrap();
    for arch in [
        Arch {
            pos: Pos::Rope, // every tensor it needs is in the file (it just ignores wpe)
            ..Arch::GPT2
        },
        Arch {
            norm: Norm::RmsNorm,
            ..Arch::GPT2
        },
        Arch::LLAMA,
    ] {
        let (m2, mut o2) = fresh_with(Config { arch, ..CFG });
        let err = checkpoint::load(&path, &m2, &mut o2)
            .err()
            .unwrap_or_else(|| panic!("{arch:?} resumed a GPT-2 checkpoint"));
        assert!(err.to_string().contains("different model"), "{err}");
        // and plain weight loading refuses too
        assert!(m2.load_weights(&path).is_err());
    }
    let (m3, mut o3) = fresh();
    assert_eq!(checkpoint::load(&path, &m3, &mut o3).unwrap().step, 3);
    std::fs::remove_file(&path).ok();
}

/// Checkpoints from before `model_config` existed still resume a GPT-2 run, and only a GPT-2 run.
#[test]
fn legacy_checkpoint_without_model_config() {
    let path = tmp("legacy");
    let (m, o) = fresh();
    let mut owned: Vec<(String, Tensor)> = m.parameters();
    for ((name, p), (mv, vv)) in m.parameters().iter().zip(o.moments()) {
        owned.push((
            format!("opt.m.{name}"),
            Tensor::from_vec(mv.clone(), p.shape()),
        ));
        owned.push((
            format!("opt.v.{name}"),
            Tensor::from_vec(vv.clone(), p.shape()),
        ));
    }
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    safetensors::save(
        &path,
        &refs,
        &[("step", "4"), ("rng", "5"), ("adam_step", "0")],
    )
    .unwrap();
    let (m2, mut o2) = fresh();
    assert_eq!(checkpoint::load(&path, &m2, &mut o2).unwrap().step, 4);
    let (m3, mut o3) = fresh_with(Config {
        arch: Arch {
            pos: Pos::Rope,
            ..Arch::GPT2
        },
        ..CFG
    });
    assert!(checkpoint::load(&path, &m3, &mut o3).is_err());
    std::fs::remove_file(&path).ok();
}

fn resume_is_bit_identical_for(cfg: Config) {
    // reference: 12 steps straight through
    let (m1, mut o1) = fresh_with(cfg);
    let (straight, _) = train(&m1, &mut o1, 0, TOTAL, 7);

    // 5 steps, checkpoint, then a brand-new process (new model + optimiser) resumes for the rest
    // one file per architecture: the two resume tests run in parallel
    let path = tmp(if cfg.arch == Arch::GPT2 {
        "gpt2"
    } else {
        "variant"
    });
    let path = path.as_str();
    let (m2, mut o2) = fresh_with(cfg);
    let (mut first, rng) = train(&m2, &mut o2, 0, 5, 7);
    checkpoint::save(path, &m2, &o2, 5, rng, &[("note", "test")]).unwrap();

    let (m3, mut o3) = fresh_with(cfg);
    let r = checkpoint::load(path, &m3, &mut o3).unwrap();
    assert_eq!((r.step, r.rng), (5, rng));
    assert!(r.metadata.iter().any(|(k, v)| k == "note" && v == "test"));
    let (rest, _) = train(&m3, &mut o3, r.step, TOTAL, r.rng);
    first.extend(rest);
    std::fs::remove_file(path).ok();

    assert_eq!(
        first, straight,
        "resumed run diverged from the uninterrupted one"
    );
    for ((n, a), (_, b)) in m1.parameters().iter().zip(m3.parameters().iter()) {
        assert_eq!(a.to_vec(), b.to_vec(), "final weights differ for {n}");
    }
}

#[test]
fn resume_without_moments_is_detected_as_different() {
    // sanity check that the test above has teeth: dropping the optimiser state changes the run
    let (m1, mut o1) = fresh();
    let (straight, _) = train(&m1, &mut o1, 0, TOTAL, 7);
    let (m2, mut o2) = fresh();
    let (mut first, rng) = train(&m2, &mut o2, 0, 5, 7);
    let (_, mut o_fresh) = fresh(); // new optimiser: zero moments, step 0
    let _ = &mut o2;
    let (rest, _) = train(&m2, &mut o_fresh, 5, TOTAL, rng);
    first.extend(rest);
    assert_ne!(first, straight);
}

/// Gradual unfreezing across a checkpoint: `h0` and `wte` are frozen for the first steps, so their
/// AdamW update counts lag the global step. The checkpoint must carry those counts
/// (`adam_param_steps`) for the resumed run to stay bit-identical; frozen-from-the-start moments
/// (never allocated) are saved as zeros.
#[test]
fn resume_with_frozen_parameters_is_bit_identical() {
    use ferrite_nn::Module;
    let run = |m: &Gpt, o: &mut AdamW, from: u64, to: u64, rng: u64| {
        // steps 0..3 with h0 and wte frozen, the rest with everything trainable
        let (mut losses, mut rng) = (Vec::new(), rng);
        for s in from..to {
            if s < 3 {
                m.freeze("h0");
                m.freeze("wte");
            } else {
                m.unfreeze("");
            }
            let (l, r) = train(m, o, s, s + 1, rng);
            losses.extend(l);
            rng = r;
        }
        (losses, rng)
    };
    let fresh_frozen = || {
        let model = Gpt::new(CFG, 42);
        model.freeze("h0");
        model.freeze("wte");
        let opt = AdamW::new(&model.parameter_tensors(), 0.1);
        (model, opt)
    };
    let (m1, mut o1) = fresh_frozen();
    let (straight, _) = run(&m1, &mut o1, 0, 8, 7);

    let path = tmp("frozen");
    let (m2, mut o2) = fresh_frozen();
    let (mut first, rng) = run(&m2, &mut o2, 0, 5, 7);
    assert_eq!(
        o2.param_steps()[0],
        2,
        "wte was updated on steps 3 and 4 only"
    );
    checkpoint::save(&path, &m2, &o2, 5, rng, &[]).unwrap();
    let st = safetensors::SafeTensors::load(&path).unwrap();
    assert!(st.metadata.contains_key(checkpoint::PARAM_STEPS));

    let (m3, mut o3) = fresh_frozen();
    let r = checkpoint::load(&path, &m3, &mut o3).unwrap();
    assert_eq!(o3.param_steps(), o2.param_steps());
    let (rest, _) = run(&m3, &mut o3, r.step, 8, r.rng);
    first.extend(rest);
    std::fs::remove_file(&path).ok();
    assert_eq!(first, straight);
    for ((n, a), (_, b)) in m1.parameters().iter().zip(m3.parameters().iter()) {
        assert_eq!(a.to_vec(), b.to_vec(), "final weights differ for {n}");
    }
}

/// Without freezing, a checkpoint has no `adam_param_steps` key (files are what they always were),
/// and a model frozen for the whole run saves zero moments for the frozen tensors.
#[test]
fn checkpoint_metadata_is_unchanged_without_freezing() {
    use ferrite_nn::Module;
    let (m, mut o) = fresh();
    let _ = train(&m, &mut o, 0, 2, 7);
    let path = tmp("nofreeze");
    checkpoint::save(&path, &m, &o, 2, 1, &[]).unwrap();
    let st = safetensors::SafeTensors::load(&path).unwrap();
    assert!(!st.metadata.contains_key(checkpoint::PARAM_STEPS));

    let m = Gpt::new(CFG, 3);
    m.freeze("wte");
    let mut o = AdamW::new(&m.parameter_tensors(), 0.1);
    let _ = train(&m, &mut o, 0, 2, 7);
    checkpoint::save(&path, &m, &o, 2, 1, &[]).unwrap();
    let st = safetensors::SafeTensors::load(&path).unwrap();
    let (shape, v) = &st.tensors["opt.m.wte"];
    assert_eq!(shape.as_slice(), &[CFG.vocab_size, CFG.n_embd]);
    assert!(v.iter().all(|&x| x == 0.0));
    assert_eq!(
        st.metadata[checkpoint::PARAM_STEPS].split(',').next(),
        Some("0")
    );
    std::fs::remove_file(&path).ok();
}
