//! A run that stops and resumes from a checkpoint must be bit-identical to one that never stopped.
//! This catches forgotten state: AdamW moments, the Adam step (bias correction), the data sampler.

use ferrite_nn::{AdamW, Config, Gpt, checkpoint, clip_grad_norm, cosine_lr};

const CFG: Config = Config {
    vocab_size: 23,
    ctx_len: 8,
    n_embd: 16,
    n_head: 2,
    n_layer: 2,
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
        clip_grad_norm(&params, 1.0);
        opt.step(&params, cosine_lr(step, 3, TOTAL, 3e-3, 3e-4));
        params.iter().for_each(|p| p.zero_grad());
        losses.push(loss.item());
    }
    (losses, rng)
}

fn fresh() -> (Gpt, AdamW) {
    let model = Gpt::new(CFG, 42);
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let opt = AdamW::new(&params, 0.1);
    (model, opt)
}

#[test]
fn resume_is_bit_identical() {
    // reference: 12 steps straight through
    let (m1, mut o1) = fresh();
    let (straight, _) = train(&m1, &mut o1, 0, TOTAL, 7);

    // 5 steps, checkpoint, then a brand-new process (new model + optimiser) resumes for the rest
    let path = std::env::temp_dir().join(format!(
        "ferrite_ckpt_test_{}.safetensors",
        std::process::id()
    ));
    let path = path.to_str().unwrap();
    let (m2, mut o2) = fresh();
    let (mut first, rng) = train(&m2, &mut o2, 0, 5, 7);
    checkpoint::save(path, &m2, &o2, 5, rng, &[("note", "test")]).unwrap();

    let (m3, mut o3) = fresh();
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
