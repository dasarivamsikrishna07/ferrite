use std::path::PathBuf;

use ferrite_core::safetensors::SafeTensors;
use ferrite_nn::{AdamW, Config, Gpt, clip_grad_norm, cosine_lr};

fn golden(name: &str) -> Option<SafeTensors> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../reference/golden")
        .join(name);
    p.exists()
        .then(|| SafeTensors::load(&p).expect("readable golden file"))
}

#[test]
fn parameter_count_matches_gpt2() {
    // The published GPT-2 small (vocab 50257) has 124,439,808 parameters.
    let cfg = Config {
        vocab_size: 50257,
        ..Config::gpt2_small()
    };
    assert_eq!(cfg.num_params(), 124_439_808);
    let tiny = Config {
        vocab_size: 37,
        ctx_len: 8,
        n_embd: 16,
        n_head: 2,
        n_layer: 2,
    };
    assert_eq!(Gpt::new(tiny, 0).num_params(), tiny.num_params());
}

/// The whole model (forward loss and every parameter gradient) against the PyTorch reference.
#[test]
fn gpt_tiny_matches_pytorch() {
    let Some(st) = golden("gpt_tiny.safetensors") else {
        eprintln!("SKIP: reference/golden/gpt_tiny.safetensors not generated yet");
        return;
    };
    let cfg = Config {
        vocab_size: 37,
        ctx_len: 8,
        n_embd: 16,
        n_head: 2,
        n_layer: 2,
    };
    let model = Gpt::new(cfg, 0);
    for (name, t) in model.parameters() {
        let v = st
            .values(&format!("p.{name}"))
            .unwrap_or_else(|| panic!("golden lacks p.{name}"));
        t.update_data(|d| d.copy_from_slice(v));
    }
    let to_ids = |n: &str| {
        st.values(n)
            .unwrap()
            .iter()
            .map(|&x| x as usize)
            .collect::<Vec<_>>()
    };
    let (ids, targets) = (to_ids("in0"), to_ids("in1"));
    let (b, t) = (2, 8);

    let loss = model.loss(&ids, &targets, b, t);
    let want = st.values("out").unwrap()[0];
    assert!(
        (loss.item() - want).abs() < 1e-5,
        "loss {} vs pytorch {want}",
        loss.item()
    );

    loss.backward();
    let mut worst = 0.0f32;
    for (name, p) in model.parameters() {
        let g = p.grad().unwrap_or_else(|| panic!("no grad for {name}"));
        let want = st.values(&format!("grad.p.{name}")).unwrap();
        let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
        for (a, w) in g.iter().zip(want) {
            let err = (a - w).abs() / scale;
            worst = worst.max(err);
            assert!(err < 1e-4, "{name}: {a} vs {w}");
        }
    }
    eprintln!(
        "gpt_tiny: loss {:.6} (pytorch {want:.6}), worst grad err {worst:.2e} (relative to tensor max)",
        loss.item()
    );
}

/// A healthy model + optimizer can memorise one small batch. If this fails, a long run is pointless.
#[test]
fn overfits_one_batch() {
    let cfg = Config {
        vocab_size: 20,
        ctx_len: 16,
        n_embd: 32,
        n_head: 4,
        n_layer: 2,
    };
    let model = Gpt::new(cfg, 42);
    let params: Vec<_> = model.parameters().into_iter().map(|(_, t)| t).collect();
    let mut opt = AdamW::new(&params, 0.0);
    let (b, t) = (2, 16);
    let seq: Vec<usize> = (0..b * (t + 1)).map(|i| (i * 7 + 3) % 20).collect();
    let (mut ids, mut tgt) = (Vec::new(), Vec::new());
    for r in 0..b {
        let row = &seq[r * (t + 1)..(r + 1) * (t + 1)];
        ids.extend_from_slice(&row[..t]);
        tgt.extend_from_slice(&row[1..]);
    }
    let first = model.loss(&ids, &tgt, b, t).item();
    let mut last = first;
    for step in 0..150 {
        let loss = model.loss(&ids, &tgt, b, t);
        last = loss.item();
        loss.backward();
        clip_grad_norm(&params, 1.0);
        opt.step(&params, cosine_lr(step, 10, 150, 3e-3, 3e-4));
        params.iter().for_each(|p| p.zero_grad());
    }
    eprintln!("overfit: loss {first:.3} -> {last:.4}");
    assert!(
        first > 2.5,
        "initial loss should be near ln(20) = 3.0, got {first}"
    );
    assert!(
        last < 0.05,
        "failed to memorise one batch: final loss {last}"
    );
}

#[test]
fn checkpoint_round_trip() {
    let cfg = Config {
        vocab_size: 11,
        ctx_len: 4,
        n_embd: 8,
        n_head: 2,
        n_layer: 1,
    };
    let a = Gpt::new(cfg, 1);
    let path =
        std::env::temp_dir().join(format!("ferrite-ckpt-{}.safetensors", std::process::id()));
    let path = path.to_str().unwrap();
    a.save(path, &[("step", "0")]).unwrap();
    let b = Gpt::new(cfg, 2);
    b.load_weights(path).unwrap();
    let ids = [1, 2, 3, 4];
    assert_eq!(
        a.forward(&ids, 1, 4).to_vec(),
        b.forward(&ids, 1, 4).to_vec()
    );
    std::fs::remove_file(path).ok();
}

#[test]
fn lr_schedule_shape() {
    assert!((cosine_lr(0, 10, 100, 1.0, 0.1) - 0.1).abs() < 1e-6);
    assert!((cosine_lr(9, 10, 100, 1.0, 0.1) - 1.0).abs() < 1e-6);
    assert!((cosine_lr(100, 10, 100, 1.0, 0.1) - 0.1).abs() < 1e-6);
    let mid = cosine_lr(55, 10, 100, 1.0, 0.1);
    assert!((mid - 0.55).abs() < 1e-3, "{mid}");
}
