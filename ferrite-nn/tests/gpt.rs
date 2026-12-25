use std::path::PathBuf;

use ferrite_core::Device;
use ferrite_core::safetensors::SafeTensors;
use ferrite_nn::{AdamW, Arch, Config, Gpt, Mlp, Module, Norm, Pos, clip_grad_norm, cosine_lr};

/// A committed PyTorch golden file. Missing is a failure, not a skip: these files are the
/// evidence that the model matches PyTorch (regenerate with reference/make_golden.py).
fn golden(name: &str) -> SafeTensors {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../reference/golden")
        .join(name);
    assert!(
        p.exists(),
        "golden file {} is missing (it is committed; regenerate with reference/make_golden.py)",
        p.display()
    );
    SafeTensors::load(&p).expect("readable golden file")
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
        arch: Arch::GPT2,
    };
    assert_eq!(Gpt::new(tiny, 0).num_params(), tiny.num_params());
}

/// The whole model (forward loss and every parameter gradient) against a PyTorch reference file,
/// with the model's parameters on `device`.
fn check_against_pytorch(file: &str, cfg: Config, device: Device) {
    let st = golden(file);
    let model = Gpt::new(cfg, 0);
    for (name, t) in model.parameters() {
        let v = st
            .values(&format!("p.{name}"))
            .unwrap_or_else(|| panic!("golden lacks p.{name}"));
        t.update_data(|d| d.copy_from_slice(v));
    }
    // and the reference has no parameter the model lacks
    let n_ref = st.tensors.keys().filter(|k| k.starts_with("p.")).count();
    assert_eq!(
        n_ref,
        model.parameters().len(),
        "{file}: parameter sets differ"
    );
    model.move_to(device);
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
    assert_eq!(loss.device(), device);
    let want = st.values("out").unwrap()[0];
    assert!(
        (loss.item() - want).abs() < 1e-5,
        "{file}: loss {} vs pytorch {want}",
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
            assert!(err < 1e-4, "{file} {name}: {a} vs {w}");
        }
    }
    eprintln!(
        "{file} on {device}: loss {:.6} (pytorch {want:.6}), worst grad err {worst:.2e} \
         (relative to tensor max)",
        loss.item()
    );
}

const GPT_TINY: Config = Config {
    vocab_size: 37,
    ctx_len: 8,
    n_embd: 16,
    n_head: 2,
    n_layer: 2,
    arch: Arch::GPT2,
};

/// RMSNorm + RoPE + SwiGLU + grouped-query attention (4 query heads, 2 kv heads) + no biases.
const LLAMA_TINY: Config = Config {
    vocab_size: 37,
    ctx_len: 8,
    n_embd: 16,
    n_head: 4,
    n_layer: 2,
    arch: Arch {
        n_kv_head: Some(2),
        ..Arch::LLAMA
    },
};

#[test]
fn gpt_tiny_matches_pytorch() {
    check_against_pytorch("gpt_tiny.safetensors", GPT_TINY, Device::Cpu);
}

#[test]
fn llama_tiny_matches_pytorch() {
    check_against_pytorch("llama_tiny.safetensors", LLAMA_TINY, Device::Cpu);
}

/// The same PyTorch reference with the whole model on the GPU (forward and backward).
#[cfg(feature = "cuda")]
#[test]
fn gpt_tiny_matches_pytorch_on_gpu() {
    check_against_pytorch("gpt_tiny.safetensors", GPT_TINY, Device::Cuda(0));
}

#[cfg(feature = "cuda")]
#[test]
fn llama_tiny_matches_pytorch_on_gpu() {
    check_against_pytorch("llama_tiny.safetensors", LLAMA_TINY, Device::Cuda(0));
}

/// Every combination of the switches: the shape-derived count equals the built model's.
#[test]
fn parameter_count_formula_matches_every_variant() {
    for norm in [Norm::LayerNorm, Norm::RmsNorm] {
        for pos in [Pos::Learned, Pos::Rope] {
            for mlp in [Mlp::Gelu, Mlp::SwiGlu] {
                for n_kv_head in [None, Some(2), Some(1)] {
                    for bias in [true, false] {
                        let cfg = Config {
                            vocab_size: 29,
                            ctx_len: 8,
                            n_embd: 24,
                            n_head: 4,
                            n_layer: 2,
                            arch: Arch {
                                norm,
                                pos,
                                mlp,
                                n_kv_head,
                                mlp_hidden: None,
                                bias,
                            },
                        };
                        let m = Gpt::new(cfg, 3);
                        assert_eq!(m.num_params(), cfg.num_params(), "{cfg:?}");
                        let names: Vec<String> =
                            m.parameters().into_iter().map(|(n, _)| n).collect();
                        let unique: std::collections::BTreeSet<_> = names.iter().collect();
                        assert_eq!(unique.len(), names.len(), "duplicate names in {cfg:?}");
                    }
                }
            }
        }
    }
    // the SwiGLU hidden-size rule: 8·round(C/3), so 3·C·H ≈ GELU's 2·C·4C
    let c = |n_embd| Config {
        vocab_size: 1,
        ctx_len: 1,
        n_embd,
        n_head: 1,
        n_layer: 1,
        arch: Arch::LLAMA,
    };
    assert_eq!(c(128).mlp_hidden(), 344);
    assert_eq!(c(16).mlp_hidden(), 40);
    assert_eq!(c(768).mlp_hidden(), 2048);
}

/// Arch::GPT2 keeps the exact config string earlier versions wrote into checkpoints.
#[test]
fn gpt2_describe_is_the_legacy_string() {
    let cfg = Config {
        vocab_size: 108,
        ctx_len: 128,
        n_embd: 128,
        n_head: 4,
        n_layer: 4,
        arch: Arch::GPT2,
    };
    assert_eq!(
        cfg.describe(),
        "Config { vocab_size: 108, ctx_len: 128, n_embd: 128, n_head: 4, n_layer: 4 }"
    );
    let llama = Config {
        arch: Arch::LLAMA,
        ..cfg
    };
    assert_ne!(llama.describe(), cfg.describe());
}

/// Each modern variant still learns: it memorises one batch like GPT-2 does.
#[test]
fn every_variant_overfits_one_batch() {
    let variants = [
        Arch {
            norm: Norm::RmsNorm,
            ..Arch::GPT2
        },
        Arch {
            pos: Pos::Rope,
            ..Arch::GPT2
        },
        Arch {
            mlp: Mlp::SwiGlu,
            ..Arch::GPT2
        },
        Arch {
            n_kv_head: Some(2),
            ..Arch::GPT2
        },
        Arch {
            n_kv_head: Some(1),
            ..Arch::LLAMA
        },
    ];
    for arch in variants {
        let cfg = Config {
            vocab_size: 20,
            ctx_len: 16,
            n_embd: 32,
            n_head: 4,
            n_layer: 2,
            arch,
        };
        let (first, last) = overfit(cfg);
        eprintln!("{arch:?}: loss {first:.3} -> {last:.4}");
        assert!(last < 0.05, "{arch:?} failed to memorise: {last}");
    }
}

fn overfit(cfg: Config) -> (f32, f32) {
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
        clip_grad_norm(&params, 1.0).expect("finite gradients");
        opt.step(&params, cosine_lr(step, 10, 150, 3e-3, 3e-4));
        params.iter().for_each(|p| p.zero_grad());
    }
    (first, last)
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
        arch: Arch::GPT2,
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
        clip_grad_norm(&params, 1.0).expect("finite gradients");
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
        arch: Arch::GPT2,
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
