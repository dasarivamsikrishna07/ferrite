//! LoRA / RSLoRA adapters (`ferrite_nn::lora`) and the loss-masked SFT objective: zero-init
//! equivalence, gradients only in adapters, merge == unmerged, KV-cache parity, adapter-file
//! round trips, finite-difference gradients, loss masking, and a toy fine-tune that lowers the loss.

use ferrite_core::{Tensor, no_grad};
use ferrite_nn::lora::{
    LoraAdapter, apply_adapter_file, is_lora_param, load_adapters, read_adapter_config,
    save_adapters,
};
use ferrite_nn::sft::{self, sft_row};
use ferrite_nn::{
    AdamW, Arch, Config, Gpt, IGNORE_INDEX, KvCache, Linear, LoraConfig, Module, SamplingConfig,
    clip_grad_norm,
};

fn cfg(arch: Arch) -> Config {
    Config {
        vocab_size: 32,
        ctx_len: 16,
        n_embd: 16,
        n_head: 4,
        n_layer: 2,
        arch,
    }
}

fn gqa() -> Arch {
    Arch {
        n_kv_head: Some(2),
        ..Arch::LLAMA
    }
}

fn lcfg(targets: &str) -> LoraConfig {
    LoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: targets.into(),
        seed: 5,
        ..LoraConfig::default()
    }
}

fn ids(n: usize, seed: u64) -> Vec<usize> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 32) as usize
        })
        .collect()
}

fn logits(m: &Gpt, x: &[usize], b: usize, t: usize) -> Vec<f32> {
    no_grad(|| m.forward(x, b, t).to_vec())
}

/// Give every `B` random values so the adapters actually change the output.
fn randomize_b(m: &Gpt, seed: u64) {
    for (i, (n, t)) in m.lora_parameters().into_iter().enumerate() {
        if n.ends_with("_b") {
            let v = Tensor::randn(t.shape(), 0.2, seed + i as u64).to_vec();
            t.update_data(|d| d.copy_from_slice(&v));
        }
    }
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
        .fold(0.0, f32::max)
}

#[test]
fn zero_init_adapters_leave_the_model_unchanged() {
    for arch in [Arch::GPT2, Arch::LLAMA, gqa()] {
        for targets in ["q,v", "all", "qkv,o", "k", "mlp"] {
            let base = Gpt::new(cfg(arch), 1);
            let mut m = Gpt::new(cfg(arch), 1);
            let names = m.add_lora(&lcfg(targets)).unwrap();
            assert!(!names.is_empty());
            let x = ids(2 * 9, 3);
            assert_eq!(
                logits(&m, &x, 2, 9),
                logits(&base, &x, 2, 9),
                "{arch:?} {targets}"
            );
        }
    }
}

#[test]
fn targets_names_and_counts() {
    let mut m = Gpt::new(cfg(gqa()), 1);
    let names = m.add_lora(&lcfg("q,v,o")).unwrap();
    assert_eq!(
        names,
        [
            "h0.attn.qkv[q]",
            "h0.attn.qkv[v]",
            "h0.attn.proj",
            "h1.attn.qkv[q]",
            "h1.attn.qkv[v]",
            "h1.attn.proj"
        ]
    );
    let p: Vec<(String, Vec<usize>)> = m
        .lora_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.shape().to_vec()))
        .collect();
    // C = 16, 2 kv heads of D = 4: v block is 8 columns
    assert_eq!(p[0], ("h0.attn.qkv.lora_q_a".into(), vec![16, 4]));
    assert_eq!(p[1], ("h0.attn.qkv.lora_q_b".into(), vec![4, 16]));
    assert_eq!(p[2], ("h0.attn.qkv.lora_v_a".into(), vec![16, 4]));
    assert_eq!(p[3], ("h0.attn.qkv.lora_v_b".into(), vec![4, 8]));
    assert_eq!(p[4], ("h0.attn.proj.lora_a".into(), vec![16, 4]));
    let trainable: Vec<String> = m
        .trainable_parameters()
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    let lora_names: Vec<String> = m.lora_parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(trainable, lora_names, "only adapters are trainable");
    let expect = 2 * ((16 * 4 + 4 * 16) + (16 * 4 + 4 * 8) + (16 * 4 + 4 * 16));
    assert_eq!(m.trainable_parameter_count(), expect);
    assert_eq!(
        m.parameter_count(),
        Gpt::new(cfg(gqa()), 1).parameter_count() + expect
    );
}

#[test]
fn bad_targets_are_errors_and_change_nothing() {
    let mut m = Gpt::new(cfg(Arch::GPT2), 1);
    assert!(m.add_lora(&lcfg("gate")).unwrap_err().contains("GELU"));
    assert!(m.add_lora(&lcfg("qkv,q")).unwrap_err().contains("overlaps"));
    assert!(m.add_lora(&lcfg("nope")).unwrap_err().contains("unknown"));
    assert!(
        m.add_lora(&LoraConfig {
            rank: 0,
            ..lcfg("q")
        })
        .is_err()
    );
    assert!(
        m.add_lora(&LoraConfig {
            dropout: 1.0,
            ..lcfg("q")
        })
        .is_err()
    );
    assert!(!m.has_lora());
    assert_eq!(
        m.trainable_parameter_count(),
        m.parameter_count(),
        "nothing was frozen"
    );
    m.add_lora(&lcfg("q")).unwrap();
    assert!(m.add_lora(&lcfg("v")).unwrap_err().contains("already"));
    let mut s = Gpt::new(cfg(Arch::LLAMA), 1);
    assert!(s.add_lora(&lcfg("fc")).unwrap_err().contains("SwiGLU"));
    let names = s.add_lora(&lcfg("mlp")).unwrap();
    assert_eq!(names[..3], ["h0.mlp.gate", "h0.mlp.up", "h0.mlp.proj"]);
}

#[test]
fn gradients_reach_only_the_adapters() {
    let mut m = Gpt::new(cfg(Arch::GPT2), 2);
    m.add_lora(&lcfg("all")).unwrap();
    let x = ids(2 * 8, 7);
    let y = ids(2 * 8, 8);
    m.loss(&x, &y, 2, 8).backward();
    for (n, t) in m.named_parameters() {
        if is_lora_param(&n) {
            let g = t.grad().unwrap_or_else(|| panic!("{n} has no gradient"));
            if n.ends_with("_b") {
                assert!(
                    g.iter().any(|&v| v != 0.0),
                    "{n}: B gets a gradient at once"
                );
            } else {
                // with B = 0 the gradient of A is exactly zero at the first step
                assert!(g.iter().all(|&v| v == 0.0), "{n}");
            }
        } else {
            assert!(t.grad().is_none(), "frozen {n} got a gradient");
            assert!(!t.is_tracked(), "{n} should be frozen");
        }
    }
}

#[test]
fn merge_matches_the_unmerged_forward_and_unmerge_restores() {
    for arch in [Arch::GPT2, gqa()] {
        let mut m = Gpt::new(cfg(arch), 3);
        m.add_lora(&LoraConfig {
            rslora: true,
            ..lcfg("q,k,v,o,mlp")
        })
        .unwrap();
        randomize_b(&m, 40);
        let x = ids(2 * 10, 9);
        let base_w: Vec<Vec<f32>> = m.blocks.iter().map(|b| b.attn.qkv.w.to_vec()).collect();
        let unmerged = logits(&m, &x, 2, 10);
        let plain = logits(&Gpt::new(cfg(arch), 3), &x, 2, 10);
        assert!(max_rel(&unmerged, &plain) > 1e-3, "adapters must matter");
        m.merge_lora();
        assert!(m.lora_merged());
        let merged = logits(&m, &x, 2, 10);
        assert!(max_rel(&merged, &unmerged) < 1e-5, "{arch:?}");
        // the KV-cache path sees merged weights too
        let mut c = KvCache::new(&m.cfg);
        let cached = m.forward_cached(&x[..10], &mut c);
        assert!(max_rel(&cached, &merged[..10 * 32]) < 1e-5);
        m.unmerge_lora();
        assert!(!m.lora_merged());
        for (b, w) in m.blocks.iter().zip(&base_w) {
            assert!(max_rel(&b.attn.qkv.w.to_vec(), w) < 1e-6);
        }
        assert!(max_rel(&logits(&m, &x, 2, 10), &unmerged) < 1e-5);
    }
}

#[test]
fn kv_cache_applies_unmerged_adapters() {
    for arch in [Arch::GPT2, Arch::LLAMA, gqa()] {
        let mut m = Gpt::new(cfg(arch), 4);
        m.add_lora(&lcfg("all")).unwrap();
        randomize_b(&m, 50);
        let x = ids(12, 11);
        let full = logits(&m, &x, 1, 12);
        let mut c = KvCache::new(&m.cfg);
        let mut got = m.forward_cached(&x[..7], &mut c);
        for &id in &x[7..] {
            got.extend(m.forward_cached(&[id], &mut c));
        }
        assert!(max_rel(&got, &full) < 1e-5, "{arch:?}");
        // generation with and without the cache agree
        assert_eq!(
            m.generate(&x[..3], 6, 0.0, 0, 1),
            m.generate_uncached(&x[..3], 6, 0.0, 0, 1)
        );
        // the batched KV cache runs the adapters too: same tokens as one sequence at a time
        let prompts = [x[..3].to_vec(), x[4..9].to_vec(), x[2..4].to_vec()];
        let g = SamplingConfig::greedy(5);
        let batch = m.generate_batch(&prompts, &g).unwrap();
        for (p, got) in prompts.iter().zip(&batch) {
            assert_eq!(
                got.tokens,
                m.generate_with(p, &g).unwrap().tokens,
                "{arch:?}"
            );
        }
    }
}

#[test]
fn remove_lora_merged_gives_a_plain_model_that_saves_and_loads() {
    let dir = std::env::temp_dir().join(format!("ferrite-lora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = Gpt::new(cfg(Arch::GPT2), 5);
    m.add_lora(&lcfg("q,v,fc")).unwrap();
    randomize_b(&m, 60);
    let x = ids(9, 12);
    let adapted = logits(&m, &x, 1, 9);
    m.merge_lora();
    let p = dir.join("merged.safetensors");
    let p = p.to_str().unwrap();
    assert!(m.save(p, &[]).is_err(), "merged + attached is refused");
    m.remove_lora(true);
    assert!(!m.has_lora());
    m.save(p, &[]).unwrap();
    let plain = Gpt::new(cfg(Arch::GPT2), 99);
    plain.load_weights(p).unwrap();
    assert!(max_rel(&logits(&plain, &x, 1, 9), &adapted) < 1e-5);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adapter_files_round_trip() {
    let dir = std::env::temp_dir().join(format!("ferrite-lora-rt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("adapter.safetensors");
    let path = path.to_str().unwrap();
    let lc = LoraConfig {
        rslora: true,
        dropout: 0.1,
        ..lcfg("q,v,down")
    };
    let mut m = Gpt::new(cfg(gqa()), 6);
    m.add_lora(&lc).unwrap();
    randomize_b(&m, 70);
    // a few optimizer steps so A changes and there is AdamW state
    let params: Vec<Tensor> = m.lora_parameters().into_iter().map(|(_, t)| t).collect();
    let mut opt = AdamW::new(&params, 0.0);
    let (x, y) = (ids(16, 13), ids(16, 14));
    for _ in 0..3 {
        m.loss(&x, &y, 2, 8).backward();
        opt.step(&params, 1e-2);
        params.iter().for_each(|p| p.zero_grad());
    }
    save_adapters(path, &m, &lc, Some(&opt), &[("note", "hi")]).unwrap();
    let want = logits(&m, &x, 2, 8);

    // only adapter tensors (and their moments) are in the file
    let st = ferrite_core::safetensors::SafeTensors::load(path).unwrap();
    assert!(st.tensors.keys().all(|k| is_lora_param(k)));
    assert_eq!(st.tensors.len(), 3 * params.len());
    assert_eq!(st.metadata.get("note").map(String::as_str), Some("hi"));
    assert_eq!(read_adapter_config(path).unwrap().describe(), lc.describe());

    // onto a fresh base: the file describes the adapters
    let mut fresh = Gpt::new(cfg(gqa()), 6);
    let got = apply_adapter_file(path, &mut fresh).unwrap();
    assert_eq!(got.describe(), lc.describe());
    assert_eq!(logits(&fresh, &x, 2, 8), want, "bit-identical after reload");

    // resume: weights and optimizer state
    let mut again = Gpt::new(cfg(gqa()), 6);
    again.add_lora(&lc).unwrap();
    let p2: Vec<Tensor> = again
        .lora_parameters()
        .into_iter()
        .map(|(_, t)| t)
        .collect();
    let mut opt2 = AdamW::new(&p2, 0.0);
    load_adapters(path, &again, Some(&mut opt2)).unwrap();
    assert_eq!(opt2.steps_taken(), opt.steps_taken());
    assert_eq!(opt2.moments(), opt.moments());
    assert_eq!(opt2.param_steps(), opt.param_steps());

    // refused: a different base, different adapters, a model without adapters
    let mut other = Gpt::new(cfg(Arch::GPT2), 6);
    assert!(apply_adapter_file(path, &mut other).is_err());
    assert!(!other.has_lora());
    let mut diff = Gpt::new(cfg(gqa()), 6);
    diff.add_lora(&lcfg("q")).unwrap();
    let before = logits(&diff, &x, 2, 8);
    assert!(load_adapters(path, &diff, None).is_err());
    assert_eq!(logits(&diff, &x, 2, 8), before, "unchanged on error");
    assert!(load_adapters(path, &Gpt::new(cfg(gqa()), 6), None).is_err());
    // a file without optimizer state cannot resume an optimizer
    save_adapters(path, &m, &lc, None, &[]).unwrap();
    assert!(load_adapters(path, &again, Some(&mut opt2)).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scaling_lora_and_rslora() {
    let c = LoraConfig {
        rank: 16,
        alpha: 32.0,
        ..LoraConfig::default()
    };
    assert_eq!(c.scaling(), 2.0);
    let r = LoraConfig { rslora: true, ..c };
    assert_eq!(r.scaling(), 8.0);
    assert_eq!(
        LoraConfig::parse(&r.describe()).unwrap().describe(),
        r.describe()
    );
    assert!(LoraConfig::parse("rank=2\nbogus=1\n").is_err());
}

#[test]
fn column_block_adapter_values_and_gradients() {
    // a [4 -> 6] layer with an adapter on columns 2..5 only
    let mut l = Linear::new(4, 6, true, 0.5, 1);
    let ad = LoraAdapter::new(4, 3, 2, "v", 2, 1.5, 0.0, 9);
    let bv = Tensor::randn(&[2, 3], 0.5, 10).to_vec();
    ad.b.update_data(|d| d.copy_from_slice(&bv));
    l.add_adapter(ad).unwrap();
    assert!(
        l.add_adapter(LoraAdapter::new(4, 2, 4, "x", 2, 1.0, 0.0, 1))
            .unwrap_err()
            .contains("overlap")
    );
    assert!(
        l.add_adapter(LoraAdapter::new(4, 2, 5, "y", 2, 1.0, 0.0, 1))
            .is_err()
    );
    let x = Tensor::randn(&[3, 4], 1.0, 2).requires_grad();
    let y = no_grad(|| l.forward(&x)).to_vec();
    let base = no_grad(|| x.matmul(&l.w).add(l.b.as_ref().unwrap())).to_vec();
    let (a, b) = (l.lora[0].a.to_vec(), l.lora[0].b.to_vec());
    let xv = x.to_vec();
    for r in 0..3 {
        for j in 0..6 {
            let mut d = 0.0f32;
            if (2..5).contains(&j) {
                for k in 0..2 {
                    let h: f32 = (0..4).map(|i| xv[r * 4 + i] * a[i * 2 + k]).sum();
                    d += h * b[k * 3 + (j - 2)];
                }
            }
            let want = base[r * 6 + j] + 1.5 * d;
            assert!((y[r * 6 + j] - want).abs() < 1e-5, "row {r} col {j}");
        }
    }
    // finite differences through the column-block concat, w.r.t. x, A and B
    let wrt = [x.clone(), l.lora[0].a.clone(), l.lora[0].b.clone()];
    let out = l.forward(&x);
    let rnd = Tensor::randn(out.shape(), 1.0, 99).to_vec();
    wrt.iter().for_each(|t| t.zero_grad());
    out.backward_with(&rnd);
    let objective = || -> f64 {
        let y = no_grad(|| l.forward(&x)).to_vec();
        y.iter().zip(&rnd).map(|(&a, &b)| a as f64 * b as f64).sum()
    };
    let eps = 1e-2f32;
    for (ti, t) in wrt.iter().enumerate() {
        let g = t.grad().unwrap();
        for i in 0..t.numel() {
            let o = t.data()[i];
            t.update_data(|d| d[i] = o + eps);
            let up = objective();
            t.update_data(|d| d[i] = o - eps);
            let down = objective();
            t.update_data(|d| d[i] = o);
            let num = (up - down) / (2.0 * eps as f64);
            assert!(
                (num - g[i] as f64).abs() <= 5e-3 + 1e-2 * (g[i] as f64).abs(),
                "input {ti}[{i}]: analytic {}, numeric {num}",
                g[i]
            );
        }
    }
    assert!(
        l.w.grad().is_some(),
        "an unfrozen base still trains if asked"
    );
}

#[test]
fn dropout_is_training_only_and_reproducible() {
    let mut m = Gpt::new(cfg(Arch::GPT2), 7);
    m.add_lora(&LoraConfig {
        dropout: 0.5,
        ..lcfg("q,v")
    })
    .unwrap();
    randomize_b(&m, 80);
    let x = ids(8, 15);
    let eval1 = logits(&m, &x, 1, 8);
    let eval2 = logits(&m, &x, 1, 8);
    assert_eq!(eval1, eval2, "no dropout under no_grad");
    m.reseed_lora_dropout(3);
    let t1 = m.forward(&x, 1, 8).to_vec();
    m.reseed_lora_dropout(3);
    let t2 = m.forward(&x, 1, 8).to_vec();
    let t3 = m.forward(&x, 1, 8).to_vec();
    assert_eq!(t1, t2, "same seed, same masks");
    assert_ne!(t1, t3, "the stream advances");
    assert_ne!(t1, eval1, "dropout active while recording gradients");
}

#[test]
fn masked_loss_counts_only_response_targets() {
    let m = Gpt::new(cfg(Arch::GPT2), 8);
    let (b, t) = (2, 6);
    let x = ids(b * t, 16);
    let full = ids(b * t, 17);
    // no ignored target: bit-identical to the plain loss
    assert_eq!(
        m.loss_masked(&x, &full, b, t, IGNORE_INDEX).item(),
        m.loss(&x, &full, b, t).item()
    );
    let keep = [1usize, 2, 7, 11];
    let masked: Vec<usize> = (0..b * t)
        .map(|i| {
            if keep.contains(&i) {
                full[i]
            } else {
                IGNORE_INDEX
            }
        })
        .collect();
    let lg = m.forward(&x, b, t);
    let manual = lg
        .index_select(0, &keep)
        .cross_entropy(&keep.map(|i| full[i]))
        .item();
    let got = m.loss_masked(&x, &masked, b, t, IGNORE_INDEX);
    assert!(
        (got.item() - manual).abs() < 1e-6,
        "{} vs {manual}",
        got.item()
    );
    // ignored positions get exactly zero gradient on their logits
    let lg = m.forward(&x, b, t);
    let lg_leaf = lg.detach().requires_grad();
    lg_leaf
        .cross_entropy_masked(&masked, IGNORE_INDEX)
        .backward();
    let g = lg_leaf.grad().unwrap();
    for r in 0..b * t {
        let row = &g[r * 32..(r + 1) * 32];
        assert_eq!(row.iter().all(|&v| v == 0.0), !keep.contains(&r), "row {r}");
    }
    // changing an ignored target (e.g. what a prompt token is) changes nothing
    let mut other = masked.clone();
    other[0] = IGNORE_INDEX;
    assert_eq!(
        m.loss_masked(&x, &other, b, t, IGNORE_INDEX).item(),
        got.item()
    );
}

#[test]
fn lora_sft_lowers_the_loss_on_a_toy_task() {
    // task: prompt [a, b, SEP] -> response [(a + b) % 16, (a * b) % 16], eos 31
    let (sep, eos, t) = (30usize, 31usize, 6usize);
    let rows: Vec<sft::SftRow> = (0..16usize)
        .flat_map(|a| (0..16usize).map(move |b| (a, b)))
        .filter(|(a, b)| (a + 3 * b) % 5 == 0)
        .map(|(a, b)| {
            sft_row(&[a, b, sep], &[(a + b) % 16, (a * b) % 16], Some(eos), t, 0).unwrap()
        })
        .collect();
    assert!(rows.len() >= 40);
    assert!(rows.iter().all(|r| r.supervised() == 3));
    let mut m = Gpt::new(cfg(Arch::GPT2), 9);
    // a "pre-trained" stand-in: the tied embedding / output head is frozen under LoRA, and at its
    // N(0, 0.02) init it caps the logits near ±0.3, so no adapter could fit anything; give it
    // the scale a trained table has
    let wte = Tensor::randn(m.wte.weight.shape(), 1.0, 77).to_vec();
    m.wte.weight.update_data(|d| d.copy_from_slice(&wte));
    let frozen: Vec<(String, Vec<u32>)> = m
        .named_parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_vec().iter().map(|v| v.to_bits()).collect()))
        .collect();
    m.add_lora(&LoraConfig {
        rank: 8,
        alpha: 16.0,
        targets: "all".into(),
        seed: 1,
        ..LoraConfig::default()
    })
    .unwrap();
    let params: Vec<Tensor> = m.lora_parameters().into_iter().map(|(_, t)| t).collect();
    let mut opt = AdamW::new(&params, 0.0);
    let refs: Vec<&sft::SftRow> = rows.iter().collect();
    let (x, y) = sft::batch(&refs);
    let n = rows.len();
    let eval = || no_grad(|| m.loss_masked(&x, &y, n, t, IGNORE_INDEX).item());
    let before = eval();
    for _ in 0..60 {
        m.loss_masked(&x, &y, n, t, IGNORE_INDEX).backward();
        clip_grad_norm(&params, 1.0).unwrap();
        opt.step(&params, 1e-2);
        params.iter().for_each(|p| p.zero_grad());
    }
    let after = eval();
    assert!(
        after < 0.5 * before,
        "LoRA fine-tuning should at least halve the loss: {before} -> {after}"
    );
    for (name, bits) in frozen {
        let now: Vec<u32> = m
            .named_parameters()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap()
            .1
            .to_vec()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(now, bits, "base parameter {name} changed");
    }
}

/// A LoRA-adapted tiny model on the GPU against the same model on the CPU: loss and every
/// parameter gradient (adapters and base), with column-block adapters (`q,v,o`: the zero-padded
/// concat path) and full-width ones (`all`), with and without adapter dropout. One GPU model gets
/// its adapters before the move, one after (`add_adapter` puts them on the layer's device).
/// Merging on the GPU (a host round trip) must leave the logits as they were.
#[cfg(feature = "cuda")]
#[test]
fn lora_on_gpu_matches_cpu() {
    use ferrite_core::Device;
    let gpu = Device::Cuda(0);
    for arch in [Arch::GPT2, gqa()] {
        for (targets, dropout) in [("q,v,o", 0.0), ("all", 0.0), ("all", 0.1)] {
            let lc = LoraConfig {
                dropout,
                ..lcfg(targets)
            };
            let cpu = {
                let mut m = Gpt::new(cfg(arch), 1);
                m.add_lora(&lc).unwrap();
                randomize_b(&m, 9);
                m
            };
            let early = {
                let mut m = Gpt::new(cfg(arch), 1);
                m.add_lora(&lc).unwrap();
                randomize_b(&m, 9);
                m.move_to(gpu);
                m
            };
            let late = {
                let mut m = Gpt::new(cfg(arch), 1);
                m.move_to(gpu);
                m.add_lora(&lc).unwrap();
                randomize_b(&m, 9);
                m
            };
            let (x, y) = (ids(2 * 9, 3), ids(2 * 9, 4));
            let lc_ = cpu.loss(&x, &y, 2, 9);
            lc_.backward();
            for (which, m) in [("lora before move", &early), ("lora after move", &late)] {
                for (_, p) in m.parameters() {
                    assert_eq!(p.device(), gpu, "{which}: a parameter stayed on the CPU");
                }
                let lg = m.loss(&x, &y, 2, 9);
                assert_eq!(lg.device(), gpu);
                lg.backward();
                let what = format!("{arch:?} {targets} dropout {dropout} {which}");
                assert!(
                    (lg.item() - lc_.item()).abs() < 1e-5,
                    "{what}: loss {} vs {}",
                    lg.item(),
                    lc_.item()
                );
                let mut worst = 0.0f32;
                for ((n, pc), (_, pg)) in cpu.parameters().into_iter().zip(m.parameters()) {
                    // add_lora freezes the base: frozen parameters have no gradient on either side
                    let (gc, gg) = match (pc.grad(), pg.grad()) {
                        (Some(gc), Some(gg)) => (gc, gg),
                        (None, None) => continue,
                        (c, g) => panic!(
                            "{what} {n}: gradient on cpu {} / gpu {}",
                            c.is_some(),
                            g.is_some()
                        ),
                    };
                    let scale = gc.iter().fold(0.0f32, |s, v| s.max(v.abs())).max(1e-6);
                    for (a, b) in gg.iter().zip(&gc) {
                        let e = (a - b).abs() / scale;
                        worst = worst.max(e);
                        assert!(e < 1e-4, "{what} {n}: gpu {a} vs cpu {b}");
                    }
                }
                eprintln!("{what}: loss {:.6}, worst grad err {worst:.2e}", lg.item());
            }
            // merging folds the adapters into w (on the host for a GPU weight)
            let before = logits(&early, &x, 2, 9);
            early.merge_lora();
            let after = logits(&early, &x, 2, 9);
            assert!(
                max_rel(&after, &before) < 1e-4,
                "{arch:?} {targets}: merge changed logits"
            );
        }
    }
}
