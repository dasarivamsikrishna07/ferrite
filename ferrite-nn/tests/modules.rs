//! The layers and the `Module` trait: shapes, names, gradients (finite differences), freezing.

use ferrite_core::{Tensor, no_grad};
use ferrite_nn::module::{name_matches, visit_child};
use ferrite_nn::{
    AdamW, Arch, CausalSelfAttention, Config, Embedding, FeedForward, Gpt, LayerNorm, Linear, Mlp,
    Module, Norm, NormLayer, RmsNorm, clip_grad_norm,
};

fn names(m: &dyn Module) -> Vec<String> {
    m.named_parameters().into_iter().map(|(n, _)| n).collect()
}

/// Central-difference gradient check of `loss = Σ f(x) ⊙ r` w.r.t. every value of every tensor in
/// `wrt` (all must be tracked leaves used by `f`).
fn gradcheck(label: &str, wrt: &[Tensor], f: &dyn Fn() -> Tensor) {
    let y = f();
    let r = Tensor::randn(y.shape(), 1.0, 99).to_vec();
    for t in wrt {
        t.zero_grad();
    }
    y.backward_with(&r);
    let objective = || -> f64 {
        let y = no_grad(f).to_vec();
        y.iter().zip(&r).map(|(&a, &b)| a as f64 * b as f64).sum()
    };
    let eps = 1e-2f32;
    for (ti, t) in wrt.iter().enumerate() {
        let analytic = t
            .grad()
            .unwrap_or_else(|| panic!("{label}: input {ti} got no gradient"));
        for i in 0..t.numel() {
            let orig = t.data()[i];
            t.update_data(|d| d[i] = orig + eps);
            let up = objective();
            t.update_data(|d| d[i] = orig - eps);
            let down = objective();
            t.update_data(|d| d[i] = orig);
            let numeric = (up - down) / (2.0 * eps as f64);
            let a = analytic[i] as f64;
            assert!(
                (numeric - a).abs() <= 5e-3 + 1e-2 * a.abs(),
                "{label}: input {ti}[{i}]: analytic {a}, numeric {numeric}"
            );
        }
    }
}

#[test]
fn linear_shapes_names_and_values() {
    let l = Linear::new(3, 5, true, 0.5, 1);
    assert_eq!(names(&l), ["w", "b"]);
    assert_eq!((l.in_features(), l.out_features()), (3, 5));
    assert_eq!(l.w.shape(), &[3, 5]);
    assert_eq!(l.b.as_ref().map(|b| b.to_vec()), Some(vec![0.0; 5]));
    assert!(l.w.is_tracked());
    l.b.as_ref()
        .unwrap()
        .update_data(|d| d.copy_from_slice(&[1., 2., 3., 4., 5.]));
    let x = Tensor::randn(&[2, 4, 3], 1.0, 2);
    let y = l.forward(&x);
    assert_eq!(y.shape(), &[2, 4, 5]);
    let (xv, wv, yv) = (x.to_vec(), l.w.to_vec(), y.to_vec());
    for r in 0..8 {
        for j in 0..5 {
            // x · w column j with the matmul kernels' multiply-add (fused on FMA CPUs)
            let col = [wv[j], wv[5 + j], wv[10 + j]];
            let s = ferrite_core::kernels::dot(&xv[r * 3..r * 3 + 3], &col);
            assert_eq!(yv[r * 5 + j], s + (j + 1) as f32);
        }
    }
    let nb = Linear::new(3, 5, false, 0.5, 1);
    assert_eq!(names(&nb), ["w"]);
    assert_eq!(nb.w.to_vec(), l.w.to_vec(), "same seed, same weights");
    assert_eq!(nb.parameter_count(), 15);
    assert_eq!(l.parameter_count(), 20);
}

#[test]
#[should_panic(expected = "does not fit weight")]
fn linear_from_tensors_checks_the_bias() {
    Linear::from_tensors(Tensor::zeros(&[3, 4]), Some(Tensor::zeros(&[3])));
}

#[test]
fn linear_gradcheck() {
    let l = Linear::new(4, 3, true, 0.5, 3);
    l.b.as_ref()
        .unwrap()
        .update_data(|d| d.copy_from_slice(&[0.1, -0.2, 0.3]));
    let x = Tensor::randn(&[2, 3, 4], 1.0, 4).requires_grad();
    let wrt = [x.clone(), l.w.clone(), l.b.clone().unwrap()];
    gradcheck("linear", &wrt, &|| l.forward(&x));
}

#[test]
fn embedding_rows_names_and_gradient() {
    let e = Embedding::new(7, 3, 1.0, 5);
    assert_eq!(names(&e), ["weight"]);
    assert_eq!((e.num_embeddings(), e.dim()), (7, 3));
    let ids = [4, 0, 4, 6];
    let y = e.forward(&ids, &[2, 2]);
    assert_eq!(y.shape(), &[2, 2, 3]);
    let w = e.weight.to_vec();
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(&y.to_vec()[i * 3..i * 3 + 3], &w[id * 3..id * 3 + 3]);
    }
    let wrt = [e.weight.clone()];
    gradcheck("embedding", &wrt, &|| e.forward(&ids, &[2, 2]).gelu());
    // a row that appears twice gets both contributions; an unused row gets zero
    let g = e.weight.grad().unwrap();
    assert!(g[3..6].iter().all(|&v| v == 0.0));
}

#[test]
fn norms_names_identity_init_and_gradcheck() {
    let ln = LayerNorm::new(6);
    assert_eq!(names(&ln), ["w", "b"]);
    let rms = RmsNorm::new(6);
    assert_eq!(names(&rms), ["w"]);
    let x = Tensor::randn(&[4, 6], 2.0, 6).requires_grad();
    // at initialisation LayerNorm gives zero mean / unit variance rows, RMSNorm unit-RMS rows
    for row in ln.forward(&x).to_vec().chunks(6) {
        let mean: f32 = row.iter().sum::<f32>() / 6.0;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 6.0;
        assert!(
            mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3,
            "{mean} {var}"
        );
    }
    for row in rms.forward(&x).to_vec().chunks(6) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / 6.0;
        assert!((ms - 1.0).abs() < 1e-3, "{ms}");
    }
    ln.w.update_data(|d| {
        d.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = 0.5 + i as f32 * 0.1)
    });
    ln.b.update_data(|d| {
        d.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = i as f32 * 0.05)
    });
    rms.w.update_data(|d| {
        d.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = 1.5 - i as f32 * 0.1)
    });
    let wrt = [x.clone(), ln.w.clone(), ln.b.clone()];
    gradcheck("layernorm", &wrt, &|| ln.forward(&x));
    let wrt = [x.clone(), rms.w.clone()];
    gradcheck("rmsnorm", &wrt, &|| rms.forward(&x));
    // the enum wrapper is the same layer under the same names
    let n = NormLayer::new(Norm::LayerNorm, 6);
    assert_eq!(names(&n), ["w", "b"]);
    assert_eq!(n.kind(), Norm::LayerNorm);
    assert!(n.bias().is_some());
    let n = NormLayer::new(Norm::RmsNorm, 6);
    assert_eq!(
        (names(&n), n.bias().is_none()),
        (vec!["w".to_string()], true)
    );
}

#[test]
fn mlps_names_shapes_and_gradcheck() {
    let mut s = 10;
    let mut next = || {
        s += 1;
        s
    };
    let gelu = FeedForward::new(Mlp::Gelu, 4, 8, true, 0.3, &mut next);
    assert_eq!(names(&gelu), ["fc.w", "fc.b", "proj.w", "proj.b"]);
    let swiglu = FeedForward::new(Mlp::SwiGlu, 4, 6, false, 0.3, &mut next);
    assert_eq!(names(&swiglu), ["gate.w", "up.w", "proj.w"]);
    assert_eq!((gelu.kind(), swiglu.kind()), (Mlp::Gelu, Mlp::SwiGlu));
    let x = Tensor::randn(&[2, 3, 4], 1.0, 7).requires_grad();
    for (label, m) in [("gelu mlp", &gelu), ("swiglu mlp", &swiglu)] {
        // non-zero weights everywhere so every path carries gradient
        for (_, p) in m.named_parameters() {
            if p.ndim() == 1 {
                p.update_data(|d| d.iter_mut().for_each(|v| *v = 0.1));
            } else {
                p.update_data(|d| d.iter_mut().for_each(|v| *v *= 10.0));
            }
        }
        assert_eq!(m.forward(&x).shape(), &[2, 3, 4]);
        let mut wrt = vec![x.clone()];
        wrt.extend(m.parameter_tensors());
        gradcheck(label, &wrt, &|| m.forward(&x));
    }
}

fn attention(n_head: usize, n_kv: usize, rope: bool, seed: u64) -> CausalSelfAttention {
    let c = 8;
    let d = c / n_head;
    let qkv = Linear::new(c, c + 2 * n_kv * d, true, 0.4, seed);
    let proj = Linear::new(c, c, true, 0.4, seed + 1);
    CausalSelfAttention::new(qkv, proj, n_head, n_kv, rope.then_some(10000.0))
}

#[test]
fn attention_names_shapes_causality_and_gradcheck() {
    for (h, kv, rope) in [(2, 2, false), (4, 2, true), (4, 1, false), (2, 1, true)] {
        let a = attention(h, kv, rope, 20);
        assert_eq!(names(&a), ["qkv.w", "qkv.b", "proj.w", "proj.b"]);
        assert_eq!((a.n_embd(), a.head_dim()), (8, 8 / h));
        let (b, t) = (2, 5);
        let x = Tensor::randn(&[b, t, 8], 1.0, 21).requires_grad();
        let y = a.forward(&x, b, t);
        assert_eq!(y.shape(), &[b, t, 8]);
        // causal: changing the last position leaves every earlier output unchanged
        let x2 = Tensor::from_vec(x.to_vec(), &[b, t, 8]);
        x2.update_data(|d| d[(t - 1) * 8..t * 8].iter_mut().for_each(|v| *v += 1.0));
        let y2 = a.forward(&x2, b, t);
        let (y1, y2) = (y.to_vec(), y2.to_vec());
        assert_eq!(y1[..(t - 1) * 8], y2[..(t - 1) * 8]);
        assert_ne!(y1[(t - 1) * 8..t * 8], y2[(t - 1) * 8..t * 8]);
        let mut wrt = vec![x.clone()];
        wrt.extend(a.parameter_tensors());
        let label = format!("attention h{h} kv{kv} rope {rope}");
        gradcheck(&label, &wrt, &|| a.forward(&x, b, t));
    }
}

/// Grouped-query attention is multi-head attention with each kv head's columns repeated.
#[test]
fn gqa_equals_mha_with_repeated_kv_heads() {
    let (c, h, kv) = (8, 4, 2);
    let d = c / h;
    let g = attention(h, kv, false, 30);
    let gw = g.qkv.w.to_vec();
    let gb = g.qkv.b.as_ref().unwrap().to_vec();
    let gwidth = c + 2 * kv * d;
    // MHA column layout is [3, H, D]: q heads, then k heads, then v heads
    let col = |part: usize, head: usize, j: usize| -> usize {
        match part {
            0 => head * d + j,
            1 => c + (head / (h / kv)) * d + j,
            _ => c + kv * d + (head / (h / kv)) * d + j,
        }
    };
    let mut mw = vec![0.0; c * 3 * c];
    let mut mb = vec![0.0; 3 * c];
    for part in 0..3 {
        for head in 0..h {
            for j in 0..d {
                let (dst, src) = (part * c + head * d + j, col(part, head, j));
                mb[dst] = gb[src];
                for r in 0..c {
                    mw[r * 3 * c + dst] = gw[r * gwidth + src];
                }
            }
        }
    }
    let qkv = Linear::from_tensors(
        Tensor::from_vec(mw, &[c, 3 * c]),
        Some(Tensor::from_vec(mb, &[3 * c])),
    );
    let proj = Linear::from_tensors(g.proj.w.clone(), g.proj.b.clone());
    let m = CausalSelfAttention::new(qkv, proj, h, h, None);
    let x = Tensor::randn(&[2, 6, c], 1.0, 31);
    let (yg, ym) = (g.forward(&x, 2, 6).to_vec(), m.forward(&x, 2, 6).to_vec());
    for (a, b) in yg.iter().zip(&ym) {
        assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "{a} vs {b}");
    }
}

fn tiny(arch: Arch, n_layer: usize) -> Config {
    Config {
        vocab_size: 11,
        ctx_len: 6,
        n_embd: 8,
        n_head: 2,
        n_layer,
        arch,
    }
}

#[test]
fn gpt_names_are_the_checkpoint_names() {
    let m = Gpt::new(tiny(Arch::GPT2, 1), 1);
    let expected = [
        "wte",
        "wpe",
        "h0.ln1.w",
        "h0.ln1.b",
        "h0.attn.qkv.w",
        "h0.attn.qkv.b",
        "h0.attn.proj.w",
        "h0.attn.proj.b",
        "h0.ln2.w",
        "h0.ln2.b",
        "h0.mlp.fc.w",
        "h0.mlp.fc.b",
        "h0.mlp.proj.w",
        "h0.mlp.proj.b",
        "lnf.w",
        "lnf.b",
    ];
    assert_eq!(names(&m), expected);
    let llama = Gpt::new(tiny(Arch::LLAMA, 1), 1);
    let expected = [
        "wte",
        "h0.ln1.w",
        "h0.attn.qkv.w",
        "h0.attn.proj.w",
        "h0.ln2.w",
        "h0.mlp.gate.w",
        "h0.mlp.up.w",
        "h0.mlp.proj.w",
        "lnf.w",
    ];
    assert_eq!(names(&llama), expected);
    // the inherent list, the trait list and the block's own names agree
    let p: Vec<String> = m.parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(p, names(&m));
    assert_eq!(m.num_params(), m.cfg.num_params());
    assert_eq!(m.parameter_count(), m.num_params());
    let mut block_names = Vec::new();
    visit_child("h0", &m.blocks[0], &mut |n, _| {
        block_names.push(n.to_string())
    });
    assert_eq!(block_names, expected_block(&m));
}

fn expected_block(m: &Gpt) -> Vec<String> {
    names(m)
        .into_iter()
        .filter(|n| n.starts_with("h0."))
        .collect()
}

#[test]
fn prefix_matching_is_by_dotted_component() {
    assert!(name_matches("h1.ln1.w", "h1"));
    assert!(name_matches("h1.ln1.w", "h1.ln1"));
    assert!(name_matches("h1.ln1.w", "h1.ln1.w"));
    assert!(name_matches("h1.ln1.w", ""));
    assert!(!name_matches("h10.ln1.w", "h1"));
    assert!(!name_matches("h1.ln1.w", "h1.ln"));
    let m = Gpt::new(tiny(Arch::GPT2, 11), 1);
    assert_eq!(m.freeze("h1"), 12, "h1 has 12 tensors; h10 must not match");
    assert!(
        m.named_parameters()
            .iter()
            .all(|(n, t)| t.is_tracked() != n.starts_with("h1."))
    );
    assert_eq!(m.freeze("nope"), 0);
    assert_eq!(m.unfreeze(""), m.parameters().len());
    assert_eq!(m.trainable_parameters().len(), m.parameters().len());
}

fn loss_and_backward(m: &Gpt) -> f32 {
    let ids: Vec<usize> = (0..12).map(|i| (i * 7 + 2) % 11).collect();
    let tg: Vec<usize> = (0..12).map(|i| (i * 5 + 1) % 11).collect();
    for (_, p) in m.parameters() {
        p.zero_grad();
    }
    let loss = m.loss(&ids, &tg, 2, 6);
    loss.backward();
    loss.item()
}

/// Frozen parameters get no gradient; every other gradient is bit-identical to the unfrozen run.
#[test]
fn freezing_skips_gradients_without_changing_the_others() {
    for arch in [Arch::GPT2, Arch::LLAMA] {
        let m = Gpt::new(tiny(arch, 2), 3);
        let l0 = loss_and_backward(&m);
        let full: Vec<Option<Vec<f32>>> = m.parameters().iter().map(|(_, p)| p.grad()).collect();
        assert_eq!(
            m.freeze("h0"),
            m.parameters()
                .iter()
                .filter(|(n, _)| n.starts_with("h0."))
                .count()
        );
        m.freeze("wte");
        let l1 = loss_and_backward(&m);
        assert_eq!(l0.to_bits(), l1.to_bits());
        for ((name, p), g) in m.parameters().iter().zip(&full) {
            if name == "wte" || name.starts_with("h0.") {
                assert_eq!(p.grad(), None, "{name} is frozen");
            } else {
                assert_eq!(&p.grad(), g, "{name}");
            }
        }
        let trainable = m.trainable_parameters();
        assert!(
            trainable
                .iter()
                .all(|(n, _)| n != "wte" && !n.starts_with("h0."))
        );
        let frozen_numel: usize = m
            .parameters()
            .iter()
            .filter(|(n, _)| n == "wte" || n.starts_with("h0."))
            .map(|(_, t)| t.numel())
            .sum();
        assert_eq!(m.trainable_parameter_count(), m.num_params() - frozen_numel);
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// AdamW leaves a frozen parameter's weights, moments and update count untouched, even with a
/// stale gradient attached, and its moments are never allocated if it was frozen from the start.
#[test]
fn adamw_does_not_touch_frozen_parameters() {
    let m = Gpt::new(tiny(Arch::GPT2, 2), 5);
    let params = m.parameter_tensors();
    let mut opt = AdamW::new(&params, 0.1);
    for _ in 0..2 {
        loss_and_backward(&m);
        opt.step(&params, 1e-2);
    }
    let names = names(&m);
    let is_frozen = |n: &str| name_matches(n, "h1.attn") || n == "lnf.b";
    m.freeze("h1.attn");
    m.freeze("lnf.b");
    // leave gradients from an unfrozen backward attached: AdamW must still skip them
    m.unfreeze("");
    loss_and_backward(&m);
    m.freeze("h1.attn");
    m.freeze("lnf.b");
    let before_w: Vec<Vec<u32>> = params.iter().map(|p| bits(&p.to_vec())).collect();
    let before_m: Vec<(Vec<u32>, Vec<u32>)> = opt
        .moments()
        .iter()
        .map(|(a, b)| (bits(a), bits(b)))
        .collect();
    opt.step(&params, 1e-2);
    assert_eq!(opt.steps_taken(), 3);
    for (i, n) in names.iter().enumerate() {
        let w = bits(&params[i].to_vec());
        let mo = opt.moments();
        let (mm, vv) = (&mo[i].0, &mo[i].1);
        if is_frozen(n) {
            assert!(
                params[i].grad().is_some(),
                "{n}: the stale gradient is still there"
            );
            assert_eq!(w, before_w[i], "{n}: weights");
            assert_eq!((bits(mm), bits(vv)), before_m[i], "{n}: moments");
            assert_eq!(opt.param_steps()[i], 2, "{n}: update count");
        } else {
            assert_ne!(w, before_w[i], "{n} should have been updated");
            assert_eq!(opt.param_steps()[i], 3, "{n}");
        }
    }
}

/// A parameter frozen when the optimizer is created gets no moment memory; when unfrozen later
/// its first update uses the bias correction of t = 1, exactly like a fresh optimizer.
#[test]
fn late_unfreeze_starts_with_fresh_bias_correction() {
    let m = Gpt::new(tiny(Arch::GPT2, 1), 6);
    m.freeze("wte");
    let params = m.parameter_tensors();
    let mut opt = AdamW::new(&params, 0.1);
    assert!(opt.moments()[0].0.is_empty() && opt.moments()[0].1.is_empty());
    for _ in 0..3 {
        loss_and_backward(&m);
        opt.step(&params, 1e-2);
    }
    assert!(
        opt.moments()[0].0.is_empty(),
        "never updated, never allocated"
    );
    assert_eq!(opt.param_steps()[0], 0);
    m.unfreeze("wte");
    loss_and_backward(&m);
    let (w0, g) = (params[0].to_vec(), params[0].grad().unwrap());
    // the same update from a fresh one-parameter optimizer
    let reference = Tensor::from_vec(w0, params[0].shape()).requires_grad();
    reference.set_grad(g);
    let mut fresh = AdamW::new(std::slice::from_ref(&reference), 0.1);
    fresh.step(std::slice::from_ref(&reference), 1e-2);
    opt.step(&params, 1e-2);
    assert_eq!(opt.param_steps()[0], 1);
    assert_eq!(bits(&params[0].to_vec()), bits(&reference.to_vec()));
    assert_eq!(opt.moments()[0], fresh.moments()[0]);
}

#[test]
fn clip_grad_norm_ignores_frozen_gradients() {
    let m = Gpt::new(tiny(Arch::GPT2, 1), 7);
    loss_and_backward(&m);
    let params = m.parameter_tensors();
    let n_all = clip_grad_norm(&params, f32::MAX).unwrap();
    m.freeze("wte");
    // a NaN in a frozen parameter's stale gradient is not a reason to skip the step
    params[0].set_grad(vec![f32::NAN; params[0].numel()]);
    let n_rest = clip_grad_norm(&params, f32::MAX).unwrap();
    assert!(n_rest < n_all);
    let rest: f64 = params[1..]
        .iter()
        .map(|p| {
            p.grad()
                .unwrap()
                .iter()
                .map(|&x| x as f64 * x as f64)
                .sum::<f64>()
        })
        .sum();
    assert_eq!(n_rest, rest.sqrt() as f32);
}

/// The design for adapters (M9): a wrapper that keeps the base layer's names and adds its own.
struct LoraLinear {
    base: Linear,
    a: Tensor,
    b: Tensor,
}

impl LoraLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.base.forward(x).add(&x.matmul(&self.a).matmul(&self.b))
    }
}

impl Module for LoraLinear {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        self.base.visit_parameters(f);
        f("lora_a", &self.a);
        f("lora_b", &self.b);
    }
}

#[test]
fn an_adapter_can_wrap_a_linear_and_train_alone() {
    let l = LoraLinear {
        base: Linear::new(4, 3, true, 0.5, 40),
        a: Tensor::randn(&[4, 2], 0.5, 41).requires_grad(),
        b: Tensor::zeros(&[2, 3]).requires_grad(),
    };
    assert_eq!(names(&l), ["w", "b", "lora_a", "lora_b"]);
    l.freeze("");
    l.unfreeze("lora_a");
    l.unfreeze("lora_b");
    let trainable: Vec<String> = l
        .trainable_parameters()
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(trainable, ["lora_a", "lora_b"]);
    let params = l.parameter_tensors();
    let base_before: Vec<Vec<u32>> = params[..2].iter().map(|p| bits(&p.to_vec())).collect();
    let mut opt = AdamW::new(&params, 0.0);
    let x = Tensor::randn(&[5, 4], 1.0, 42);
    let target = Tensor::randn(&[5, 3], 1.0, 43);
    let mut losses = Vec::new();
    for _ in 0..20 {
        for p in &params {
            p.zero_grad();
        }
        let d = l.forward(&x).sub(&target);
        let loss = d.mul(&d).mean();
        loss.backward();
        losses.push(loss.item());
        opt.step(&params, 3e-2);
    }
    assert!(losses[19] < losses[0], "{losses:?}");
    let base_after: Vec<Vec<u32>> = params[..2].iter().map(|p| bits(&p.to_vec())).collect();
    assert_eq!(base_before, base_after, "the frozen base never changes");
    assert!(
        opt.moments()[0].0.is_empty(),
        "no optimizer memory for the frozen base"
    );
}
