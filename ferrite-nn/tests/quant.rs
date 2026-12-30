//! Weight-only INT8 / INT4 models ([`QuantGpt`]): quantization error, bit-exact equality with
//! the dequantized f32 model (logits, single and batched generation), files, refusals and
//! perplexity.

use std::collections::BTreeMap;

use ferrite_core::safetensors::{self, Dtype, RawTensor};
use ferrite_nn::quant::{Bits, QuantGpt, QuantSpec};
use ferrite_nn::{
    Arch, BatchKvCache, Config, Decoder, Gpt, KvCache, LoraConfig, Module, SamplingConfig, eval,
};

/// Edits the tensors and metadata of a file before it is written back.
type FileEdit = dyn Fn(&mut BTreeMap<String, RawTensor>, &mut BTreeMap<String, String>);

fn model_with(arch: Arch, seed: u64) -> Gpt {
    let cfg = Config {
        vocab_size: 300, // not a multiple of 16: a partial last panel in the head
        ctx_len: 48,
        n_embd: 64,
        n_head: 4,
        n_layer: 2,
        arch,
    };
    let m = Gpt::new(cfg, seed);
    // non-trivial norms and biases, so every f32 tensor matters
    for (i, (name, p)) in m.named_parameters().into_iter().enumerate() {
        if name.ends_with(".b") || name.contains("ln") {
            p.update_data(|d| {
                for (j, v) in d.iter_mut().enumerate() {
                    *v += 0.01 * (((i * 31 + j * 7) % 13) as f32 - 6.0);
                }
            });
        }
    }
    m
}

fn gpt2() -> Gpt {
    model_with(Arch::GPT2, 7)
}

/// RMSNorm, RoPE, SwiGLU (hidden 168: a partial last group), no biases, grouped-query attention.
fn llama_gqa() -> Gpt {
    model_with(
        Arch {
            n_kv_head: Some(2),
            ..Arch::LLAMA
        },
        9,
    )
}

fn specs() -> Vec<QuantSpec> {
    let mut v = Vec::new();
    for bits in [Bits::Int8, Bits::Int4] {
        for group_size in [32, 64] {
            for head in [Some(Bits::Int8), Some(Bits::Int4), None] {
                v.push(QuantSpec {
                    bits,
                    group_size,
                    head,
                });
            }
        }
    }
    v
}

fn ids(n: usize, salt: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 37 + 11 + salt * 101) % 300).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// ‖a − b‖ / ‖b‖.
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| ((x - y) as f64).powi(2))
        .sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("ferrite-quant-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().into_owned()
}

#[test]
fn dequantized_weights_are_within_half_a_step() {
    for model in [gpt2(), llama_gqa()] {
        for spec in [QuantSpec::new(Bits::Int8), QuantSpec::new(Bits::Int4)] {
            let q = QuantGpt::quantize(&model, spec).unwrap();
            let d = q.dequantize();
            for ((name, p), (dname, dp)) in model
                .named_parameters()
                .into_iter()
                .zip(d.named_parameters())
            {
                assert_eq!(name, dname);
                let (a, b) = (p.to_vec(), dp.to_vec());
                if (name.ends_with(".w") && p.ndim() == 2) || name == "wte" {
                    // a quantized matrix: every error within half its group's step, which is
                    // at most the matrix maximum / qmax
                    let qmax = match (name.as_str(), spec.head) {
                        ("wte", Some(h)) => h.qmax(),
                        _ => spec.bits.qmax(),
                    } as f32;
                    let amax = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let worst = a
                        .iter()
                        .zip(&b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let step = amax / qmax;
                    assert!(
                        worst <= 0.5 * step * 1.001,
                        "{name} {}: worst error {worst}, half step bound {}",
                        spec.describe(),
                        0.5 * step
                    );
                    assert!(worst > 0.0, "{name} was not quantized");
                } else {
                    assert_eq!(bits(&a), bits(&b), "{name} must stay f32");
                }
            }
        }
    }
}

#[test]
fn quantized_logits_equal_the_dequantized_f32_model_bit_for_bit() {
    for (arch, model) in [("gpt2", gpt2()), ("llama-gqa", llama_gqa())] {
        for spec in specs() {
            let q = QuantGpt::quantize(&model, spec).unwrap();
            let d = q.dequantize();
            let what = format!("{arch} {}", spec.describe());
            // prefill of 5 rows (the f32 path's GEMM), then 2 rows (its axpy path), then decode
            let (mut cq, mut cd) = (KvCache::new(&model.cfg), KvCache::new(&model.cfg));
            for (step, chunk) in [ids(5, 0), ids(2, 1), ids(1, 2), ids(1, 3)]
                .iter()
                .enumerate()
            {
                let lq = q.forward_cached(chunk, &mut cq);
                let ld = d.forward_cached(chunk, &mut cd);
                assert_eq!(bits(&lq), bits(&ld), "{what} step {step}");
            }
            // and the uncached full forward of the dequantized model (the cache is exact)
            let all: Vec<usize> = [ids(5, 0), ids(2, 1), ids(1, 2), ids(1, 3)].concat();
            let full = ferrite_core::no_grad(|| d.forward(&all, 1, all.len()).to_vec());
            let mut c = KvCache::new(&model.cfg);
            let lq = q.forward_cached(&all, &mut c);
            assert_eq!(bits(&lq), bits(&full), "{what}: cached vs full forward");
        }
    }
}

#[test]
fn quantized_generation_equals_dequantized_generation() {
    for (arch, model) in [("gpt2", gpt2()), ("llama-gqa", llama_gqa())] {
        for spec in [
            QuantSpec::new(Bits::Int8),
            QuantSpec::new(Bits::Int4),
            QuantSpec {
                head: Some(Bits::Int4),
                group_size: 64,
                ..QuantSpec::new(Bits::Int4)
            },
        ] {
            let q = QuantGpt::quantize(&model, spec).unwrap();
            let d = q.dequantize();
            let what = format!("{arch} {}", spec.describe());
            let greedy = SamplingConfig::greedy(40);
            let sampled = SamplingConfig {
                temperature: 0.9,
                top_k: 50,
                top_p: 0.95,
                repetition_penalty: 1.1,
                max_new_tokens: 60, // prompt + 60 > ctx 48: the window slides and re-prefills
                seed: 3,
                ..SamplingConfig::default()
            };
            for cfg in [&greedy, &sampled] {
                let p = ids(7, 4);
                let gq = q.generate_with(&p, cfg).unwrap();
                let gd = d.generate_with(&p, cfg).unwrap();
                assert_eq!(gq, gd, "{what} {cfg:?}");
                // streaming yields the same tokens
                let streamed: Vec<usize> = q.stream(&p, cfg).unwrap().collect();
                assert_eq!(streamed, gq.tokens, "{what}");
                // batched, ragged prompts: each row equals the dequantized batch and the single run
                let prompts = vec![ids(3, 5), ids(9, 6), ids(1, 7), ids(5, 8)];
                let bq = q.generate_batch(&prompts, cfg).unwrap();
                let bd = d.generate_batch(&prompts, cfg).unwrap();
                assert_eq!(bq, bd, "{what} batch");
                for (r, pr) in prompts.iter().enumerate() {
                    let one = SamplingConfig {
                        seed: cfg.seed + r as u64,
                        ..cfg.clone()
                    };
                    assert_eq!(bq[r], q.generate_with(pr, &one).unwrap(), "{what} row {r}");
                }
            }
            // batched logits through the Decoder trait
            let mut bc = BatchKvCache::new(&model.cfg, 2);
            let (a, b) = (ids(4, 1), ids(6, 2));
            let out =
                Decoder::batch_forward_cached(&q, &[(1, b.as_slice()), (0, a.as_slice())], &mut bc);
            let mut c = KvCache::new(&model.cfg);
            assert_eq!(bits(&out[0]), bits(&q.forward_cached(&b, &mut c)));
        }
    }
}

#[test]
fn int8_is_close_to_f32_and_int4_further() {
    // random-init weights: a sanity bound on the size of the quantization error, not a quality
    // measurement (docs/guide reports perplexity on trained models)
    for model in [gpt2(), llama_gqa()] {
        let p = ids(12, 9);
        let mut c = KvCache::new(&model.cfg);
        let f = model.forward_cached(&p, &mut c);
        let mut errs = Vec::new();
        for spec in [QuantSpec::new(Bits::Int8), QuantSpec::new(Bits::Int4)] {
            let q = QuantGpt::quantize(&model, spec).unwrap();
            let mut c = KvCache::new(&model.cfg);
            let e = rel_l2(&q.forward_cached(&p, &mut c), &f);
            println!("{}: relative logit error {e:.5}", spec.describe());
            errs.push(e);
        }
        assert!(errs[0] < 0.02, "INT8 error {}", errs[0]);
        assert!(errs[1] < 0.3 && errs[1] > errs[0], "INT4 error {}", errs[1]);
    }
}

#[test]
fn files_round_trip_and_bad_files_are_refused() {
    for (arch, model) in [("gpt2", gpt2()), ("llama", llama_gqa())] {
        for spec in specs() {
            let q = QuantGpt::quantize(&model, spec).unwrap();
            let path = tmp(&format!(
                "{arch}-{}.safetensors",
                spec.describe().replace([' ', ','], "_")
            ));
            q.save(&path, &[("note", "hello")]).unwrap();
            let back = QuantGpt::load(&path).unwrap();
            assert_eq!(back, q, "{arch} {}", spec.describe());
            let meta = safetensors::load_metadata(&path).unwrap();
            assert!(QuantGpt::is_quantized_file(&meta));
            assert_eq!(meta["format_version"], "1");
            assert_eq!(meta["bits"], spec.bits.bits().to_string());
            assert_eq!(meta["note"], "hello");
            let file_len = std::fs::metadata(&path).unwrap().len() as usize;
            assert!(file_len > q.weight_bytes() && file_len < q.weight_bytes() + 64 * 1024);
        }
    }
    let q = QuantGpt::quantize(&gpt2(), QuantSpec::new(Bits::Int4)).unwrap();
    let path = tmp("base.safetensors");
    q.save(&path, &[]).unwrap();
    // reserved metadata keys
    assert!(q.save(&tmp("x.safetensors"), &[("bits", "8")]).is_err());
    let raw = safetensors::load_raw(&path).unwrap();
    let rewrite = |name: &str, f: &FileEdit| {
        let (mut t, mut m) = (raw.tensors.clone(), raw.metadata.clone());
        f(&mut t, &mut m);
        let p = tmp(name);
        let tr: Vec<(&str, &RawTensor)> = t.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mr: Vec<(&str, &str)> = m.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        safetensors::save_raw(&p, &tr, &mr).unwrap();
        QuantGpt::load(&p).map(|_| ()).unwrap_err().to_string()
    };
    let e = rewrite("v2.safetensors", &|_, m| {
        m.insert("format_version".into(), "2".into());
    });
    assert!(e.contains("version 2"), "{e}");
    let e = rewrite("noformat.safetensors", &|_, m| {
        m.remove("format");
    });
    assert!(e.contains("not a quantized model"), "{e}");
    let e = rewrite("missing.safetensors", &|t, _| {
        t.remove("h1.mlp.fc.scales");
    });
    assert!(e.contains("missing tensor h1.mlp.fc.scales"), "{e}");
    let e = rewrite("extra.safetensors", &|t, _| {
        t.insert("extra".into(), RawTensor::f32(&[1], &[0.0]));
    });
    assert!(e.contains("unexpected tensor extra"), "{e}");
    let e = rewrite("dtype.safetensors", &|t, _| {
        let w = t.get_mut("h0.attn.qkv.qweight").unwrap();
        w.dtype = Dtype::I8;
    });
    assert!(e.contains("h0.attn.qkv.qweight"), "{e}");
    let e = rewrite("bits.safetensors", &|_, m| {
        m.insert("bits".into(), "8".into());
    });
    assert!(e.contains("qweight"), "{e}");
    let e = rewrite("config.safetensors", &|_, m| {
        m.insert("model_config".into(), "something else".into());
    });
    assert!(e.contains("model_config"), "{e}");
    let e = rewrite("scale.safetensors", &|t, _| {
        let s = t.get_mut("wte.scales").unwrap();
        s.bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    });
    assert!(e.contains("scale"), "{e}");
    // an f32 checkpoint is not a quantized file
    let f32_path = tmp("f32.safetensors");
    gpt2().save(&f32_path, &[]).unwrap();
    assert!(
        QuantGpt::load(&f32_path)
            .unwrap_err()
            .to_string()
            .contains("not a quantized model")
    );
}

#[test]
fn quantize_refuses_lora_and_bad_specs() {
    let mut m = gpt2();
    m.add_lora(&LoraConfig::default()).unwrap();
    let e = QuantGpt::quantize(&m, QuantSpec::new(Bits::Int4)).unwrap_err();
    assert!(e.to_string().contains("LoRA"), "{e}");
    let bad = QuantSpec {
        group_size: 48,
        ..QuantSpec::new(Bits::Int8)
    };
    assert!(QuantGpt::quantize(&gpt2(), bad).is_err());
    let m = gpt2();
    m.blocks[1].attn.qkv.w.update_data(|d| d[5] = f32::NAN);
    assert!(QuantGpt::quantize(&m, QuantSpec::new(Bits::Int8)).is_err());
}

#[test]
fn file_size_follows_the_bit_width() {
    let m = llama_gqa();
    let f32_bytes = 4 * m.num_params();
    let q8 = QuantGpt::quantize(&m, QuantSpec::new(Bits::Int8)).unwrap();
    let q4 = QuantGpt::quantize(&m, QuantSpec::new(Bits::Int4)).unwrap();
    let q4h4 = QuantGpt::quantize(
        &m,
        QuantSpec {
            head: Some(Bits::Int4),
            ..QuantSpec::new(Bits::Int4)
        },
    )
    .unwrap();
    println!(
        "f32 {f32_bytes}, INT8 {}, INT4 (head 8) {}, INT4 (head 4) {}",
        q8.weight_bytes(),
        q4.weight_bytes(),
        q4h4.weight_bytes()
    );
    assert!(q8.weight_bytes() * 3 < f32_bytes);
    assert!(q4h4.weight_bytes() < q4.weight_bytes() && q4.weight_bytes() < q8.weight_bytes());
}

#[test]
fn perplexity_matches_the_training_loss() {
    let m = llama_gqa();
    let toks = ids(40, 3);
    // one window of 20 tokens: inputs 19, targets the next 19
    let p = eval::perplexity(&m, &toks[..20], 20).unwrap();
    assert_eq!((p.scored, p.windows), (19, 1));
    let loss = ferrite_core::no_grad(|| m.loss(&toks[..19], &toks[1..20], 1, 19).item());
    assert!(
        (p.nll - loss as f64).abs() < 1e-4,
        "perplexity nll {} vs loss {loss}",
        p.nll
    );
    // two windows of 20 = the mean over both
    let p2 = eval::perplexity(&m, &toks, 20).unwrap();
    assert_eq!((p2.scored, p2.windows), (38, 2));
    assert!((p2.ppl() - p2.nll.exp()).abs() < 1e-12);
    // the quantized model scores through the same function
    let q = QuantGpt::quantize(&m, QuantSpec::new(Bits::Int8)).unwrap();
    let pq = eval::perplexity(&q, &toks, 20).unwrap();
    let pd = eval::perplexity(&q.dequantize(), &toks, 20).unwrap();
    assert_eq!(pq, pd);
    assert!(eval::perplexity(&m, &toks, 1).is_err());
    assert!(eval::perplexity(&m, &toks, 49).is_err());
    assert!(eval::perplexity(&m, &[300, 1], 20).is_err());
}
