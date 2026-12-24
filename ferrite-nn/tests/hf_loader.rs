//! `Gpt::from_hf_gpt2` on small synthetic files laid out like Hugging Face's GPT-2 checkpoints
//! (the real 548 MB file is checked by tests/gpt2_weights.rs when it is present).

use std::path::PathBuf;

use ferrite_core::{Tensor, safetensors};
use ferrite_nn::{Arch, Config, Gpt};

/// ferrite parameter name -> Hugging Face GPT-2 name (reference/GOLDEN_FORMAT.md Appendix A).
fn hf_name(n: &str) -> String {
    match n {
        "wte" => "wte.weight".into(),
        "wpe" => "wpe.weight".into(),
        "lnf.w" => "ln_f.weight".into(),
        "lnf.b" => "ln_f.bias".into(),
        _ => {
            let (h, rest) = n.split_once('.').unwrap();
            let (module, leaf) = rest.rsplit_once('.').unwrap();
            let module = match module {
                "ln1" => "ln_1",
                "ln2" => "ln_2",
                "attn.qkv" => "attn.c_attn",
                "attn.proj" => "attn.c_proj",
                "mlp.fc" => "mlp.c_fc",
                "mlp.proj" => "mlp.c_proj",
                other => panic!("unknown module {other}"),
            };
            let leaf = if leaf == "w" { "weight" } else { "bias" };
            format!("h.{}.{module}.{leaf}", &h[1..])
        }
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrite-hf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write `model` in Hugging Face layout, with the mask buffers and the tied lm_head that real
/// files carry, optionally with the `transformer.` prefix.
fn write_hf(model: &Gpt, path: &PathBuf, prefix: &str) {
    let ctx = model.cfg.ctx_len;
    let mask = Tensor::ones(&[1, 1, ctx, ctx]);
    let masked_bias = Tensor::from_vec(vec![-1e4], &[1]);
    let mut owned: Vec<(String, Tensor)> = model
        .parameters()
        .into_iter()
        .map(|(n, t)| (format!("{prefix}{}", hf_name(&n)), t))
        .collect();
    for i in 0..model.cfg.n_layer {
        owned.push((format!("{prefix}h.{i}.attn.bias"), mask.clone()));
        owned.push((
            format!("{prefix}h.{i}.attn.masked_bias"),
            masked_bias.clone(),
        ));
    }
    owned.push(("lm_head.weight".into(), model.wte.weight.clone()));
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    safetensors::save(path, &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn loads_hf_layout_and_reproduces_logits() {
    // n_embd 128 = 2 × 64, so the head count is inferred as 2 without a config.json
    let cfg = Config {
        vocab_size: 57,
        ctx_len: 16,
        n_embd: 128,
        n_head: 2,
        n_layer: 2,
        arch: Arch::GPT2,
    };
    let src = Gpt::new(cfg, 5);
    let ids: Vec<usize> = (0..10).map(|i| (i * 13) % 57).collect();
    let want = src.forward(&ids, 1, 10).to_vec();
    for prefix in ["", "transformer."] {
        let dir = temp_dir(if prefix.is_empty() {
            "bare"
        } else {
            "prefixed"
        });
        let path = dir.join("model.safetensors");
        write_hf(&src, &path, prefix);
        let got = Gpt::from_hf_gpt2(&path).unwrap();
        assert_eq!(got.cfg, cfg, "inferred config (prefix {prefix:?})");
        assert_eq!(got.forward(&ids, 1, 10).to_vec(), want);
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn head_count_comes_from_config_json() {
    let cfg = Config {
        vocab_size: 31,
        ctx_len: 8,
        n_embd: 16,
        n_head: 4,
        n_layer: 1,
        arch: Arch::GPT2,
    };
    let src = Gpt::new(cfg, 9);
    let dir = temp_dir("config");
    let path = dir.join("model.safetensors");
    write_hf(&src, &path, "");
    // 16 is not a multiple of 64: without config.json the loader must refuse to guess
    let err = Gpt::from_hf_gpt2(&path).err().expect("should need n_head");
    assert!(err.to_string().contains("n_head"), "{err}");
    std::fs::write(dir.join("config.json"), r#"{"n_head": 4, "n_embd": 16}"#).unwrap();
    let got = Gpt::from_hf_gpt2(&path).unwrap();
    assert_eq!(got.cfg, cfg);
    let ids = [1, 2, 3, 4, 5];
    assert_eq!(
        got.forward(&ids, 1, 5).to_vec(),
        src.forward(&ids, 1, 5).to_vec()
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn non_f32_weights_are_a_clear_error() {
    // a hand-built file whose wte is F16
    let header = r#"{"wte.weight":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0u8; 8]);
    let dir = temp_dir("f16");
    let path = dir.join("model.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let err = Gpt::from_hf_gpt2(&path)
        .err()
        .expect("F16 must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("wte.weight") && msg.contains("F16") && msg.contains("F32"),
        "{msg}"
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn missing_file_names_the_path() {
    let err = Gpt::from_hf_gpt2("definitely/not/here/model.safetensors")
        .err()
        .unwrap();
    assert!(err.to_string().contains("model.safetensors"), "{err}");
}
