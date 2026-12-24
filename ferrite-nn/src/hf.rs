//! Load OpenAI's GPT-2 weights from a Hugging Face `model.safetensors`.
//!
//! The mapping is reference/GOLDEN_FORMAT.md Appendix A. Hugging Face GPT-2 linear layers are
//! `Conv1D` modules that store weights `[in, out]`, which is ferrite's orientation, so nothing is
//! transposed. Details the loader handles:
//!
//! - Names may or may not carry the `transformer.` prefix (the `gpt2` repo's file stores
//!   `h.0.attn.c_attn.weight`, a `GPT2LMHeadModel.save_pretrained` stores
//!   `transformer.h.0.attn.c_attn.weight`). Both are accepted.
//! - `lm_head.weight`, if present, is ignored: GPT-2 ties it to `wte`, which is what ferrite uses.
//! - `h.{i}.attn.bias` / `h.{i}.attn.masked_bias` are the causal-mask buffers, not parameters.
//!   They are skipped without being decoded.
//! - The vocabulary is 50257 (not padded to 50304) and the context 1024; both are read from the
//!   shapes of `wte` and `wpe`. The layer count is the number of `h.{i}` blocks.
//! - Head count is not stored in the weights. It is read from `config.json` (`n_head`) next to the
//!   weights file if there is one, otherwise it is `n_embd / 64` (true for every GPT-2 size).
//! - Only F32 tensors are supported (the `gpt2` file is F32); anything else is a clear error.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use ferrite_core::Tensor;
use ferrite_core::safetensors::SafeTensors;

use crate::gpt::{Arch, Block, Config, Gpt};
use crate::layers::{
    CausalSelfAttention, Embedding, FeedForward, GeluMlp, LayerNorm, Linear, NORM_EPS, NormLayer,
};

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Tensors that are in Hugging Face GPT-2 files but are not ferrite parameters.
fn is_skipped(name: &str) -> bool {
    let n = name.strip_prefix("transformer.").unwrap_or(name);
    n == "lm_head.weight" || n.ends_with(".attn.bias") || n.ends_with(".attn.masked_bias")
}

/// The tensors of one file by name without the optional `transformer.` prefix.
struct Weights(BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Weights {
    fn take(&mut self, name: &str, shape: &[usize]) -> io::Result<Tensor> {
        let (s, v) = self
            .0
            .remove(name)
            .ok_or_else(|| bad(format!("missing tensor {name} (or transformer.{name})")))?;
        if s != shape {
            return Err(bad(format!("{name}: shape {s:?}, expected {shape:?}")));
        }
        Ok(Tensor::from_vec(v, shape).requires_grad())
    }

    fn shape(&self, name: &str) -> io::Result<&[usize]> {
        self.0
            .get(name)
            .map(|(s, _)| s.as_slice())
            .ok_or_else(|| bad(format!("missing tensor {name} (or transformer.{name})")))
    }
}

/// `n_head` from a Hugging Face `config.json` beside the weights, if present.
fn n_head_from_config(weights: &Path) -> io::Result<Option<usize>> {
    let Some(cfg) = weights.parent().map(|d| d.join("config.json")) else {
        return Ok(None);
    };
    if !cfg.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&cfg)?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| bad(format!("{}: {e}", cfg.display())))?;
    Ok(v.get("n_head").and_then(|h| h.as_u64()).map(|h| h as usize))
}

impl Gpt {
    /// Build a GPT-2 from a Hugging Face `model.safetensors` (e.g. `openai-community/gpt2`).
    /// The config is inferred from the file (see the module docs).
    pub fn from_hf_gpt2(path: impl AsRef<Path>) -> io::Result<Gpt> {
        let path = path.as_ref();
        let st = SafeTensors::load_filtered(path, |n| !is_skipped(n))?;
        let mut map = BTreeMap::new();
        for (name, t) in st.tensors {
            let short = name
                .strip_prefix("transformer.")
                .unwrap_or(&name)
                .to_string();
            if map.insert(short.clone(), t).is_some() {
                return Err(bad(format!(
                    "{short} appears both with and without transformer."
                )));
            }
        }
        let mut w = Weights(map);

        let (vocab_size, n_embd) = match w.shape("wte.weight")? {
            &[v, c] => (v, c),
            s => return Err(bad(format!("wte.weight: expected 2 dims, got {s:?}"))),
        };
        let ctx_len = match w.shape("wpe.weight")? {
            &[t, c] if c == n_embd => t,
            s => {
                return Err(bad(format!(
                    "wpe.weight: shape {s:?}, expected [ctx, {n_embd}]"
                )));
            }
        };
        let n_layer = (0..)
            .take_while(|i| w.0.contains_key(&format!("h.{i}.ln_1.weight")))
            .count();
        if n_layer == 0 {
            return Err(bad("no transformer blocks (h.0.ln_1.weight) found"));
        }
        let n_head = match n_head_from_config(path)? {
            Some(h) => h,
            None if n_embd % 64 == 0 => n_embd / 64,
            None => {
                return Err(bad(format!(
                    "n_embd {n_embd} is not a multiple of 64 and no config.json gives n_head"
                )));
            }
        };
        if n_head == 0 || n_embd == 0 || n_embd % n_head != 0 {
            return Err(bad(format!(
                "n_embd {n_embd} does not divide by n_head {n_head}"
            )));
        }
        let cfg = Config {
            vocab_size,
            ctx_len,
            n_embd,
            n_head,
            n_layer,
            arch: Arch::GPT2,
        };

        let c = n_embd;
        let wte = w.take("wte.weight", &[vocab_size, c])?;
        let wpe = w.take("wpe.weight", &[ctx_len, c])?;
        let mut blocks = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let mut t = |leaf: &str, shape: &[usize]| w.take(&format!("h.{i}.{leaf}"), shape);
            let ln = |w: Tensor, b: Tensor| {
                NormLayer::LayerNorm(LayerNorm {
                    w,
                    b,
                    eps: NORM_EPS,
                })
            };
            let ln1 = ln(t("ln_1.weight", &[c])?, t("ln_1.bias", &[c])?);
            let qkv = Linear::from_tensors(
                t("attn.c_attn.weight", &[c, 3 * c])?,
                Some(t("attn.c_attn.bias", &[3 * c])?),
            );
            let proj = Linear::from_tensors(
                t("attn.c_proj.weight", &[c, c])?,
                Some(t("attn.c_proj.bias", &[c])?),
            );
            let ln2 = ln(t("ln_2.weight", &[c])?, t("ln_2.bias", &[c])?);
            let fc = Linear::from_tensors(
                t("mlp.c_fc.weight", &[c, 4 * c])?,
                Some(t("mlp.c_fc.bias", &[4 * c])?),
            );
            let fc_proj = Linear::from_tensors(
                t("mlp.c_proj.weight", &[4 * c, c])?,
                Some(t("mlp.c_proj.bias", &[c])?),
            );
            blocks.push(Block {
                ln1,
                // shapes validated by `take`; n_embd divides by n_head (checked above)
                attn: CausalSelfAttention::new(qkv, proj, n_head, n_head, None),
                ln2,
                mlp: FeedForward::Gelu(GeluMlp { fc, proj: fc_proj }),
            });
        }
        let lnf_w = w.take("ln_f.weight", &[c])?;
        let lnf_b = w.take("ln_f.bias", &[c])?;
        if let Some(extra) = w.0.keys().next() {
            return Err(bad(format!(
                "unexpected tensor {extra} ({} left over): not a GPT-2 file?",
                w.0.len()
            )));
        }
        Ok(Gpt {
            cfg,
            wte: Embedding::from_tensor(wte),
            wpe: Some(Embedding::from_tensor(wpe)),
            blocks,
            lnf: NormLayer::LayerNorm(LayerNorm {
                w: lnf_w,
                b: lnf_b,
                eps: NORM_EPS,
            }),
        })
    }
}
