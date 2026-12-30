//! Weight-only INT8 / INT4 inference: [`QuantGpt`], a [`Gpt`] whose matrices are quantized
//! ([`ferrite_core::quant`]) for fast CPU decoding, with its own file format.
//!
//! # What is quantized
//!
//! - **Every Linear weight** (qkv, attention output, the MLP's two or three matrices) with the
//!   chosen [`QuantSpec::bits`] and [`QuantSpec::group_size`], groups along the input dimension.
//! - **The tied token embedding / output head** with [`QuantSpec::head`]: INT8 by default for
//!   both 8- and 4-bit models, INT4, or kept f32. One quantized `[V, C]` table serves both uses:
//!   the head is `x · wteᵀ` (a [`kernels::qmatmul`] with groups along C) and the embedding lookup
//!   dequantizes one row. At vocab 16k and width 768 the head is about 12.6M of an Ember-100M
//!   model's ~100M weights, the largest single matrix of a decode step, so leaving it f32 would
//!   cost a large share of the bandwidth saving (it would read 50 MB per token where everything
//!   else reads ~44 MB at INT4). Its errors also land directly on the logits, unlike those of
//!   a hidden layer, which is why the default keeps it at 8 bits. The perplexity numbers in
//!   `docs/guide` measure the choice.
//! - **Not quantized**: biases, norm gains and biases, GPT-2's learned position table (`wpe`,
//!   added once per token, not a matrix product) and the KV cache. Activations stay f32
//!   throughout.
//!
//! # Exactness
//!
//! [`QuantGpt::dequantize`] builds the f32 [`Gpt`] holding exactly the dequantized weights. The
//! two models run the same cached forward (`kv_cache`'s shared code for attention, norms,
//! residuals and activations) and their weight products give the same bits
//! ([`kernels::qmatmul`] vs `kernels::matmul` / `dot_rows` on dequantized values), so their
//! logits are bit-identical and generation from either returns the same tokens
//! (`tests/quant.rs`). Quantization error is therefore entirely in the weights, measurable
//! once, and not mixed with kernel rounding differences.
//!
//! # File format (version 1)
//!
//! A safetensors file (dtypes F32, I8, U8; any safetensors reader opens it) with metadata
//!
//! | key | value |
//! |---|---|
//! | `format` | `ferrite-quant` |
//! | `format_version` | `1` |
//! | `bits` | `8` or `4` (Linear weights) |
//! | `group_size` | `32` or `64` |
//! | `head_bits` | `8`, `4` or `32` (32 = f32) |
//! | `scale_dtype` | `F32` |
//! | `quant_config` | the model shape as JSON (see [`config_to_json`]) |
//! | `model_config` | [`Config::describe`], checked against `quant_config` on load |
//!
//! plus whatever the caller adds ([`QuantGpt::save`]; `ferrite-train quantize` copies the
//! training checkpoint's model and tokenizer metadata). Tensors, for each quantized matrix
//! `<name>` stored as `[out, in]` codes (see [`QMatrix::to_storage`]):
//! `<name>.qweight` (I8 `[out, in]` or U8 `[out, ceil(in / 2)]`) and `<name>.scales` (F32
//! `[out, groups]`); f32 tensors keep their checkpoint names. Names: `wte.qweight` / `wte.scales`
//! (or `wte` when the head is f32), `wpe`, `h{i}.ln1.w`, `h{i}.ln1.b`, `h{i}.attn.qkv.qweight`,
//! `.scales`, `.b`, `h{i}.attn.proj.*`, `h{i}.ln2.*`, `h{i}.mlp.fc.*` / `h{i}.mlp.gate.*` /
//! `h{i}.mlp.up.*`, `h{i}.mlp.proj.*`, `lnf.w`, `lnf.b`. Loading refuses an unknown format or
//! version and any missing, unexpected, mistyped or mis-shaped tensor.

use std::collections::BTreeMap;
use std::io;

use ferrite_core::kernels;
pub use ferrite_core::quant::{Bits, QMatrix, QuantError, QuantFormat};
use ferrite_core::safetensors::{self, Dtype, RawFile, RawTensor};
use ferrite_core::{Device, Tensor};
use serde_json::{Value, json};

use crate::generation::{self, BatchStream, GenerateError, Generation, TokenStream};
use crate::gpt::{Arch, Block, Config, Gpt, Mlp, Norm, Pos};
use crate::kv_cache::{
    BatchKvCache, CachedWeights, Decoder, KvCache, NormAt, Proj, lm_head_f32, run_batch, run_cached,
};
use crate::layers::{
    CausalSelfAttention, Embedding, FeedForward, GeluMlp, LayerNorm, Linear, NormLayer, RmsNorm,
    SwiGluMlp,
};
use crate::sampling::SamplingConfig;

/// The `format` metadata value of a quantized model file.
pub const FORMAT: &str = "ferrite-quant";
/// The file format version this code writes and reads.
pub const FORMAT_VERSION: &str = "1";

/// How to quantize a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    /// Bits of every Linear weight.
    pub bits: Bits,
    /// Input columns per scale, 32 or 64.
    pub group_size: usize,
    /// The tied embedding / output head: `Some(bits)`, or `None` to keep it f32.
    pub head: Option<Bits>,
}

impl QuantSpec {
    /// `bits` for the Linear layers, group size 32, INT8 head (the defaults of
    /// `ferrite-train quantize`).
    pub fn new(bits: Bits) -> QuantSpec {
        QuantSpec {
            bits,
            group_size: 32,
            head: Some(Bits::Int8),
        }
    }

    fn layer_format(&self) -> QuantFormat {
        QuantFormat {
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    fn head_format(&self) -> Option<QuantFormat> {
        self.head.map(|bits| QuantFormat {
            bits,
            group_size: self.group_size,
        })
    }

    /// e.g. `INT4 g32, head INT8`.
    pub fn describe(&self) -> String {
        let head = match self.head {
            Some(b) => format!("INT{}", b.bits()),
            None => "f32".to_string(),
        };
        format!("INT{} g{}, head {head}", self.bits.bits(), self.group_size)
    }
}

/// A norm's f32 parameters.
#[derive(Clone, Debug, PartialEq)]
enum QNorm {
    Layer { w: Vec<f32>, b: Vec<f32>, eps: f32 },
    Rms { w: Vec<f32>, eps: f32 },
}

/// A quantized Linear: `[out, in]` codes plus an optional f32 bias.
#[derive(Clone, Debug, PartialEq)]
struct QLinear {
    w: QMatrix,
    b: Option<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
enum QMlp {
    Gelu {
        fc: QLinear,
        proj: QLinear,
    },
    SwiGlu {
        gate: QLinear,
        up: QLinear,
        proj: QLinear,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct QBlock {
    ln1: QNorm,
    qkv: QLinear,
    proj: QLinear,
    ln2: QNorm,
    mlp: QMlp,
}

/// The token embedding / output head.
#[derive(Clone, Debug, PartialEq)]
enum Table {
    F32(Vec<f32>),
    Q(QMatrix),
}

/// A GPT ([`Gpt`]'s architecture, every [`Arch`] option) with weight-only INT8 / INT4 matrices,
/// for CPU inference on the KV cache. See the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantGpt {
    cfg: Config,
    spec: QuantSpec,
    /// The norms' epsilon (the same for every norm).
    eps: f32,
    /// RoPE base when `cfg.arch.pos` is RoPE.
    rope_base: Option<f32>,
    wte: Table,
    wpe: Option<Vec<f32>>,
    blocks: Vec<QBlock>,
    lnf: QNorm,
}

fn qerr(context: &str, e: QuantError) -> QuantError {
    QuantError(format!("{context}: {e}"))
}

/// A tensor's values, refusing one that lives on a GPU (quantization runs on the host).
fn host_values(t: &Tensor, name: &str) -> Result<Vec<f32>, QuantError> {
    if t.device() != Device::Cpu {
        return Err(QuantError(format!(
            "{name} is on {}; move the model to the CPU before quantizing",
            t.device()
        )));
    }
    Ok(t.to_vec())
}

fn quant_linear(lin: &Linear, f: QuantFormat, name: &str) -> Result<QLinear, QuantError> {
    let w = host_values(&lin.w, name)?;
    let w = QMatrix::quantize_transposed(&w, lin.in_features(), lin.out_features(), f)
        .map_err(|e| qerr(name, e))?;
    let b = match &lin.b {
        Some(b) => Some(host_values(b, name)?),
        None => None,
    };
    Ok(QLinear { w, b })
}

fn quant_norm(n: &NormLayer, name: &str) -> Result<QNorm, QuantError> {
    Ok(match n {
        NormLayer::LayerNorm(n) => QNorm::Layer {
            w: host_values(&n.w, name)?,
            b: host_values(&n.b, name)?,
            eps: n.eps,
        },
        NormLayer::RmsNorm(n) => QNorm::Rms {
            w: host_values(&n.w, name)?,
            eps: n.eps,
        },
    })
}

fn norm_eps(n: &QNorm) -> f32 {
    match n {
        QNorm::Layer { eps, .. } | QNorm::Rms { eps, .. } => *eps,
    }
}

impl QuantGpt {
    /// Quantize a trained model (round to nearest, see [`ferrite_core::quant`]).
    ///
    /// Refused: a model with LoRA adapters attached (merge them with `remove_lora(true)` and
    /// quantize the plain model), weights on a GPU, non-finite weights, an unsupported group size,
    /// or norms with different epsilons.
    pub fn quantize(model: &Gpt, spec: QuantSpec) -> Result<QuantGpt, QuantError> {
        if model.has_lora() {
            return Err(QuantError(
                "the model has LoRA adapters attached; merge them into the weights \
                 (remove_lora(true), or `ferrite-train merge`) and quantize the merged model"
                    .into(),
            ));
        }
        spec.layer_format().validate()?;
        let cfg = model.cfg;
        let (lf, c) = (spec.layer_format(), cfg.n_embd);
        let wte_v = host_values(&model.wte.weight, "wte")?;
        let wte = match spec.head_format() {
            Some(f) => Table::Q(
                QMatrix::quantize(&wte_v, cfg.vocab_size, c, f).map_err(|e| qerr("wte", e))?,
            ),
            None => {
                if let Some(i) = wte_v.iter().position(|v| !v.is_finite()) {
                    return Err(QuantError(format!("wte value {i} is not finite")));
                }
                Table::F32(wte_v)
            }
        };
        let wpe = match &model.wpe {
            Some(e) => Some(host_values(&e.weight, "wpe")?),
            None => None,
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        let mut rope_base = None;
        for (i, blk) in model.blocks.iter().enumerate() {
            let n = |leaf: &str| format!("h{i}.{leaf}");
            if i == 0 {
                rope_base = blk.attn.rope_base;
            } else if blk.attn.rope_base != rope_base {
                return Err(QuantError(format!(
                    "block {i} has RoPE base {:?}, block 0 {:?}; one base for all blocks is supported",
                    blk.attn.rope_base, rope_base
                )));
            }
            let mlp = match &blk.mlp {
                FeedForward::Gelu(m) => QMlp::Gelu {
                    fc: quant_linear(&m.fc, lf, &n("mlp.fc"))?,
                    proj: quant_linear(&m.proj, lf, &n("mlp.proj"))?,
                },
                FeedForward::SwiGlu(m) => QMlp::SwiGlu {
                    gate: quant_linear(&m.gate, lf, &n("mlp.gate"))?,
                    up: quant_linear(&m.up, lf, &n("mlp.up"))?,
                    proj: quant_linear(&m.proj, lf, &n("mlp.proj"))?,
                },
            };
            blocks.push(QBlock {
                ln1: quant_norm(&blk.ln1, &n("ln1"))?,
                qkv: quant_linear(&blk.attn.qkv, lf, &n("attn.qkv"))?,
                proj: quant_linear(&blk.attn.proj, lf, &n("attn.proj"))?,
                ln2: quant_norm(&blk.ln2, &n("ln2"))?,
                mlp,
            });
        }
        let lnf = quant_norm(&model.lnf, "lnf")?;
        let eps = norm_eps(&lnf);
        if blocks
            .iter()
            .any(|b| norm_eps(&b.ln1) != eps || norm_eps(&b.ln2) != eps)
        {
            return Err(QuantError(
                "the norms use different epsilons; one epsilon for all norms is supported".into(),
            ));
        }
        Ok(QuantGpt {
            cfg,
            spec,
            eps,
            rope_base,
            wte,
            wpe,
            blocks,
            lnf,
        })
    }

    /// The model shape.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// How it was quantized.
    pub fn spec(&self) -> QuantSpec {
        self.spec
    }

    /// Parameters of the original model (quantized or not).
    pub fn num_params(&self) -> usize {
        self.cfg.num_params()
    }

    /// Bytes of all tensors as stored in a file (codes, scales and f32 tensors; no header).
    pub fn weight_bytes(&self) -> usize {
        self.tensors().iter().map(|(_, t)| t.bytes.len()).sum()
    }

    /// The f32 model holding exactly the dequantized weights (and every f32 tensor unchanged):
    /// the reference [`QuantGpt`] is bit-identical to (see the module docs).
    pub fn dequantize(&self) -> Gpt {
        let cfg = self.cfg;
        let c = cfg.n_embd;
        let t = |v: Vec<f32>, shape: &[usize]| Tensor::from_vec(v, shape);
        let lin = |q: &QLinear| {
            // [out, in] dequantized -> [in, out]
            let (n, k) = (q.w.rows(), q.w.cols());
            let d = q.w.dequantize();
            let mut w = vec![0.0f32; k * n];
            for j in 0..n {
                for i in 0..k {
                    w[i * n + j] = d[j * k + i];
                }
            }
            Linear::from_tensors(t(w, &[k, n]), q.b.as_ref().map(|b| t(b.clone(), &[n])))
        };
        let norm = |n: &QNorm| match n {
            QNorm::Layer { w, b, eps } => NormLayer::LayerNorm(LayerNorm {
                w: t(w.clone(), &[c]),
                b: t(b.clone(), &[c]),
                eps: *eps,
            }),
            QNorm::Rms { w, eps } => NormLayer::RmsNorm(RmsNorm {
                w: t(w.clone(), &[c]),
                eps: *eps,
            }),
        };
        let wte = match &self.wte {
            Table::F32(v) => v.clone(),
            Table::Q(q) => q.dequantize(),
        };
        let blocks = self
            .blocks
            .iter()
            .map(|b| Block {
                ln1: norm(&b.ln1),
                attn: CausalSelfAttention::new(
                    lin(&b.qkv),
                    lin(&b.proj),
                    cfg.n_head,
                    cfg.kv_heads(),
                    self.rope_base,
                ),
                ln2: norm(&b.ln2),
                mlp: match &b.mlp {
                    QMlp::Gelu { fc, proj } => FeedForward::Gelu(GeluMlp {
                        fc: lin(fc),
                        proj: lin(proj),
                    }),
                    QMlp::SwiGlu { gate, up, proj } => FeedForward::SwiGlu(SwiGluMlp {
                        gate: lin(gate),
                        up: lin(up),
                        proj: lin(proj),
                    }),
                },
            })
            .collect();
        Gpt {
            cfg,
            wte: Embedding::from_tensor(t(wte, &[cfg.vocab_size, c])),
            wpe: self
                .wpe
                .as_ref()
                .map(|v| Embedding::from_tensor(t(v.clone(), &[cfg.ctx_len, c]))),
            blocks,
            lnf: norm(&self.lnf),
        }
    }

    // ---- files ----------------------------------------------------------------------------

    /// Every tensor of the file, in file order.
    fn tensors(&self) -> Vec<(String, RawTensor)> {
        let c = self.cfg.n_embd;
        let mut out = Vec::new();
        let f32t = |shape: &[usize], v: &[f32]| RawTensor::f32(shape, v);
        let push_q = |out: &mut Vec<(String, RawTensor)>, name: &str, q: &QMatrix| {
            let (codes, scales) = q.to_storage();
            let (dtype, cols) = match q.format().bits {
                Bits::Int8 => (Dtype::I8, q.cols()),
                Bits::Int4 => (Dtype::U8, q.cols().div_ceil(2)),
            };
            out.push((
                format!("{name}.qweight"),
                RawTensor {
                    dtype,
                    shape: vec![q.rows(), cols],
                    bytes: codes,
                },
            ));
            out.push((
                format!("{name}.scales"),
                f32t(&[q.rows(), q.groups()], &scales),
            ));
        };
        let push_lin = |out: &mut Vec<(String, RawTensor)>, name: &str, l: &QLinear| {
            push_q(out, name, &l.w);
            if let Some(b) = &l.b {
                out.push((format!("{name}.b"), f32t(&[b.len()], b)));
            }
        };
        let push_norm = |out: &mut Vec<(String, RawTensor)>, name: &str, n: &QNorm| match n {
            QNorm::Layer { w, b, .. } => {
                out.push((format!("{name}.w"), f32t(&[c], w)));
                out.push((format!("{name}.b"), f32t(&[c], b)));
            }
            QNorm::Rms { w, .. } => out.push((format!("{name}.w"), f32t(&[c], w))),
        };
        match &self.wte {
            Table::F32(v) => out.push(("wte".into(), f32t(&[self.cfg.vocab_size, c], v))),
            Table::Q(q) => push_q(&mut out, "wte", q),
        }
        if let Some(v) = &self.wpe {
            out.push(("wpe".into(), f32t(&[self.cfg.ctx_len, c], v)));
        }
        for (i, b) in self.blocks.iter().enumerate() {
            push_norm(&mut out, &format!("h{i}.ln1"), &b.ln1);
            push_lin(&mut out, &format!("h{i}.attn.qkv"), &b.qkv);
            push_lin(&mut out, &format!("h{i}.attn.proj"), &b.proj);
            push_norm(&mut out, &format!("h{i}.ln2"), &b.ln2);
            match &b.mlp {
                QMlp::Gelu { fc, proj } => {
                    push_lin(&mut out, &format!("h{i}.mlp.fc"), fc);
                    push_lin(&mut out, &format!("h{i}.mlp.proj"), proj);
                }
                QMlp::SwiGlu { gate, up, proj } => {
                    push_lin(&mut out, &format!("h{i}.mlp.gate"), gate);
                    push_lin(&mut out, &format!("h{i}.mlp.up"), up);
                    push_lin(&mut out, &format!("h{i}.mlp.proj"), proj);
                }
            }
        }
        push_norm(&mut out, "lnf", &self.lnf);
        out
    }

    /// The format metadata (see the module docs), without caller extras.
    fn format_metadata(&self) -> Vec<(&'static str, String)> {
        let head = self.spec.head.map_or(32, Bits::bits);
        vec![
            ("format", FORMAT.to_string()),
            ("format_version", FORMAT_VERSION.to_string()),
            ("bits", self.spec.bits.bits().to_string()),
            ("group_size", self.spec.group_size.to_string()),
            ("head_bits", head.to_string()),
            ("scale_dtype", "F32".to_string()),
            (
                "quant_config",
                config_to_json(&self.cfg, self.eps, self.rope_base),
            ),
            ("model_config", self.cfg.describe()),
        ]
    }

    /// Write the model (see the module docs for the format). `extra` metadata is stored too; it
    /// may not reuse a format key. Written to `<path>.tmp`, then renamed over `path`.
    pub fn save(&self, path: &str, extra: &[(&str, &str)]) -> io::Result<()> {
        let fmt = self.format_metadata();
        if let Some((k, _)) = extra.iter().find(|(k, _)| fmt.iter().any(|(f, _)| f == k)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("metadata key {k} is reserved by the quantized file format"),
            ));
        }
        let mut meta: Vec<(&str, &str)> = fmt.iter().map(|(k, v)| (*k, v.as_str())).collect();
        meta.extend_from_slice(extra);
        let tensors = self.tensors();
        let refs: Vec<(&str, &RawTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let tmp = format!("{path}.tmp");
        safetensors::save_raw(&tmp, &refs, &meta)?;
        std::fs::rename(&tmp, path)
    }

    /// Whether a file's metadata marks it as a quantized model (of any version).
    pub fn is_quantized_file(metadata: &BTreeMap<String, String>) -> bool {
        metadata.get("format").map(String::as_str) == Some(FORMAT)
    }

    /// Read a file written by [`QuantGpt::save`].
    pub fn load(path: &str) -> io::Result<QuantGpt> {
        let file = safetensors::load_raw(path)?;
        QuantGpt::from_file(file, path)
    }

    /// [`QuantGpt::load`] from an already-read file (`source` names it in errors). Every format
    /// key, tensor name, dtype and shape is checked; values are range-checked
    /// ([`QMatrix::from_storage`]).
    pub fn from_file(mut file: RawFile, source: &str) -> io::Result<QuantGpt> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{source}: {m}"));
        let meta = |k: &str| {
            file.metadata
                .get(k)
                .cloned()
                .ok_or_else(|| bad(format!("no {k} metadata")))
        };
        match file.metadata.get("format").map(String::as_str) {
            Some(FORMAT) => {}
            Some(o) => return Err(bad(format!("format {o:?} is not {FORMAT:?}"))),
            None => {
                return Err(bad(format!(
                    "not a quantized model (no `format = {FORMAT}` metadata); quantize a \
                     checkpoint with `ferrite-train quantize`"
                )));
            }
        }
        let version = meta("format_version")?;
        if version != FORMAT_VERSION {
            return Err(bad(format!(
                "format version {version} is not supported (this build reads {FORMAT_VERSION})"
            )));
        }
        let num = |k: &str| -> io::Result<u32> {
            meta(k)?
                .parse()
                .map_err(|_| bad(format!("{k} metadata is not a number")))
        };
        let bits =
            Bits::from_bits(num("bits")?).ok_or_else(|| bad("bits must be 8 or 4".into()))?;
        let group_size = num("group_size")? as usize;
        let head = match num("head_bits")? {
            32 => None,
            b => {
                Some(Bits::from_bits(b).ok_or_else(|| bad("head_bits must be 8, 4 or 32".into()))?)
            }
        };
        if meta("scale_dtype")? != "F32" {
            return Err(bad("scale_dtype must be F32".into()));
        }
        let (cfg, eps, rope_base) = config_from_json(&meta("quant_config")?)
            .map_err(|e| bad(format!("quant_config: {e}")))?;
        if meta("model_config")? != cfg.describe() {
            return Err(bad(format!(
                "model_config {:?} does not match quant_config ({})",
                meta("model_config")?,
                cfg.describe()
            )));
        }
        let spec = QuantSpec {
            bits,
            group_size,
            head,
        };
        spec.layer_format()
            .validate()
            .map_err(|e| bad(e.to_string()))?;

        let c = cfg.n_embd;
        let (lf, bias, hidden) = (spec.layer_format(), cfg.arch.bias, cfg.mlp_hidden());
        let mut rd = Reader {
            tensors: &mut file.tensors,
            source,
        };
        let wte = match spec.head_format() {
            Some(f) => Table::Q(rd.q("wte", cfg.vocab_size, c, f)?),
            None => Table::F32(rd.f32("wte", &[cfg.vocab_size, c])?),
        };
        let wpe = match cfg.arch.pos {
            Pos::Learned => Some(rd.f32("wpe", &[cfg.ctx_len, c])?),
            Pos::Rope => None,
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let ln1 = rd.norm(cfg.arch.norm, &format!("h{i}.ln1"), c, eps)?;
            let qkv = rd.lin(&format!("h{i}.attn.qkv"), c, cfg.qkv_width(), lf, bias)?;
            let proj = rd.lin(&format!("h{i}.attn.proj"), c, c, lf, bias)?;
            let ln2 = rd.norm(cfg.arch.norm, &format!("h{i}.ln2"), c, eps)?;
            let mlp = match cfg.arch.mlp {
                Mlp::Gelu => QMlp::Gelu {
                    fc: rd.lin(&format!("h{i}.mlp.fc"), c, hidden, lf, bias)?,
                    proj: rd.lin(&format!("h{i}.mlp.proj"), hidden, c, lf, bias)?,
                },
                Mlp::SwiGlu => QMlp::SwiGlu {
                    gate: rd.lin(&format!("h{i}.mlp.gate"), c, hidden, lf, bias)?,
                    up: rd.lin(&format!("h{i}.mlp.up"), c, hidden, lf, bias)?,
                    proj: rd.lin(&format!("h{i}.mlp.proj"), hidden, c, lf, bias)?,
                },
            };
            blocks.push(QBlock {
                ln1,
                qkv,
                proj,
                ln2,
                mlp,
            });
        }
        let lnf = rd.norm(cfg.arch.norm, "lnf", c, eps)?;
        if let Some(extra) = file.tensors.keys().next() {
            return Err(bad(format!(
                "unexpected tensor {extra} ({} left over)",
                file.tensors.len()
            )));
        }
        Ok(QuantGpt {
            cfg,
            spec,
            eps,
            rope_base,
            wte,
            wpe,
            blocks,
            lnf,
        })
    }

    // ---- generation (the same API as Gpt's) -----------------------------------------------

    /// See [`Gpt::stream`].
    pub fn stream(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
    ) -> Result<TokenStream<'_>, GenerateError> {
        generation::stream(self, prompt, cfg)
    }

    /// See [`Gpt::generate_with`].
    pub fn generate_with(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
    ) -> Result<Generation, GenerateError> {
        generation::generate_with(self, prompt, cfg)
    }

    /// See [`Gpt::generate_streaming`].
    pub fn generate_streaming(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
        on_token: impl FnMut(usize),
    ) -> Result<Generation, GenerateError> {
        generation::generate_streaming(self, prompt, cfg, on_token)
    }

    /// See [`Gpt::stream_batch`].
    pub fn stream_batch<P: AsRef<[usize]>>(
        &self,
        prompts: &[P],
        cfg: &SamplingConfig,
    ) -> Result<BatchStream<'_>, GenerateError> {
        generation::stream_batch(self, prompts, cfg)
    }

    /// See [`Gpt::generate_batch`].
    pub fn generate_batch<P: AsRef<[usize]>>(
        &self,
        prompts: &[P],
        cfg: &SamplingConfig,
    ) -> Result<Vec<Generation>, GenerateError> {
        generation::generate_batch(self, prompts, cfg)
    }
}

/// Takes the tensors of a quantized file one by one, checking each name, dtype and shape.
struct Reader<'a> {
    tensors: &'a mut BTreeMap<String, RawTensor>,
    source: &'a str,
}

impl Reader<'_> {
    fn bad(&self, m: String) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("{}: {m}", self.source))
    }

    fn take(&mut self, name: &str, dtype: Dtype, shape: &[usize]) -> io::Result<RawTensor> {
        let t = self
            .tensors
            .remove(name)
            .ok_or_else(|| self.bad(format!("missing tensor {name}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(self.bad(format!(
                "{name}: {} {:?}, expected {} {shape:?}",
                t.dtype.name(),
                t.shape,
                dtype.name()
            )));
        }
        Ok(t)
    }

    fn f32(&mut self, name: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        let t = self.take(name, Dtype::F32, shape)?;
        t.to_f32()
            .ok_or_else(|| self.bad(format!("{name} is not F32")))
    }

    fn q(&mut self, name: &str, rows: usize, cols: usize, f: QuantFormat) -> io::Result<QMatrix> {
        let (dtype, code_cols) = match f.bits {
            Bits::Int8 => (Dtype::I8, cols),
            Bits::Int4 => (Dtype::U8, cols.div_ceil(2)),
        };
        let codes = self.take(&format!("{name}.qweight"), dtype, &[rows, code_cols])?;
        let groups = cols.div_ceil(f.group_size);
        let scales = self.f32(&format!("{name}.scales"), &[rows, groups])?;
        QMatrix::from_storage(rows, cols, f, &codes.bytes, &scales)
            .map_err(|e| self.bad(format!("{name}: {e}")))
    }

    fn lin(
        &mut self,
        name: &str,
        inputs: usize,
        outputs: usize,
        f: QuantFormat,
        bias: bool,
    ) -> io::Result<QLinear> {
        let w = self.q(name, outputs, inputs, f)?;
        let b = if bias {
            Some(self.f32(&format!("{name}.b"), &[outputs])?)
        } else {
            None
        };
        Ok(QLinear { w, b })
    }

    fn norm(&mut self, kind: Norm, name: &str, c: usize, eps: f32) -> io::Result<QNorm> {
        let w = self.f32(&format!("{name}.w"), &[c])?;
        Ok(match kind {
            Norm::LayerNorm => QNorm::Layer {
                w,
                b: self.f32(&format!("{name}.b"), &[c])?,
                eps,
            },
            Norm::RmsNorm => QNorm::Rms { w, eps },
        })
    }
}

fn qlinear(l: &QLinear, x: &[f32], m: usize) -> Vec<f32> {
    let mut out = kernels::qmatmul(x, m, &l.w);
    if let Some(b) = &l.b {
        // the bias is added after the product, as in the f32 path
        for row in out.chunks_mut(l.w.rows()) {
            for (o, &bv) in row.iter_mut().zip(b) {
                *o += bv;
            }
        }
    }
    out
}

impl CachedWeights for QuantGpt {
    fn config(&self) -> &Config {
        &self.cfg
    }

    fn embed_rows(&self, ids: &[usize], pos0: usize, out: &mut [f32]) {
        let c = self.cfg.n_embd;
        for (i, (&id, row)) in ids.iter().zip(out.chunks_mut(c)).enumerate() {
            assert!(id < self.cfg.vocab_size, "token id {id} outside vocab");
            match &self.wte {
                Table::F32(v) => row.copy_from_slice(&v[id * c..(id + 1) * c]),
                Table::Q(q) => q.dequantize_row(id, row),
            }
            if let Some(wpe) = &self.wpe {
                let pe = &wpe[(pos0 + i) * c..(pos0 + i + 1) * c];
                for (r, &p) in row.iter_mut().zip(pe) {
                    *r += p;
                }
            }
        }
    }

    fn norm_rows(&self, at: NormAt, x: &[f32], out: &mut [f32]) {
        let norm = match at {
            NormAt::Ln1(l) => &self.blocks[l].ln1,
            NormAt::Ln2(l) => &self.blocks[l].ln2,
            NormAt::Final => &self.lnf,
        };
        match norm {
            QNorm::Layer { w, b, eps } => {
                kernels::layernorm_rows(x, w, b, *eps, out);
            }
            QNorm::Rms { w, eps } => {
                kernels::rmsnorm_rows(x, w, *eps, out);
            }
        }
    }

    fn linear(&self, layer: usize, proj: Proj, x: &[f32], m: usize) -> Vec<f32> {
        let blk = &self.blocks[layer];
        let lin = match (proj, &blk.mlp) {
            (Proj::Qkv, _) => &blk.qkv,
            (Proj::AttnOut, _) => &blk.proj,
            (Proj::Fc, QMlp::Gelu { fc, .. }) => fc,
            (Proj::Down, QMlp::Gelu { proj, .. }) => proj,
            (Proj::Gate, QMlp::SwiGlu { gate, .. }) => gate,
            (Proj::Up, QMlp::SwiGlu { up, .. }) => up,
            (Proj::Down, QMlp::SwiGlu { proj, .. }) => proj,
            (p, _) => unreachable!("{p:?} is not a layer of this block's MLP"),
        };
        qlinear(lin, x, m)
    }

    fn mlp_kind(&self, layer: usize) -> Mlp {
        match self.blocks[layer].mlp {
            QMlp::Gelu { .. } => Mlp::Gelu,
            QMlp::SwiGlu { .. } => Mlp::SwiGlu,
        }
    }

    fn rope_base(&self, _layer: usize) -> Option<f32> {
        self.rope_base
    }

    fn lm_head(&self, x: &[f32]) -> Vec<f32> {
        let (c, vocab) = (self.cfg.n_embd, self.cfg.vocab_size);
        match &self.wte {
            Table::F32(v) => lm_head_f32(v, c, vocab, x),
            Table::Q(q) => kernels::qmatmul(x, x.len() / c, q),
        }
    }
}

impl Decoder for QuantGpt {
    fn config(&self) -> &Config {
        &self.cfg
    }
    fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        run_cached(self, ids, cache, false)
    }
    fn next_logits(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        run_cached(self, ids, cache, true)
    }
    fn batch_forward_cached(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        run_batch(self, inputs, cache, false)
    }
    fn batch_next_logits(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        run_batch(self, inputs, cache, true)
    }
}

/// The model shape as the `quant_config` JSON: `vocab_size`, `ctx_len`, `n_embd`, `n_head`,
/// `n_layer`, `norm` (`layer` / `rms`), `pos` (`learned` / `rope`), `mlp` (`gelu` / `swiglu`),
/// `n_kv_head` and `mlp_hidden` (`null` = the default), `bias`, `norm_eps`, `rope_base` (`null`
/// without RoPE).
pub fn config_to_json(cfg: &Config, eps: f32, rope_base: Option<f32>) -> String {
    let a = cfg.arch;
    json!({
        "vocab_size": cfg.vocab_size,
        "ctx_len": cfg.ctx_len,
        "n_embd": cfg.n_embd,
        "n_head": cfg.n_head,
        "n_layer": cfg.n_layer,
        "norm": match a.norm { Norm::LayerNorm => "layer", Norm::RmsNorm => "rms" },
        "pos": match a.pos { Pos::Learned => "learned", Pos::Rope => "rope" },
        "mlp": match a.mlp { Mlp::Gelu => "gelu", Mlp::SwiGlu => "swiglu" },
        "n_kv_head": a.n_kv_head,
        "mlp_hidden": a.mlp_hidden,
        "bias": a.bias,
        "norm_eps": eps,
        "rope_base": rope_base,
    })
    .to_string()
}

/// Inverse of [`config_to_json`], validating the shape without panicking.
pub fn config_from_json(text: &str) -> Result<(Config, f32, Option<f32>), String> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let uint = |k: &str| -> Result<usize, String> {
        v.get(k)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("{k} must be a non-negative integer"))
    };
    let opt_uint = |k: &str| -> Result<Option<usize>, String> {
        match v.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(_) => uint(k).map(Some),
        }
    };
    let text_of = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
    let norm = match text_of("norm") {
        "layer" => Norm::LayerNorm,
        "rms" => Norm::RmsNorm,
        o => return Err(format!("norm {o:?}")),
    };
    let pos = match text_of("pos") {
        "learned" => Pos::Learned,
        "rope" => Pos::Rope,
        o => return Err(format!("pos {o:?}")),
    };
    let mlp = match text_of("mlp") {
        "gelu" => Mlp::Gelu,
        "swiglu" => Mlp::SwiGlu,
        o => return Err(format!("mlp {o:?}")),
    };
    let bias = v
        .get("bias")
        .and_then(Value::as_bool)
        .ok_or("bias must be true or false")?;
    let float = |k: &str| v.get(k).and_then(Value::as_f64).map(|f| f as f32);
    let eps = float("norm_eps")
        .filter(|e| e.is_finite() && *e > 0.0)
        .ok_or("norm_eps must be a positive number")?;
    let rope_base = match v.get("rope_base") {
        None | Some(Value::Null) => None,
        Some(_) => Some(
            float("rope_base")
                .filter(|b| b.is_finite() && *b > 0.0)
                .ok_or("rope_base must be a positive number")?,
        ),
    };
    if (pos == Pos::Rope) != rope_base.is_some() {
        return Err("rope_base must be given exactly when pos is rope".into());
    }
    let cfg = Config {
        vocab_size: uint("vocab_size")?,
        ctx_len: uint("ctx_len")?,
        n_embd: uint("n_embd")?,
        n_head: uint("n_head")?,
        n_layer: uint("n_layer")?,
        arch: Arch {
            norm,
            pos,
            mlp,
            n_kv_head: opt_uint("n_kv_head")?,
            mlp_hidden: opt_uint("mlp_hidden")?,
            bias,
        },
    };
    // every condition Config::validate asserts, as errors
    if cfg.vocab_size == 0 || cfg.ctx_len == 0 || cfg.n_embd == 0 || cfg.n_layer == 0 {
        return Err("vocab_size, ctx_len, n_embd and n_layer must be positive".into());
    }
    if cfg.n_head == 0 || !cfg.n_embd.is_multiple_of(cfg.n_head) {
        return Err(format!(
            "n_embd {} must divide by n_head {}",
            cfg.n_embd, cfg.n_head
        ));
    }
    let kv = cfg.kv_heads();
    if kv == 0 || !cfg.n_head.is_multiple_of(kv) {
        return Err(format!(
            "n_head {} must be a multiple of n_kv_head {kv}",
            cfg.n_head
        ));
    }
    if pos == Pos::Rope && cfg.head_dim() % 2 != 0 {
        return Err("RoPE needs an even head size".into());
    }
    if cfg.mlp_hidden() == 0 {
        return Err("mlp_hidden must be positive".into());
    }
    // sizes that would overflow when the tensors are allocated
    cfg.vocab_size
        .checked_mul(cfg.n_embd)
        .and_then(|_| cfg.ctx_len.checked_mul(cfg.n_embd))
        .and_then(|_| cfg.mlp_hidden().checked_mul(cfg.n_embd))
        .ok_or("model shape overflows")?;
    Ok((cfg, eps, rope_base))
}
