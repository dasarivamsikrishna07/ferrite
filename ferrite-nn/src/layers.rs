//! The building blocks of a transformer as [`Module`]s: [`Linear`], [`Embedding`], [`LayerNorm`],
//! [`RmsNorm`], the GELU and SwiGLU feed-forward layers and causal self-attention.
//!
//! Every layer is a plain struct with public tensor (or child-layer) fields and a `forward` method
//! that runs the same ferrite-core ops, in the same order, that `Gpt` ran before it was built from
//! these layers, so the model's outputs and gradients are bit-identical. Weights use the `x @ W`
//! orientation (`[in, out]`), GPT-2's Conv1D layout.
//!
//! Parameter names (local to each layer, see [`Module`]):
//!
//! | layer                     | parameters                         |
//! |---------------------------|------------------------------------|
//! | [`Linear`]                | `w` `[in, out]`, `b` `[out]` (optional), LoRA adapters `lora_*` (see [`crate::lora`]) |
//! | [`Embedding`]             | `weight` `[n, dim]`                |
//! | [`LayerNorm`]             | `w`, `b` `[dim]`                   |
//! | [`RmsNorm`]               | `w` `[dim]`                        |
//! | [`GeluMlp`]               | `fc.*`, `proj.*`                   |
//! | [`SwiGluMlp`]             | `gate.*`, `up.*`, `proj.*`         |
//! | [`CausalSelfAttention`]   | `qkv.*`, `proj.*`                  |

use ferrite_core::Tensor;

use crate::gpt::{Mlp, Norm};
use crate::lora::LoraAdapter;
use crate::module::{Module, visit_child};

/// The epsilon GPT-2 and this crate use for both norms.
pub const NORM_EPS: f32 = 1e-5;

fn param(t: Tensor) -> Tensor {
    t.requires_grad()
}

// ---- Linear ---------------------------------------------------------------------------------

/// `y = x @ w + b` with `w` `[in, out]` and an optional bias `[out]`, plus the low-rank updates
/// of any LoRA adapters attached to it (none by default; see [`crate::lora`]).
pub struct Linear {
    pub w: Tensor,
    pub b: Option<Tensor>,
    /// LoRA adapters, each writing a block of output columns. Empty unless
    /// [`Linear::add_adapter`] (or [`Gpt::add_lora`](crate::Gpt::add_lora)) attached some; with
    /// none, [`Linear::forward`] is exactly `x @ w + b`.
    pub lora: Vec<LoraAdapter>,
}

impl Linear {
    /// Weight N(0, `std`) from [`Tensor::randn`] with `seed`, bias (if any) zero; both trainable.
    pub fn new(in_features: usize, out_features: usize, bias: bool, std: f32, seed: u64) -> Linear {
        Linear {
            w: param(Tensor::randn(&[in_features, out_features], std, seed)),
            b: bias.then(|| param(Tensor::zeros(&[out_features]))),
            lora: Vec::new(),
        }
    }

    /// A layer from existing tensors (loaded weights). They are used as given: call
    /// [`Tensor::requires_grad`] on them first if they should train.
    ///
    /// # Panics
    /// If `w` is not 2-D or `b` is not `[w.shape()[1]]`.
    pub fn from_tensors(w: Tensor, b: Option<Tensor>) -> Linear {
        assert_eq!(
            w.ndim(),
            2,
            "Linear weight must be [in, out], got {:?}",
            w.shape()
        );
        if let Some(b) = &b {
            assert_eq!(
                b.shape(),
                &[w.shape()[1]],
                "Linear bias shape {:?} does not fit weight {:?}",
                b.shape(),
                w.shape()
            );
        }
        Linear {
            w,
            b,
            lora: Vec::new(),
        }
    }

    pub fn in_features(&self) -> usize {
        self.w.shape()[0]
    }

    pub fn out_features(&self) -> usize {
        self.w.shape()[1]
    }

    /// `x [.., in] -> [.., out]`: `x @ w + b`, plus `scaling · dropout(x) @ A @ B` for every
    /// attached adapter that is not merged into `w` (see [`crate::lora`]).
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let y = x.matmul(&self.w);
        let y = match &self.b {
            Some(b) => y.add(b),
            None => y,
        };
        match crate::lora::adapter_delta(self, x) {
            Some(d) => y.add(&d),
            None => y,
        }
    }
}

impl Module for Linear {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        f("w", &self.w);
        if let Some(b) = &self.b {
            f("b", b);
        }
        for a in &self.lora {
            f(&a.a_name(), &a.a);
            f(&a.b_name(), &a.b);
        }
    }
}

// ---- Embedding ------------------------------------------------------------------------------

/// A lookup table `[n, dim]`: row `i` is the vector of id `i`.
pub struct Embedding {
    pub weight: Tensor,
}

impl Embedding {
    /// N(0, `std`) from [`Tensor::randn`] with `seed`, trainable.
    pub fn new(n: usize, dim: usize, std: f32, seed: u64) -> Embedding {
        Embedding {
            weight: param(Tensor::randn(&[n, dim], std, seed)),
        }
    }

    /// # Panics
    /// If `weight` is not 2-D.
    pub fn from_tensor(weight: Tensor) -> Embedding {
        assert_eq!(
            weight.ndim(),
            2,
            "Embedding table must be [n, dim], got {:?}",
            weight.shape()
        );
        Embedding { weight }
    }

    pub fn num_embeddings(&self) -> usize {
        self.weight.shape()[0]
    }

    pub fn dim(&self) -> usize {
        self.weight.shape()[1]
    }

    /// The rows of `ids` (laid out as `ids_shape`): output `[..ids_shape, dim]`. Panics on an id
    /// outside the table (see [`Tensor::embedding`]).
    pub fn forward(&self, ids: &[usize], ids_shape: &[usize]) -> Tensor {
        self.weight.embedding(ids, ids_shape)
    }
}

impl Module for Embedding {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        f("weight", &self.weight);
    }
}

// ---- norms ----------------------------------------------------------------------------------

/// `(x − mean) / sqrt(var + eps) · w + b` over the last dimension.
pub struct LayerNorm {
    pub w: Tensor,
    pub b: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    /// Identity at initialisation: `w = 1`, `b = 0`, eps [`NORM_EPS`].
    pub fn new(dim: usize) -> LayerNorm {
        LayerNorm {
            w: param(Tensor::ones(&[dim])),
            b: param(Tensor::zeros(&[dim])),
            eps: NORM_EPS,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.layernorm(&self.w, &self.b, self.eps)
    }
}

impl Module for LayerNorm {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        f("w", &self.w);
        f("b", &self.b);
    }
}

/// `x / sqrt(mean(x²) + eps) · w` over the last dimension.
pub struct RmsNorm {
    pub w: Tensor,
    pub eps: f32,
}

impl RmsNorm {
    /// Identity gain `w = 1`, eps [`NORM_EPS`].
    pub fn new(dim: usize) -> RmsNorm {
        RmsNorm {
            w: param(Tensor::ones(&[dim])),
            eps: NORM_EPS,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.rmsnorm(&self.w, self.eps)
    }
}

impl Module for RmsNorm {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        f("w", &self.w);
    }
}

/// Either norm, chosen by an [`Arch`](crate::Arch)'s [`Norm`] switch.
pub enum NormLayer {
    LayerNorm(LayerNorm),
    RmsNorm(RmsNorm),
}

impl NormLayer {
    pub fn new(kind: Norm, dim: usize) -> NormLayer {
        match kind {
            Norm::LayerNorm => NormLayer::LayerNorm(LayerNorm::new(dim)),
            Norm::RmsNorm => NormLayer::RmsNorm(RmsNorm::new(dim)),
        }
    }

    pub fn kind(&self) -> Norm {
        match self {
            NormLayer::LayerNorm(_) => Norm::LayerNorm,
            NormLayer::RmsNorm(_) => Norm::RmsNorm,
        }
    }

    /// The gain `w`.
    pub fn weight(&self) -> &Tensor {
        match self {
            NormLayer::LayerNorm(n) => &n.w,
            NormLayer::RmsNorm(n) => &n.w,
        }
    }

    /// The bias (LayerNorm only).
    pub fn bias(&self) -> Option<&Tensor> {
        match self {
            NormLayer::LayerNorm(n) => Some(&n.b),
            NormLayer::RmsNorm(_) => None,
        }
    }

    pub fn eps(&self) -> f32 {
        match self {
            NormLayer::LayerNorm(n) => n.eps,
            NormLayer::RmsNorm(n) => n.eps,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            NormLayer::LayerNorm(n) => n.forward(x),
            NormLayer::RmsNorm(n) => n.forward(x),
        }
    }
}

impl Module for NormLayer {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        match self {
            NormLayer::LayerNorm(n) => n.visit_parameters(f),
            NormLayer::RmsNorm(n) => n.visit_parameters(f),
        }
    }
}

// ---- feed-forward ---------------------------------------------------------------------------

/// `proj(gelu(fc(x)))` (GPT-2; tanh-approximated GELU).
pub struct GeluMlp {
    pub fc: Linear,
    pub proj: Linear,
}

impl GeluMlp {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.proj.forward(&self.fc.forward(x).gelu())
    }
}

impl Module for GeluMlp {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        visit_child("fc", &self.fc, f);
        visit_child("proj", &self.proj, f);
    }
}

/// `proj(silu(gate(x)) ⊙ up(x))` (Shazeer 2020; Llama).
pub struct SwiGluMlp {
    pub gate: Linear,
    pub up: Linear,
    pub proj: Linear,
}

impl SwiGluMlp {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let up = self.up.forward(x);
        self.proj.forward(&self.gate.forward(x).silu().mul(&up))
    }
}

impl Module for SwiGluMlp {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        visit_child("gate", &self.gate, f);
        visit_child("up", &self.up, f);
        visit_child("proj", &self.proj, f);
    }
}

/// Either feed-forward layer, chosen by an [`Arch`](crate::Arch)'s [`Mlp`] switch.
pub enum FeedForward {
    Gelu(GeluMlp),
    SwiGlu(SwiGluMlp),
}

impl FeedForward {
    /// `dim -> hidden -> dim`. Matrices into the hidden layer are N(0, 0.02), the projection back
    /// N(0, `proj_std`); `next_seed` is called once per matrix in the order fc (or gate, up), proj.
    pub fn new(
        kind: Mlp,
        dim: usize,
        hidden: usize,
        bias: bool,
        proj_std: f32,
        next_seed: &mut dyn FnMut() -> u64,
    ) -> FeedForward {
        match kind {
            Mlp::Gelu => {
                let fc = Linear::new(dim, hidden, bias, 0.02, next_seed());
                let proj = Linear::new(hidden, dim, bias, proj_std, next_seed());
                FeedForward::Gelu(GeluMlp { fc, proj })
            }
            Mlp::SwiGlu => {
                let gate = Linear::new(dim, hidden, bias, 0.02, next_seed());
                let up = Linear::new(dim, hidden, bias, 0.02, next_seed());
                let proj = Linear::new(hidden, dim, bias, proj_std, next_seed());
                FeedForward::SwiGlu(SwiGluMlp { gate, up, proj })
            }
        }
    }

    pub fn kind(&self) -> Mlp {
        match self {
            FeedForward::Gelu(_) => Mlp::Gelu,
            FeedForward::SwiGlu(_) => Mlp::SwiGlu,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            FeedForward::Gelu(m) => m.forward(x),
            FeedForward::SwiGlu(m) => m.forward(x),
        }
    }
}

impl Module for FeedForward {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        match self {
            FeedForward::Gelu(m) => m.visit_parameters(f),
            FeedForward::SwiGlu(m) => m.visit_parameters(f),
        }
    }
}

// ---- attention ------------------------------------------------------------------------------

/// Multi-head (or grouped-query) causal self-attention with a fused q|k|v projection.
///
/// `qkv` maps `[.., C]` to `C + 2·n_kv_head·D` columns (D = C / n_head): q, then k, then v. With
/// `n_kv_head == n_head` the columns are laid out `[3, H, D]`, GPT-2's `c_attn`. Query head `i`
/// reads kv head `i / (n_head / n_kv_head)`. With `rope_base` set, q and k are rotated (RoPE)
/// before the scores.
pub struct CausalSelfAttention {
    pub qkv: Linear,
    pub proj: Linear,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub rope_base: Option<f32>,
}

impl CausalSelfAttention {
    /// # Panics
    /// If the projection shapes don't fit `n_head` / `n_kv_head` (C must divide by n_head, n_head
    /// by n_kv_head, `qkv` must be `[C, C + 2·n_kv_head·D]`, `proj` `[C, C]`), or RoPE is on with
    /// an odd head size.
    pub fn new(
        qkv: Linear,
        proj: Linear,
        n_head: usize,
        n_kv_head: usize,
        rope_base: Option<f32>,
    ) -> CausalSelfAttention {
        let c = qkv.in_features();
        assert!(
            n_head > 0 && c.is_multiple_of(n_head),
            "n_embd {c} must divide by n_head {n_head}"
        );
        assert!(
            n_kv_head > 0 && n_head.is_multiple_of(n_kv_head),
            "n_head {n_head} must be a multiple of n_kv_head {n_kv_head}"
        );
        let d = c / n_head;
        assert_eq!(
            qkv.out_features(),
            c + 2 * n_kv_head * d,
            "qkv projection width"
        );
        assert_eq!(
            (proj.in_features(), proj.out_features()),
            (c, c),
            "attention output projection must be [C, C]"
        );
        assert!(
            rope_base.is_none() || d.is_multiple_of(2),
            "RoPE needs an even head size, got {d}"
        );
        CausalSelfAttention {
            qkv,
            proj,
            n_head,
            n_kv_head,
            rope_base,
        }
    }

    pub fn n_embd(&self) -> usize {
        self.qkv.in_features()
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd() / self.n_head
    }

    /// `x` `[B, T, C]` (already normalised) -> `[B, T, C]`.
    pub fn forward(&self, x: &Tensor, b: usize, t: usize) -> Tensor {
        let (c, h, kv) = (self.n_embd(), self.n_head, self.n_kv_head);
        let d = c / h;
        let qkv = self.qkv.forward(x);
        let (mut q, mut k, mut v) = if kv == h {
            // one matmul makes q, k and v: [B,T,3C] -> [B,T,3,H,D] -> [3,B,H,T,D]
            let qkv = qkv.reshape(&[b, t, 3, h, d]).permute(&[2, 0, 3, 1, 4]);
            let part = |i: usize| qkv.narrow(0, i, 1).reshape(&[b, h, t, d]);
            (part(0), part(1), part(2))
        } else {
            // columns q (C) | k (kv·D) | v (kv·D); each -> [B, heads, T, D]
            let part = |start: usize, heads: usize| {
                qkv.narrow(2, start, heads * d)
                    .reshape(&[b, t, heads, d])
                    .permute(&[0, 2, 1, 3])
            };
            (part(0, h), part(c, kv), part(c + kv * d, kv))
        };
        if let Some(base) = self.rope_base {
            q = q.rope(base, 0);
            k = k.rope(base, 0);
        }
        if kv < h {
            // grouped-query attention: query head i reads kv head i / (h / kv)
            k = k.repeat_interleave(1, h / kv);
            v = v.repeat_interleave(1, h / kv);
        }
        // scores [B,H,T,T]; scale 1/√D keeps their variance ~1 so softmax isn't saturated
        let att = q
            .matmul(&k.transpose(2, 3))
            .causal_softmax(1.0 / (d as f32).sqrt());
        let y = att.matmul(&v).permute(&[0, 2, 1, 3]).reshape(&[b, t, c]);
        self.proj.forward(&y)
    }
}

impl Module for CausalSelfAttention {
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor)) {
        visit_child("qkv", &self.qkv, f);
        visit_child("proj", &self.proj, f);
    }
}
