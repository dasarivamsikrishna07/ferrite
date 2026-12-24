//! GPT-2: token + learned position embeddings, pre-LayerNorm blocks of causal self-attention and a
//! GELU MLP on a residual stream, a final LayerNorm, and an output head tied to the token embedding.
//!
//! The same model can be built with the "modern" upgrades that Llama-style models use, one
//! [`Arch`] switch each, so they can be measured one at a time on the same engine
//! (docs/experiments/01-modern-upgrades.md):
//!
//! | switch              | GPT-2 ([`Arch::GPT2`])          | modern option                                   |
//! |---------------------|---------------------------------|-------------------------------------------------|
//! | [`Norm`]            | LayerNorm (gain + bias)         | RMSNorm (gain only)                             |
//! | [`Pos`]             | learned `wpe` added to the input| RoPE on q and k in every layer, no `wpe`        |
//! | [`Mlp`]             | W2·gelu(W1·x), hidden 4C        | W2·(silu(W1·x) ⊙ W3·x), hidden 8·round(C/3)     |
//! | `n_kv_head`         | = n_head                        | < n_head: grouped-query attention               |
//! | `bias`              | biases in every Linear          | no Linear biases                                |
//!
//! [`Arch::GPT2`] is exactly the original model: same parameters, same names, same initialisation
//! stream and the same arithmetic (the golden `gpt_tiny` test pins it to PyTorch).
//!
//! Weights use the "x @ W" orientation ([in, out]), the same as GPT-2's original Conv1D layers, so
//! real GPT-2 checkpoints load without transposes.

use ferrite_core::{Tensor, safetensors};

use crate::kv_cache::KvCache;

/// Normalisation used before attention, before the MLP and before the output head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    /// (x − mean) / std · w + b  (GPT-2)
    LayerNorm,
    /// x / rms(x) · w  (Llama)
    RmsNorm,
}

/// How the model knows token order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pos {
    /// A learned [ctx, C] table added to the token embeddings (GPT-2).
    Learned,
    /// Rotary embeddings applied to q and k inside every attention layer (Llama), base [`ROPE_BASE`].
    Rope,
}

/// The feed-forward block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mlp {
    /// W2 · gelu(W1 · x)  (GPT-2)
    Gelu,
    /// W2 · (silu(W1 · x) ⊙ W3 · x)  (Shazeer 2020; Llama)
    SwiGlu,
}

/// The architecture switches. [`Arch::GPT2`] is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub norm: Norm,
    pub pos: Pos,
    pub mlp: Mlp,
    /// Key/value heads. `None` means one per query head (standard multi-head attention); fewer
    /// is grouped-query attention, each kv head shared by n_head / n_kv_head query heads.
    pub n_kv_head: Option<usize>,
    /// MLP hidden width. `None` means 4C for GELU and 8·round(C/3) for SwiGLU (the
    /// multiple of 8 nearest 8C/3, which gives SwiGLU's three matrices the same weight count as
    /// GELU's two). Set explicitly to match parameter counts across variants.
    pub mlp_hidden: Option<usize>,
    /// Biases in the Linear layers (qkv, attention output, MLP). LayerNorm keeps its own bias
    /// either way; RMSNorm never has one.
    pub bias: bool,
}

impl Arch {
    pub const GPT2: Arch = Arch {
        norm: Norm::LayerNorm,
        pos: Pos::Learned,
        mlp: Mlp::Gelu,
        n_kv_head: None,
        mlp_hidden: None,
        bias: true,
    };
    /// Llama-style: RMSNorm, RoPE, SwiGLU, no biases. Set `n_kv_head` for grouped-query attention.
    pub const LLAMA: Arch = Arch {
        norm: Norm::RmsNorm,
        pos: Pos::Rope,
        mlp: Mlp::SwiGlu,
        n_kv_head: None,
        mlp_hidden: None,
        bias: false,
    };
}

impl Default for Arch {
    fn default() -> Arch {
        Arch::GPT2
    }
}

/// RoPE frequency base (the value of the RoPE paper, GPT-NeoX and Llama 1/2).
pub const ROPE_BASE: f32 = 10000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub arch: Arch,
}

impl Config {
    /// GPT-2 small: 124M parameters (vocab padded to 50304 for GPU-friendly sizes).
    pub fn gpt2_small() -> Config {
        Config {
            vocab_size: 50304,
            ctx_len: 1024,
            n_embd: 768,
            n_head: 12,
            n_layer: 12,
            arch: Arch::GPT2,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Number of key/value heads (= n_head unless grouped-query attention is on).
    pub fn kv_heads(&self) -> usize {
        self.arch.n_kv_head.unwrap_or(self.n_head)
    }

    /// Width of the fused q|k|v projection: C for q plus kv_heads · D each for k and v.
    pub fn qkv_width(&self) -> usize {
        self.n_embd + 2 * self.kv_heads() * self.head_dim()
    }

    pub fn mlp_hidden(&self) -> usize {
        let c = self.n_embd;
        self.arch.mlp_hidden.unwrap_or(match self.arch.mlp {
            Mlp::Gelu => 4 * c,
            // 8·round(C/3): (C + 1) / 3 rounds C/3 to the nearest integer (thirds never tie)
            Mlp::SwiGlu => 8 * ((c + 1) / 3).max(1),
        })
    }

    /// Panics with a clear message if the switches don't fit the sizes.
    pub fn validate(&self) {
        assert_eq!(self.n_embd % self.n_head, 0, "n_embd must divide by n_head");
        let kv = self.kv_heads();
        assert!(
            kv >= 1 && self.n_head.is_multiple_of(kv),
            "n_head {} must be a multiple of n_kv_head {kv}",
            self.n_head
        );
        if self.arch.pos == Pos::Rope {
            assert!(
                self.head_dim().is_multiple_of(2),
                "RoPE needs an even head size, got {}",
                self.head_dim()
            );
        }
        assert!(self.mlp_hidden() > 0, "MLP hidden width must be positive");
    }

    /// Parameter count, computed from the shapes (equals `Gpt::num_params`).
    pub fn num_params(&self) -> usize {
        let (v, t, c, l) = (self.vocab_size, self.ctx_len, self.n_embd, self.n_layer);
        let a = self.arch;
        let norm = match a.norm {
            Norm::LayerNorm => 2 * c,
            Norm::RmsNorm => c,
        };
        let lin = |i: usize, o: usize| i * o + if a.bias { o } else { 0 };
        let hdn = self.mlp_hidden();
        let mlp = match a.mlp {
            Mlp::Gelu => lin(c, hdn) + lin(hdn, c),
            Mlp::SwiGlu => 2 * lin(c, hdn) + lin(hdn, c),
        };
        let per_block = norm + lin(c, self.qkv_width()) + lin(c, c) + norm + mlp;
        let wpe = if a.pos == Pos::Learned { t * c } else { 0 };
        v * c + wpe + l * per_block + norm
    }

    /// A stable text form, stored in checkpoints so a run is never resumed with a different model.
    /// For [`Arch::GPT2`] it is exactly the `Debug` form `Config` had before `arch` existed, so
    /// checkpoints written by earlier versions still resume.
    pub fn describe(&self) -> String {
        if self.arch == Arch::GPT2 {
            format!(
                "Config {{ vocab_size: {}, ctx_len: {}, n_embd: {}, n_head: {}, n_layer: {} }}",
                self.vocab_size, self.ctx_len, self.n_embd, self.n_head, self.n_layer
            )
        } else {
            format!("{self:?}")
        }
    }
}

pub struct Block {
    pub ln1_w: Tensor,
    /// `None` with RMSNorm.
    pub ln1_b: Option<Tensor>,
    pub qkv_w: Tensor,
    pub qkv_b: Option<Tensor>,
    pub proj_w: Tensor,
    pub proj_b: Option<Tensor>,
    pub ln2_w: Tensor,
    pub ln2_b: Option<Tensor>,
    /// GELU: the first MLP matrix. SwiGLU: the gate matrix W1 (named `mlp.gate`).
    pub fc_w: Tensor,
    pub fc_b: Option<Tensor>,
    /// SwiGLU only: the "up" matrix W3.
    pub up_w: Option<Tensor>,
    pub up_b: Option<Tensor>,
    pub fcproj_w: Tensor,
    pub fcproj_b: Option<Tensor>,
}

pub struct Gpt {
    pub cfg: Config,
    pub wte: Tensor,
    /// `None` with RoPE.
    pub wpe: Option<Tensor>,
    pub blocks: Vec<Block>,
    pub lnf_w: Tensor,
    pub lnf_b: Option<Tensor>,
}

pub(crate) const LN_EPS: f32 = 1e-5;

/// Sample an index from logits: keep the top-k, apply temperature, softmax, draw.
///
/// - `temperature <= 0` is greedy: the arg-max (the lowest index among equal maxima), whatever
///   `top_k` is.
/// - `top_k == 0` (or `top_k >= V`) disables the top-k filter and samples from the whole
///   distribution: the Hugging Face / llama.cpp convention. (Before this was fixed, 0 was treated
///   as 1, so `top_k = 0` silently meant greedy.)
///
/// Candidates are ordered by logit, descending, ties by index ascending (the order a stable sort
/// gives). The top-k candidates are selected in O(V) and only those k are sorted, so the result is
/// identical to sorting the whole vocabulary and truncating.
fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> usize {
    assert!(!logits.is_empty(), "sample needs at least one logit");
    // descending logit, then ascending index: a strict total order, so the top-k set is unique
    let order = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
    if temperature <= 0.0 {
        // greedy
        return (0..logits.len())
            .min_by(order)
            .expect("logits are non-empty");
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, order);
        idx.truncate(k);
    }
    idx.sort_unstable_by(order);
    let mx = logits[idx[0]];
    let w: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - mx) / temperature).exp())
        .collect();
    let total: f32 = w.iter().sum();
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let mut r = (*rng >> 11) as f32 / (1u64 << 53) as f32 * total;
    for (i, wi) in idx.iter().zip(&w) {
        r -= wi;
        if r <= 0.0 {
            return *i;
        }
    }
    idx[idx.len() - 1]
}

/// x @ w (+ b).
fn linear(x: &Tensor, w: &Tensor, b: &Option<Tensor>) -> Tensor {
    let y = x.matmul(w);
    match b {
        Some(b) => y.add(b),
        None => y,
    }
}

impl Gpt {
    /// GPT-2 initialisation: N(0, 0.02) weights, zero biases, norms at identity, and the two
    /// projections that write into the residual stream scaled by 1/√(2·n_layer) so the stream's
    /// variance doesn't grow with depth. The modern options use the same rules (SwiGLU's gate and
    /// up matrices N(0, 0.02), its down projection the residual scale).
    pub fn new(cfg: Config, seed: u64) -> Gpt {
        cfg.validate();
        let (c, a) = (cfg.n_embd, cfg.arch);
        let hdn = cfg.mlp_hidden();
        let resid_std = 0.02 / ((2 * cfg.n_layer) as f32).sqrt();
        let mut s = seed;
        // draw order matters: Arch::GPT2 must consume the seed stream exactly as it always has
        let mut rand = |shape: &[usize], std: f32| {
            s += 1;
            Tensor::randn(shape, std, s).requires_grad()
        };
        let zeros = |n: usize| Tensor::zeros(&[n]).requires_grad();
        let ones = |n: usize| Tensor::ones(&[n]).requires_grad();
        let bias = |n: usize| a.bias.then(|| zeros(n));
        let norm_b = |n: usize| (a.norm == Norm::LayerNorm).then(|| zeros(n));
        let wte = rand(&[cfg.vocab_size, c], 0.02);
        let wpe = (a.pos == Pos::Learned).then(|| rand(&[cfg.ctx_len, c], 0.01));
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            let qkv_w = rand(&[c, cfg.qkv_width()], 0.02);
            let proj_w = rand(&[c, c], resid_std);
            let fc_w = rand(&[c, hdn], 0.02);
            let up_w = (a.mlp == Mlp::SwiGlu).then(|| rand(&[c, hdn], 0.02));
            let fcproj_w = rand(&[hdn, c], resid_std);
            blocks.push(Block {
                ln1_w: ones(c),
                ln1_b: norm_b(c),
                qkv_w,
                qkv_b: bias(cfg.qkv_width()),
                proj_w,
                proj_b: bias(c),
                ln2_w: ones(c),
                ln2_b: norm_b(c),
                fc_w,
                fc_b: bias(hdn),
                up_b: up_w.as_ref().and_then(|_| bias(hdn)),
                up_w,
                fcproj_w,
                fcproj_b: bias(c),
            });
        }
        Gpt {
            cfg,
            wte,
            wpe,
            blocks,
            lnf_w: ones(c),
            lnf_b: norm_b(c),
        }
    }

    /// Named parameters in a stable order (also the checkpoint names). Absent tensors (biases a
    /// variant doesn't have, `wpe` under RoPE) are simply not listed.
    pub fn parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("wte".to_string(), self.wte.clone())];
        if let Some(wpe) = &self.wpe {
            p.push(("wpe".to_string(), wpe.clone()));
        }
        let swiglu = self.cfg.arch.mlp == Mlp::SwiGlu;
        let fc = if swiglu { "mlp.gate" } else { "mlp.fc" };
        let (fc_w, fc_b) = (format!("{fc}.w"), format!("{fc}.b"));
        for (i, b) in self.blocks.iter().enumerate() {
            let named: [(&str, Option<&Tensor>); 14] = [
                ("ln1.w", Some(&b.ln1_w)),
                ("ln1.b", b.ln1_b.as_ref()),
                ("attn.qkv.w", Some(&b.qkv_w)),
                ("attn.qkv.b", b.qkv_b.as_ref()),
                ("attn.proj.w", Some(&b.proj_w)),
                ("attn.proj.b", b.proj_b.as_ref()),
                ("ln2.w", Some(&b.ln2_w)),
                ("ln2.b", b.ln2_b.as_ref()),
                (&fc_w, Some(&b.fc_w)),
                (&fc_b, b.fc_b.as_ref()),
                ("mlp.up.w", b.up_w.as_ref()),
                ("mlp.up.b", b.up_b.as_ref()),
                ("mlp.proj.w", Some(&b.fcproj_w)),
                ("mlp.proj.b", b.fcproj_b.as_ref()),
            ];
            for (n, t) in named {
                if let Some(t) = t {
                    p.push((format!("h{i}.{n}"), t.clone()));
                }
            }
        }
        p.push(("lnf.w".to_string(), self.lnf_w.clone()));
        if let Some(b) = &self.lnf_b {
            p.push(("lnf.b".to_string(), b.clone()));
        }
        p
    }

    pub fn num_params(&self) -> usize {
        self.parameters().iter().map(|(_, t)| t.numel()).sum()
    }

    /// The configured normalisation of x [.., C].
    fn norm(&self, x: &Tensor, w: &Tensor, b: &Option<Tensor>) -> Tensor {
        match self.cfg.arch.norm {
            Norm::LayerNorm => x.layernorm(w, b.as_ref().expect("LayerNorm bias"), LN_EPS),
            Norm::RmsNorm => x.rmsnorm(w, LN_EPS),
        }
    }

    /// Logits [B·T, V] for token ids laid out as [B, T].
    pub fn forward(&self, ids: &[usize], b: usize, t: usize) -> Tensor {
        assert!(
            t <= self.cfg.ctx_len,
            "sequence length {t} exceeds context {}",
            self.cfg.ctx_len
        );
        let c = self.cfg.n_embd;
        // token embedding [B,T,C] (+ position embedding [T,C], broadcast over B)
        let mut x = self.wte.embedding(ids, &[b, t]);
        if let Some(wpe) = &self.wpe {
            x = x.add(&wpe.narrow(0, 0, t));
        }
        for blk in &self.blocks {
            x = x.add(&self.attention(blk, &self.norm(&x, &blk.ln1_w, &blk.ln1_b), b, t));
            let h = self.norm(&x, &blk.ln2_w, &blk.ln2_b);
            x = x.add(&self.mlp(blk, &h));
        }
        let x = self.norm(&x, &self.lnf_w, &self.lnf_b).reshape(&[b * t, c]);
        // tied output head: logits = x · wteᵀ, without a transposed copy of wte (bit-identical
        // to x.matmul(&wte.transpose(0, 1)), which copied the whole table forward and backward)
        x.matmul_t(&self.wte)
    }

    fn mlp(&self, blk: &Block, h: &Tensor) -> Tensor {
        let hidden = match self.cfg.arch.mlp {
            Mlp::Gelu => linear(h, &blk.fc_w, &blk.fc_b).gelu(),
            Mlp::SwiGlu => {
                let up = linear(h, blk.up_w.as_ref().expect("SwiGLU up"), &blk.up_b);
                linear(h, &blk.fc_w, &blk.fc_b).silu().mul(&up)
            }
        };
        linear(&hidden, &blk.fcproj_w, &blk.fcproj_b)
    }

    /// Multi-head (or grouped-query) causal self-attention on an already-normalised x [B, T, C].
    fn attention(&self, blk: &Block, x: &Tensor, b: usize, t: usize) -> Tensor {
        let (c, h, kv) = (self.cfg.n_embd, self.cfg.n_head, self.cfg.kv_heads());
        let d = c / h;
        let qkv = linear(x, &blk.qkv_w, &blk.qkv_b);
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
        if self.cfg.arch.pos == Pos::Rope {
            q = q.rope(ROPE_BASE, 0);
            k = k.rope(ROPE_BASE, 0);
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
        linear(&y, &blk.proj_w, &blk.proj_b)
    }

    /// Mean next-token cross-entropy for inputs/targets laid out as [B, T].
    pub fn loss(&self, ids: &[usize], targets: &[usize], b: usize, t: usize) -> Tensor {
        self.forward(ids, b, t).cross_entropy(targets)
    }

    /// Sample `n` new tokens after `prompt` (temperature + top-k; `temperature <= 0` is greedy,
    /// `top_k == 0` means no top-k filter, i.e. sample from the full distribution).
    /// Returns the prompt followed by the new tokens.
    ///
    /// Uses the KV cache ([`KvCache`]): the prompt is prefilled once, then each step runs one token.
    /// The model only sees the last `ctx_len` tokens; once the sequence is longer than that, every
    /// step re-prefills the sliding window (positions shift, so the cached keys no longer apply).
    /// That is exactly what [`Gpt::generate_uncached`] computes, so both return the same tokens.
    pub fn generate(
        &self,
        prompt: &[usize],
        n: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> Vec<usize> {
        assert!(!prompt.is_empty(), "generate needs a non-empty prompt");
        let ctx = self.cfg.ctx_len;
        let mut ids = prompt.to_vec();
        if n == 0 {
            return ids;
        }
        let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
        let mut cache = KvCache::new(&self.cfg);
        let mut logits = self.next_logits(&ids[ids.len().saturating_sub(ctx)..], &mut cache);
        for step in 0..n {
            let next = sample(&logits, temperature, top_k, &mut rng);
            ids.push(next);
            if step + 1 == n {
                break;
            }
            logits = if ids.len() <= ctx {
                self.next_logits(&[next], &mut cache)
            } else {
                cache.clear();
                self.next_logits(&ids[ids.len() - ctx..], &mut cache)
            };
        }
        ids
    }

    /// [`Gpt::generate`] without the cache: re-runs the full forward over the whole window for every
    /// token. Kept as the reference the cached path is tested and benchmarked against.
    pub fn generate_uncached(
        &self,
        prompt: &[usize],
        n: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> Vec<usize> {
        assert!(!prompt.is_empty(), "generate needs a non-empty prompt");
        let mut ids = prompt.to_vec();
        let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
        ferrite_core::no_grad(|| {
            for _ in 0..n {
                let start = ids.len().saturating_sub(self.cfg.ctx_len);
                let window = &ids[start..];
                let logits = self.forward(window, 1, window.len()).to_vec();
                let v = self.cfg.vocab_size;
                let last = &logits[(window.len() - 1) * v..window.len() * v];
                ids.push(sample(last, temperature, top_k, &mut rng));
            }
        });
        ids
    }

    /// Save the weights. The model's [`Config::describe`] is stored as `model_config` metadata
    /// (unless the caller supplies one), so [`Gpt::load_weights`] can refuse a mismatched file.
    ///
    /// The file is written to `<path>.tmp` and then renamed over `path`, so a crash mid-write
    /// never leaves a truncated file (the old one, if any, stays intact until the rename).
    pub fn save(&self, path: &str, metadata: &[(&str, &str)]) -> std::io::Result<()> {
        let params = self.parameters();
        let refs: Vec<(&str, &Tensor)> = params.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let desc = self.cfg.describe();
        let mut meta = metadata.to_vec();
        if !meta.iter().any(|(k, _)| *k == "model_config") {
            meta.push(("model_config", &desc));
        }
        let tmp = format!("{path}.tmp");
        safetensors::save(&tmp, &refs, &meta)?;
        std::fs::rename(&tmp, path)
    }

    /// Overwrite this model's weights from a safetensors file with the same parameter names.
    ///
    /// Refused (an `InvalidData` error) if the file records a different `model_config`, or holds
    /// model tensors this architecture doesn't have (say a `wpe` when loading into a RoPE model):
    /// a variant must never silently load another variant's weights. Tensors named `opt.*`
    /// (optimizer state in checkpoints) are ignored.
    ///
    /// Every tensor's full **shape** must match, not just its element count: a `[3C, C]` matrix
    /// saved transposed has the right number of values for a `[C, 3C]` parameter but would load
    /// scrambled. The whole file is validated before any weight is written, so on `Err` the model
    /// is unchanged. Errors name every missing, unexpected and mis-shaped tensor.
    pub fn load_weights(&self, path: &str) -> std::io::Result<()> {
        let st = safetensors::SafeTensors::load(path)?;
        self.load_weights_from(&st, path)
    }

    /// [`Gpt::load_weights`] from an already-parsed file (`source` names it in error messages).
    pub fn load_weights_from(
        &self,
        st: &safetensors::SafeTensors,
        source: &str,
    ) -> std::io::Result<()> {
        let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, m);
        if let Some(saved) = st.metadata.get("model_config")
            && *saved != self.cfg.describe()
        {
            return Err(bad(format!(
                "{source} holds a different model: {saved}, this model is {}",
                self.cfg.describe()
            )));
        }
        let params = self.parameters();
        let extra: Vec<&str> = st
            .tensors
            .keys()
            .filter(|k| !k.starts_with("opt.") && !params.iter().any(|(n, _)| n == *k))
            .map(String::as_str)
            .collect();
        let mut missing = Vec::new();
        let mut misshaped = Vec::new();
        for (name, t) in &params {
            match st.tensors.get(name) {
                None => missing.push(name.as_str()),
                Some((shape, _)) if shape.as_slice() != t.shape() => {
                    misshaped.push(format!("{name}: file {shape:?}, model {:?}", t.shape()));
                }
                // the parser already ties the value count to the shape; don't rely on it
                Some((shape, v)) if v.len() != t.numel() => {
                    misshaped.push(format!(
                        "{name}: {} values for shape {shape:?}, the model needs {}",
                        v.len(),
                        t.numel()
                    ));
                }
                Some(_) => {}
            }
        }
        if !extra.is_empty() || !missing.is_empty() || !misshaped.is_empty() {
            let mut problems = Vec::new();
            if !missing.is_empty() {
                problems.push(format!("missing tensors {missing:?}"));
            }
            if !extra.is_empty() {
                problems.push(format!("tensors this architecture does not use {extra:?}"));
            }
            if !misshaped.is_empty() {
                problems.push(format!("shape mismatches [{}]", misshaped.join("; ")));
            }
            let kind = if extra.is_empty() && misshaped.is_empty() {
                std::io::ErrorKind::NotFound
            } else {
                std::io::ErrorKind::InvalidData
            };
            return Err(std::io::Error::new(
                kind,
                format!("{source} does not fit this model: {}", problems.join(", ")),
            ));
        }
        // validated above: every name is present with the right shape and length
        for (name, t) in params {
            if let Some((_, v)) = st.tensors.get(&name) {
                t.update_data(|d| d.copy_from_slice(v));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::sample;

    /// The sampler before the O(V) top-k change: stable full sort, truncate to max(k, 1).
    fn sample_full_sort(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> usize {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(top_k.max(1));
        if temperature <= 0.0 {
            return idx[0];
        }
        let mx = logits[idx[0]];
        let w: Vec<f32> = idx
            .iter()
            .map(|&i| ((logits[i] - mx) / temperature).exp())
            .collect();
        let total: f32 = w.iter().sum();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let mut r = (*rng >> 11) as f32 / (1u64 << 53) as f32 * total;
        for (i, wi) in idx.iter().zip(&w) {
            r -= wi;
            if r <= 0.0 {
                return *i;
            }
        }
        idx[idx.len() - 1]
    }

    /// For every k >= 1 the selection-based sampler draws exactly what the full sort drew,
    /// including when logits tie (ties are ordered by index in both).
    #[test]
    fn select_nth_top_k_matches_full_sort() {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for case in 0..300 {
            let v = 1 + (next() % 70) as usize;
            // coarse values so many logits tie
            let logits: Vec<f32> = (0..v).map(|_| (next() % 9) as f32 * 0.5 - 2.0).collect();
            for k in [1, 2, 3, 5, v / 2 + 1, v, v + 4] {
                for temp in [0.0f32, 0.7, 1.0, 2.5] {
                    let seed = next() | 1;
                    let (mut r1, mut r2) = (seed, seed);
                    for _ in 0..4 {
                        assert_eq!(
                            sample(&logits, temp, k, &mut r1),
                            sample_full_sort(&logits, temp, k, &mut r2),
                            "case {case}, V {v}, k {k}, temperature {temp}"
                        );
                    }
                    assert_eq!(r1, r2);
                }
            }
            // top_k = 0 now means the whole vocabulary (it used to mean 1)
            let seed = next() | 1;
            let (mut r1, mut r2) = (seed, seed);
            assert_eq!(
                sample(&logits, 1.0, 0, &mut r1),
                sample_full_sort(&logits, 1.0, v, &mut r2)
            );
        }
    }
}
