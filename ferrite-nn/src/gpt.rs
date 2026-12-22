//! GPT-2: token + learned position embeddings, pre-LayerNorm blocks of causal self-attention and a
//! GELU MLP on a residual stream, a final LayerNorm, and an output head tied to the token embedding.
//!
//! Weights use the "x @ W" orientation ([in, out]), the same as GPT-2's original Conv1D layers, so
//! real GPT-2 checkpoints load without transposes.

use ferrite_core::{Tensor, safetensors};

use crate::kv_cache::KvCache;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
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
        }
    }

    /// Parameter count, computed from the shapes (equals `Gpt::num_params`).
    pub fn num_params(&self) -> usize {
        let (v, t, c, l) = (self.vocab_size, self.ctx_len, self.n_embd, self.n_layer);
        let per_block = 2 * c            // ln1
            + c * 3 * c + 3 * c          // qkv
            + c * c + c                  // attn proj
            + 2 * c                      // ln2
            + c * 4 * c + 4 * c          // mlp fc
            + 4 * c * c + c; // mlp proj
        v * c + t * c + l * per_block + 2 * c
    }
}

pub struct Block {
    pub ln1_w: Tensor,
    pub ln1_b: Tensor,
    pub qkv_w: Tensor,
    pub qkv_b: Tensor,
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub ln2_w: Tensor,
    pub ln2_b: Tensor,
    pub fc_w: Tensor,
    pub fc_b: Tensor,
    pub fcproj_w: Tensor,
    pub fcproj_b: Tensor,
}

pub struct Gpt {
    pub cfg: Config,
    pub wte: Tensor,
    pub wpe: Tensor,
    pub blocks: Vec<Block>,
    pub lnf_w: Tensor,
    pub lnf_b: Tensor,
}

pub(crate) const LN_EPS: f32 = 1e-5;

/// Sample an index from logits: keep the top-k, apply temperature, softmax, draw.
fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> usize {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(top_k.max(1));
    if temperature <= 0.0 {
        return idx[0]; // greedy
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

impl Gpt {
    /// GPT-2 initialisation: N(0, 0.02) weights, zero biases, LayerNorm at identity, and the two
    /// projections that write into the residual stream scaled by 1/√(2·n_layer) so the stream's
    /// variance doesn't grow with depth.
    pub fn new(cfg: Config, seed: u64) -> Gpt {
        assert_eq!(cfg.n_embd % cfg.n_head, 0, "n_embd must divide by n_head");
        let c = cfg.n_embd;
        let resid_std = 0.02 / ((2 * cfg.n_layer) as f32).sqrt();
        let mut s = seed;
        let mut rand = |shape: &[usize], std: f32| {
            s += 1;
            Tensor::randn(shape, std, s).requires_grad()
        };
        let zeros = |n: usize| Tensor::zeros(&[n]).requires_grad();
        let ones = |n: usize| Tensor::ones(&[n]).requires_grad();
        let wte = rand(&[cfg.vocab_size, c], 0.02);
        let wpe = rand(&[cfg.ctx_len, c], 0.01);
        let blocks = (0..cfg.n_layer)
            .map(|_| Block {
                ln1_w: ones(c),
                ln1_b: zeros(c),
                qkv_w: rand(&[c, 3 * c], 0.02),
                qkv_b: zeros(3 * c),
                proj_w: rand(&[c, c], resid_std),
                proj_b: zeros(c),
                ln2_w: ones(c),
                ln2_b: zeros(c),
                fc_w: rand(&[c, 4 * c], 0.02),
                fc_b: zeros(4 * c),
                fcproj_w: rand(&[4 * c, c], resid_std),
                fcproj_b: zeros(c),
            })
            .collect();
        Gpt {
            cfg,
            wte,
            wpe,
            blocks,
            lnf_w: ones(c),
            lnf_b: zeros(c),
        }
    }

    /// Named parameters in a stable order (also the checkpoint names).
    pub fn parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("wte".to_string(), self.wte.clone()),
            ("wpe".to_string(), self.wpe.clone()),
        ];
        for (i, b) in self.blocks.iter().enumerate() {
            for (n, t) in [
                ("ln1.w", &b.ln1_w),
                ("ln1.b", &b.ln1_b),
                ("attn.qkv.w", &b.qkv_w),
                ("attn.qkv.b", &b.qkv_b),
                ("attn.proj.w", &b.proj_w),
                ("attn.proj.b", &b.proj_b),
                ("ln2.w", &b.ln2_w),
                ("ln2.b", &b.ln2_b),
                ("mlp.fc.w", &b.fc_w),
                ("mlp.fc.b", &b.fc_b),
                ("mlp.proj.w", &b.fcproj_w),
                ("mlp.proj.b", &b.fcproj_b),
            ] {
                p.push((format!("h{i}.{n}"), t.clone()));
            }
        }
        p.push(("lnf.w".to_string(), self.lnf_w.clone()));
        p.push(("lnf.b".to_string(), self.lnf_b.clone()));
        p
    }

    pub fn num_params(&self) -> usize {
        self.parameters().iter().map(|(_, t)| t.numel()).sum()
    }

    /// Logits [B·T, V] for token ids laid out as [B, T].
    pub fn forward(&self, ids: &[usize], b: usize, t: usize) -> Tensor {
        assert!(
            t <= self.cfg.ctx_len,
            "sequence length {t} exceeds context {}",
            self.cfg.ctx_len
        );
        let c = self.cfg.n_embd;
        // token embedding [B,T,C] + position embedding [T,C] (broadcast over B)
        let mut x = self
            .wte
            .embedding(ids, &[b, t])
            .add(&self.wpe.narrow(0, 0, t));
        for blk in &self.blocks {
            x = x.add(&self.attention(blk, &x.layernorm(&blk.ln1_w, &blk.ln1_b, LN_EPS), b, t));
            let h = x.layernorm(&blk.ln2_w, &blk.ln2_b, LN_EPS);
            let h = h
                .matmul(&blk.fc_w)
                .add(&blk.fc_b)
                .gelu()
                .matmul(&blk.fcproj_w)
                .add(&blk.fcproj_b);
            x = x.add(&h);
        }
        let x = x
            .layernorm(&self.lnf_w, &self.lnf_b, LN_EPS)
            .reshape(&[b * t, c]);
        // tied output head: logits = x · wteᵀ
        x.matmul(&self.wte.transpose(0, 1))
    }

    /// Multi-head causal self-attention on an already-normalised input x [B, T, C].
    fn attention(&self, blk: &Block, x: &Tensor, b: usize, t: usize) -> Tensor {
        let (c, h) = (self.cfg.n_embd, self.cfg.n_head);
        let d = c / h;
        // one matmul makes q, k and v: [B,T,3C] -> [B,T,3,H,D] -> [3,B,H,T,D]
        let qkv = x
            .matmul(&blk.qkv_w)
            .add(&blk.qkv_b)
            .reshape(&[b, t, 3, h, d])
            .permute(&[2, 0, 3, 1, 4]);
        let part = |i: usize| qkv.narrow(0, i, 1).reshape(&[b, h, t, d]);
        let (q, k, v) = (part(0), part(1), part(2));
        // scores [B,H,T,T]; scale 1/√D keeps their variance ~1 so softmax isn't saturated
        let att = q
            .matmul(&k.transpose(2, 3))
            .causal_softmax(1.0 / (d as f32).sqrt());
        let y = att.matmul(&v).permute(&[0, 2, 1, 3]).reshape(&[b, t, c]);
        y.matmul(&blk.proj_w).add(&blk.proj_b)
    }

    /// Mean next-token cross-entropy for inputs/targets laid out as [B, T].
    pub fn loss(&self, ids: &[usize], targets: &[usize], b: usize, t: usize) -> Tensor {
        self.forward(ids, b, t).cross_entropy(targets)
    }

    /// Sample `n` new tokens after `prompt` (temperature + top-k; `temperature <= 0` is greedy).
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

    pub fn save(&self, path: &str, metadata: &[(&str, &str)]) -> std::io::Result<()> {
        let params = self.parameters();
        let refs: Vec<(&str, &Tensor)> = params.iter().map(|(n, t)| (n.as_str(), t)).collect();
        safetensors::save(path, &refs, metadata)
    }

    /// Overwrite this model's weights from a safetensors file with the same parameter names.
    pub fn load_weights(&self, path: &str) -> std::io::Result<()> {
        let st = safetensors::SafeTensors::load(path)?;
        for (name, t) in self.parameters() {
            let v = st.values(&name).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("missing tensor {name}"),
                )
            })?;
            assert_eq!(v.len(), t.numel(), "{name}: size mismatch");
            t.update_data(|d| d.copy_from_slice(v));
        }
        Ok(())
    }
}
