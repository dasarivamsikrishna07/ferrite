//! Inference with a KV cache: no autograd, plain `Vec<f32>` buffers, one new token per decode step.
//!
//! Causal attention means position i only ever looks at positions ≤ i, so the keys and values of
//! earlier positions never change once computed. [`KvCache`] keeps them for every layer and
//! [`Gpt::forward_cached`] runs only the new positions through the network: a decode step costs
//! O(T) attention work and one row through every matmul, instead of re-running all T positions.
//!
//! Every [`Arch`](crate::gpt::Arch) option is supported. With RoPE the cache stores keys already
//! rotated to their absolute position (a key's rotation never changes either), and new queries are
//! rotated to theirs. With grouped-query attention it stores only the `n_kv_head` shared heads, so
//! the cache shrinks by n_head / n_kv_head: that memory saving is the reason GQA exists.
//!
//! The arithmetic is deliberately the same as the training path in `gpt.rs`, operation for
//! operation and in the same summation order (shared kernels from `ferrite_core::kernels`, dot
//! products accumulated from 0 over the inner dimension in order). In practice the cached logits are
//! bitwise identical to `Gpt::forward`; `tests/kv_cache.rs` checks them to 1e-5 relative.

use std::cell::Ref;

use ferrite_core::{Tensor, kernels};

use crate::layers::Linear;
use rayon::prelude::*;

use crate::gpt::{Block, Config, Gpt};
use crate::layers::{FeedForward, NormLayer};

mod batch;
pub use batch::BatchKvCache;

/// Work (multiply-adds) below which a decode-step loop runs on the calling thread. A decode step makes
/// ~5 parallel calls per layer, and each hand-off to the thread pool costs microseconds when the CPU
/// is idle but up to a scheduler time slice when it is busy, so only large loops (GPT-2's MLP and
/// output head, long-context attention) are worth splitting. Much higher than the training kernels'
/// threshold, which see whole batches.
const PAR_MACS: usize = 1 << 20;

/// Cached keys and values for every layer of one sequence.
///
/// Layer l's keys are `k[l]`, laid out `[len, KV·D]` (position-major; kv head g of position j is
/// `k[l][j*W + g*D .. j*W + (g+1)*D]` with W = KV·D), and likewise for values. KV = n_head unless
/// grouped-query attention is on. Capacity is the model's context length, allocated up front:
/// `2 · L · ctx · KV · D` floats (75 MB for GPT-2 small).
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    width: usize,
    ctx_len: usize,
}

impl KvCache {
    pub fn new(cfg: &Config) -> KvCache {
        let width = cfg.kv_heads() * cfg.head_dim();
        let cap = cfg.ctx_len * width;
        KvCache {
            k: (0..cfg.n_layer).map(|_| Vec::with_capacity(cap)).collect(),
            v: (0..cfg.n_layer).map(|_| Vec::with_capacity(cap)).collect(),
            len: 0,
            width,
            ctx_len: cfg.ctx_len,
        }
    }

    /// Number of positions cached (the position the next token will take).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Positions still free before the context window is full.
    pub fn remaining(&self) -> usize {
        self.ctx_len - self.len
    }

    /// Floats per position per layer for keys (and again for values): n_kv_head · head_dim.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Forget everything (keeps the allocation).
    pub fn clear(&mut self) {
        self.k.iter_mut().for_each(Vec::clear);
        self.v.iter_mut().for_each(Vec::clear);
        self.len = 0;
    }
}

/// out = x @ w (+ b) for x [m, k], w [k, n], b [n] or empty (no bias).
///
/// Same arithmetic as `Tensor::matmul` followed by `.add(b)`: each output starts at 0 and adds
/// x[i, kk] · w[kk, j] for kk = 0, 1, … in order. With 4 or more rows this is the shared kernel. A
/// decode step has one row, which that kernel would run on a single thread (it parallelises over
/// rows), so for few rows the output columns are split across threads instead.
fn linear(x: &[f32], m: usize, w: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), k * n);
    let mut out = if m >= 4 {
        kernels::matmul(x, w, 1, m, k, n, false)
    } else {
        let mut out = vec![0.0f32; m * n];
        const COLS: usize = 64;
        for (xr, out_row) in x.chunks(k).zip(out.chunks_mut(n)) {
            let cols = |(blk, o): (usize, &mut [f32])| {
                let j0 = blk * COLS;
                for (kk, &a) in xr.iter().enumerate() {
                    let w_row = &w[kk * n + j0..kk * n + j0 + o.len()];
                    for (oj, &wv) in o.iter_mut().zip(w_row) {
                        *oj += a * wv;
                    }
                }
            };
            if k * n >= PAR_MACS {
                out_row.par_chunks_mut(COLS).enumerate().for_each(cols);
            } else {
                out_row.chunks_mut(COLS).enumerate().for_each(cols);
            }
        }
        out
    };
    if !b.is_empty() {
        for row in out.chunks_mut(n) {
            for (o, &bv) in row.iter_mut().zip(b) {
                *o += bv;
            }
        }
    }
    out
}

/// A bias's values, or an empty slice holder when the layer has none.
fn bias(b: &Option<Tensor>) -> Option<Ref<'_, Vec<f32>>> {
    b.as_ref().map(Tensor::data)
}

/// out = `layer`(x) for x [m, in], with the same arithmetic as [`Linear::forward`]: the base
/// `x @ w + b`, then for every unmerged LoRA adapter `scaling · (x @ a) @ b` added to its columns
/// (no dropout: inference). The batched cache (`kv_cache::batch`) goes through here too.
fn linear_layer(layer: &Linear, x: &[f32], m: usize) -> Vec<f32> {
    let b = bias(&layer.b);
    let (k, n) = (layer.in_features(), layer.out_features());
    let mut out = linear(x, m, &layer.w.data(), slice(&b), k, n);
    for ad in layer.lora.iter().filter(|a| !a.is_merged()) {
        let (r, w) = (ad.rank(), ad.width());
        let h = linear(x, m, &ad.a.data(), &[], k, r);
        let d = linear(&h, m, &ad.b.data(), &[], r, w);
        for (row, drow) in out.chunks_mut(n).zip(d.chunks(w)) {
            for (o, &dv) in row[ad.offset..ad.offset + w].iter_mut().zip(drow) {
                *o += dv * ad.scaling;
            }
        }
    }
    out
}

fn slice<'a>(b: &'a Option<Ref<'_, Vec<f32>>>) -> &'a [f32] {
    b.as_deref().map_or(&[], Vec::as_slice)
}

/// Rotate every `d`-long head of each row of `buf` (rows of `width` floats, row i at position
/// pos0 + i) with the RoPE tables for those positions.
fn rope_rows(buf: &mut [f32], width: usize, d: usize, cos: &[f32], sin: &[f32]) {
    let half = d / 2;
    for (i, row) in buf.chunks_mut(width).enumerate() {
        let (c, s) = (
            &cos[i * half..(i + 1) * half],
            &sin[i * half..(i + 1) * half],
        );
        for head in row.chunks_mut(d) {
            kernels::rope_rotate(head, c, s, false);
        }
    }
}

impl Gpt {
    /// Run `ids` (the next positions of one sequence) through the model, reading and extending
    /// `cache`. Returns logits `[ids.len(), V]` for the new positions only.
    ///
    /// The first call with a whole prompt is the *prefill*; later calls with one token each are
    /// *decode* steps. Panics if the sequence would exceed the context length: GPT-2 has no
    /// position embedding past `ctx_len - 1` (and RoPE models are trained only up to it).
    pub fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        self.run_cached(ids, cache, false)
    }

    /// Like [`Gpt::forward_cached`] but only the last position's logits `[V]`: skips the output
    /// head for the other positions (the head is the single largest matmul in GPT-2).
    pub fn next_logits(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        self.run_cached(ids, cache, true)
    }

    /// Token embedding (+ learned position embedding) of `ids` at positions `pos0 ..`, into
    /// `out` [ids.len(), C].
    fn embed_rows(&self, ids: &[usize], pos0: usize, out: &mut [f32]) {
        let c = self.cfg.n_embd;
        let wte = self.wte.weight.data();
        let wpe = self.wpe.as_ref().map(|e| e.weight.data());
        for (i, (&id, row)) in ids.iter().zip(out.chunks_mut(c)).enumerate() {
            assert!(id < self.cfg.vocab_size, "token id {id} outside vocab");
            let te = &wte[id * c..(id + 1) * c];
            match &wpe {
                Some(wpe) => {
                    let pe = &wpe[(pos0 + i) * c..(pos0 + i + 1) * c];
                    for j in 0..c {
                        row[j] = te[j] + pe[j];
                    }
                }
                None => row.copy_from_slice(te),
            }
        }
    }

    /// `norm` applied to every C-long row of `x`, into `out`.
    fn norm_rows(norm: &NormLayer, x: &[f32], out: &mut [f32]) {
        match norm {
            NormLayer::LayerNorm(n) => {
                kernels::layernorm_rows(x, &n.w.data(), &n.b.data(), n.eps, out);
            }
            NormLayer::RmsNorm(n) => {
                kernels::rmsnorm_rows(x, &n.w.data(), n.eps, out);
            }
        }
    }

    fn run_cached(&self, ids: &[usize], cache: &mut KvCache, last_only: bool) -> Vec<f32> {
        let cfg = self.cfg;
        let (c, m, pos0) = (cfg.n_embd, ids.len(), cache.len);
        assert!(m > 0, "forward_cached needs at least one token");
        assert!(
            cache.width == cfg.kv_heads() * cfg.head_dim() && cache.k.len() == cfg.n_layer,
            "cache was made for a different model"
        );
        assert!(
            pos0 + m <= cfg.ctx_len,
            "sequence length {} exceeds context {}",
            pos0 + m,
            cfg.ctx_len
        );

        // token embedding (+ position embedding)
        let mut x = vec![0.0f32; m * c];
        self.embed_rows(ids, pos0, &mut x);

        let mut h = vec![0.0f32; m * c];
        for (l, blk) in self.blocks.iter().enumerate() {
            Self::norm_rows(&blk.ln1, &x, &mut h);
            let a = self.attention_cached(blk, &h, m, &mut cache.k[l], &mut cache.v[l]);
            x.iter_mut().zip(&a).for_each(|(xi, ai)| *xi += ai);

            Self::norm_rows(&blk.ln2, &x, &mut h);
            let f = Self::mlp_cached(blk, &h, m);
            x.iter_mut().zip(&f).for_each(|(xi, fi)| *xi += fi);
        }
        cache.len += m;

        let rows = if last_only { &x[(m - 1) * c..] } else { &x[..] };
        let mut hf = vec![0.0f32; rows.len()];
        Self::norm_rows(&self.lnf, rows, &mut hf);
        self.lm_head(&hf)
    }

    /// The MLP on `m` normalised rows `h` [m, C].
    fn mlp_cached(blk: &Block, h: &[f32], m: usize) -> Vec<f32> {
        match &blk.mlp {
            FeedForward::Gelu(mlp) => {
                let mut f = linear_layer(&mlp.fc, h, m);
                f.iter_mut().for_each(|v| *v = kernels::gelu(*v));
                linear_layer(&mlp.proj, &f, m)
            }
            FeedForward::SwiGlu(mlp) => {
                let mut f = linear_layer(&mlp.gate, h, m);
                let u = linear_layer(&mlp.up, h, m);
                f.iter_mut()
                    .zip(&u)
                    .for_each(|(g, &uv)| *g = kernels::silu(*g) * uv);
                linear_layer(&mlp.proj, &f, m)
            }
        }
    }

    /// Tied output head: logits[r, v] = Σ_c x[r, c] · wte[v, c], summed over c in order, which is
    /// what `x.matmul(wteᵀ)` computes.
    ///
    /// No transposed copy of wte is made: its rows are contiguous. One dot product at a time is a
    /// serial chain of dependent adds (latency-bound; the head is GPT-2's largest matmul, 50257 ×
    /// 768), so R rows advance together as R independent chains. Each output still sums over c in
    /// order. Measured 1.8× faster than one row at a time, single-threaded, on GPT-2's head.
    fn lm_head(&self, x: &[f32]) -> Vec<f32> {
        const R: usize = 8;
        const PER_TASK: usize = 128 * R; // vocab rows per parallel task
        let (c, vocab) = (self.cfg.n_embd, self.cfg.vocab_size);
        let wte = self.wte.weight.data();
        let wte: &[f32] = &wte;
        let rows = x.len() / c;
        let mut out = vec![0.0f32; rows * vocab];
        let task = |xr: &[f32], v0: usize, o: &mut [f32]| {
            for (b, ob) in o.chunks_mut(R).enumerate() {
                let first = v0 + b * R;
                let w = &wte[first * c..(first + ob.len()) * c];
                if ob.len() == R {
                    let wr: [&[f32]; R] = std::array::from_fn(|r| &w[r * c..(r + 1) * c]);
                    let mut s = [0.0f32; R];
                    for (cc, &a) in xr.iter().enumerate() {
                        for (sr, row) in s.iter_mut().zip(&wr) {
                            *sr += a * row[cc];
                        }
                    }
                    ob.copy_from_slice(&s);
                } else {
                    for (o, wr) in ob.iter_mut().zip(w.chunks(c)) {
                        let mut s = 0.0f32;
                        for (&a, &wv) in xr.iter().zip(wr) {
                            s += a * wv;
                        }
                        *o = s;
                    }
                }
            }
        };
        for (xr, orow) in x.chunks(c).zip(out.chunks_mut(vocab)) {
            if vocab * c >= PAR_MACS {
                orow.par_chunks_mut(PER_TASK)
                    .enumerate()
                    .for_each(|(i, o)| task(xr, i * PER_TASK, o));
            } else {
                task(xr, 0, orow);
            }
        }
        out
    }

    /// Causal self-attention for `m` new positions on normalised input `h` [m, C]: appends their
    /// keys and values to the layer's cache (rotated, under RoPE), attends each new query to every
    /// cached position up to and including its own, and applies the output projection.
    fn attention_cached(
        &self,
        blk: &Block,
        h: &[f32],
        m: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
    ) -> Vec<f32> {
        let qkv = linear_layer(&blk.attn.qkv, h, m);
        let y = self.attend(blk, &qkv, m, k_cache, v_cache);
        linear_layer(&blk.attn.proj, &y, m)
    }

    /// The middle of [`Gpt::attention_cached`]: from the qkv projection [m, qkv_width] of `m` new
    /// positions of one sequence to the attention output y [m, C] before the output projection,
    /// appending the new keys and values to that sequence's layer cache.
    fn attend(
        &self,
        blk: &Block,
        qkv: &[f32],
        m: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
    ) -> Vec<f32> {
        let cfg = self.cfg;
        let (c, nh, kvh, d) = (cfg.n_embd, cfg.n_head, cfg.kv_heads(), cfg.head_dim());
        let (kw, qkv_w) = (kvh * d, cfg.qkv_width());
        let group = nh / kvh; // query heads per kv head
        let pos0 = k_cache.len() / kw;
        // columns 0:C are q, then kv·D of k, then kv·D of v (see reference/GOLDEN_FORMAT.md)
        let mut q = Vec::with_capacity(m * c);
        let mut k_new = Vec::with_capacity(m * kw);
        for row in qkv.chunks(qkv_w) {
            q.extend_from_slice(&row[..c]);
            k_new.extend_from_slice(&row[c..c + kw]);
            v_cache.extend_from_slice(&row[c + kw..]);
        }
        if let Some(base) = blk.attn.rope_base {
            let (cos, sin) = kernels::rope_tables(pos0, m, d, base);
            rope_rows(&mut q, c, d, &cos, &sin);
            rope_rows(&mut k_new, kw, d, &cos, &sin);
        }
        k_cache.extend_from_slice(&k_new);
        let (kc, vc): (&[f32], &[f32]) = (k_cache, v_cache);
        let scale = 1.0 / (d as f32).sqrt();

        // y [m, H, D] = [m, C]; one (position, head) pair per D-long chunk
        let mut y = vec![0.0f32; m * c];
        let head = |(idx, yo): (usize, &mut [f32])| {
            let (i, hh) = (idx / nh, idx % nh);
            let g = hh / group; // the kv head this query head reads
            let q = &q[i * c + hh * d..i * c + (hh + 1) * d];
            let n_keys = pos0 + i + 1; // causal: keys 0..=own position
            let mut p: Vec<f32> = (0..n_keys)
                .map(|j| {
                    let kj = &kc[j * kw + g * d..j * kw + (g + 1) * d];
                    let mut s = 0.0f32;
                    for (a, b) in q.iter().zip(kj) {
                        s += a * b;
                    }
                    s
                })
                .collect();
            kernels::softmax_scaled(&mut p, scale);
            for (j, &pj) in p.iter().enumerate() {
                let vj = &vc[j * kw + g * d..j * kw + (g + 1) * d];
                for (o, &vv) in yo.iter_mut().zip(vj) {
                    *o += pj * vv;
                }
            }
        };
        if m * (pos0 + m) * c >= PAR_MACS {
            y.par_chunks_mut(d).enumerate().for_each(head);
        } else {
            y.chunks_mut(d).enumerate().for_each(head);
        }
        y
    }
}
