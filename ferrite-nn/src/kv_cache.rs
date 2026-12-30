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
//! operation and in the same summation order (shared kernels from `ferrite_core::kernels`; the
//! hand-written loops use its `dot` / `axpy` / `dot_rows`, which apply the matmul kernels' exact
//! multiply-add, fused or not, accumulated from 0 over the inner dimension in order). The cached
//! logits are bitwise identical to `Gpt::forward`, which `tests/kv_cache.rs` checks.

use std::cell::Ref;

use ferrite_core::{Tensor, kernels};

use crate::layers::Linear;
use rayon::prelude::*;

use crate::gpt::{Config, Gpt, Mlp};
use crate::layers::{FeedForward, NormLayer};

mod batch;
pub use batch::BatchKvCache;
pub(crate) use batch::run_batch;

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

    /// Roll back to the first `len` positions: forget every later key and value (keeps the
    /// allocation). A `len` at or past [`KvCache::len`] changes nothing.
    ///
    /// Cached entries depend only on the tokens at and before their own position (causal
    /// attention; RoPE keys are rotated to their absolute position), so the kept prefix is
    /// exactly what a cache that had only ever seen those tokens would hold. Speculative decoding
    /// ([`crate::speculative`]) uses this to drop rejected draft tokens.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        let keep = len * self.width;
        self.k.iter_mut().for_each(|k| k.truncate(keep));
        self.v.iter_mut().for_each(|v| v.truncate(keep));
        self.len = len;
    }
}

/// Rows up to which [`linear`] streams the weights once through a column-split loop instead of
/// calling the GEMM: a speculative-decoding verification pass has `k + 1` (typically 2 to 9).
const SMALL_ROWS: usize = 16;

/// out = x @ w (+ b) for x [m, k], w [k, n], b [n] or empty (no bias).
///
/// Same arithmetic as `Tensor::matmul` followed by `.add(b)`: each output starts at 0 and adds
/// x[i, kk] · w[kk, j] for kk = 0, 1, … in order. With more than [`SMALL_ROWS`] rows this is the
/// shared kernel. A decode step has one row and a verification pass a few, which that kernel would
/// run with few tasks after re-packing the whole weight matrix, so for few rows the output columns
/// are split across threads instead, each column block reading its weights once for all rows.
fn linear(x: &[f32], m: usize, w: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), k * n);
    const COLS: usize = 64;
    let mut out = if m > SMALL_ROWS {
        kernels::matmul(x, w, 1, m, k, n, false)
    } else if m > 1 {
        // a few rows (a speculative verification pass, a short prompt): split the columns
        // across threads and run every row through each column block while its weights are in
        // cache, so the weights are read from memory once, not once per row (the GEMM would
        // also re-pack them on every call). Same per-element arithmetic as the one-row path.
        let mut blocks = vec![0.0f32; m * n]; // block b (columns j0 ..) holds its m rows
        let block = |(blk, ob): (usize, &mut [f32])| {
            let j0 = blk * COLS;
            let width = ob.len() / m;
            for kk in 0..k {
                let w_row = &w[kk * n + j0..kk * n + j0 + width];
                for (i, o) in ob.chunks_mut(width).enumerate() {
                    kernels::axpy(o, x[i * k + kk], w_row);
                }
            }
        };
        if k * n >= PAR_MACS {
            blocks.par_chunks_mut(m * COLS).enumerate().for_each(block);
        } else {
            blocks.chunks_mut(m * COLS).enumerate().for_each(block);
        }
        let mut out = vec![0.0f32; m * n];
        for (blk, ob) in blocks.chunks(m * COLS).enumerate() {
            let (j0, width) = (blk * COLS, ob.len() / m);
            for (i, src) in ob.chunks(width).enumerate() {
                out[i * n + j0..i * n + j0 + width].copy_from_slice(src);
            }
        }
        out
    } else {
        let mut out = vec![0.0f32; m * n];
        for (xr, out_row) in x.chunks(k).zip(out.chunks_mut(n)) {
            let cols = |(blk, o): (usize, &mut [f32])| {
                let j0 = blk * COLS;
                for (kk, &a) in xr.iter().enumerate() {
                    let w_row = &w[kk * n + j0..kk * n + j0 + o.len()];
                    kernels::axpy(o, a, w_row);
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

/// Which normalisation of the model.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NormAt {
    /// Block l's pre-attention norm.
    Ln1(usize),
    /// Block l's pre-MLP norm.
    Ln2(usize),
    /// The final norm before the output head.
    Final,
}

/// Which linear layer of a block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Proj {
    /// The fused q|k|v projection.
    Qkv,
    /// The attention output projection.
    AttnOut,
    /// GELU MLP: the first matrix.
    Fc,
    /// SwiGLU: the gate matrix.
    Gate,
    /// SwiGLU: the up matrix.
    Up,
    /// The MLP's output projection (both MLP kinds).
    Down,
}

/// The weights the cached forward reads, position-wise: the f32 [`Gpt`] or a quantized model
/// ([`crate::quant::QuantGpt`]). Everything else (attention over the cache, RoPE, residuals,
/// activations) is shared code, so two implementations whose weight products give the same bits
/// give the same logits.
pub(crate) trait CachedWeights {
    fn config(&self) -> &Config;
    /// Token embedding (+ learned position embedding) of `ids` at positions `pos0 ..`, into `out`
    /// `[ids.len(), C]`. Panics on an id outside the vocabulary.
    fn embed_rows(&self, ids: &[usize], pos0: usize, out: &mut [f32]);
    /// The norm `at` applied to every C-long row of `x`, into `out`.
    fn norm_rows(&self, at: NormAt, x: &[f32], out: &mut [f32]);
    /// Block `layer`'s linear layer `proj` on `m` rows `x`, bias included.
    fn linear(&self, layer: usize, proj: Proj, x: &[f32], m: usize) -> Vec<f32>;
    /// Block `layer`'s MLP kind.
    fn mlp_kind(&self, layer: usize) -> Mlp;
    /// Block `layer`'s RoPE base (`None`: no RoPE).
    fn rope_base(&self, layer: usize) -> Option<f32>;
    /// The tied output head on normalised rows `x` `[r, C]`: logits `[r, V]`.
    fn lm_head(&self, x: &[f32]) -> Vec<f32>;
}

/// A model the KV-cache generation path ([`crate::generation`]) can run: the f32 [`Gpt`] or a
/// weight-quantized [`QuantGpt`](crate::quant::QuantGpt). The methods are those of [`Gpt`] with
/// the same names; see [`Gpt::forward_cached`] and [`Gpt::batch_forward_cached`] for the panics.
pub trait Decoder {
    /// The model's shape.
    fn config(&self) -> &Config;
    /// Logits `[ids.len(), V]` for the next positions of one sequence, extending `cache`.
    fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32>;
    /// The last position's logits `[V]` only.
    fn next_logits(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32>;
    /// Several rows of a batched cache in one pass; per input, logits `[ids.len(), V]`.
    fn batch_forward_cached(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>>;
    /// Per input, the last position's logits `[V]`.
    fn batch_next_logits(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>>;
}

impl Decoder for Gpt {
    fn config(&self) -> &Config {
        &self.cfg
    }
    fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        Gpt::forward_cached(self, ids, cache)
    }
    fn next_logits(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        Gpt::next_logits(self, ids, cache)
    }
    fn batch_forward_cached(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        Gpt::batch_forward_cached(self, inputs, cache)
    }
    fn batch_next_logits(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        Gpt::batch_next_logits(self, inputs, cache)
    }
}

impl CachedWeights for Gpt {
    fn config(&self) -> &Config {
        &self.cfg
    }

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

    fn norm_rows(&self, at: NormAt, x: &[f32], out: &mut [f32]) {
        let norm = match at {
            NormAt::Ln1(l) => &self.blocks[l].ln1,
            NormAt::Ln2(l) => &self.blocks[l].ln2,
            NormAt::Final => &self.lnf,
        };
        match norm {
            NormLayer::LayerNorm(n) => {
                kernels::layernorm_rows(x, &n.w.data(), &n.b.data(), n.eps, out);
            }
            NormLayer::RmsNorm(n) => {
                kernels::rmsnorm_rows(x, &n.w.data(), n.eps, out);
            }
        }
    }

    fn linear(&self, layer: usize, proj: Proj, x: &[f32], m: usize) -> Vec<f32> {
        let blk = &self.blocks[layer];
        let lin = match (proj, &blk.mlp) {
            (Proj::Qkv, _) => &blk.attn.qkv,
            (Proj::AttnOut, _) => &blk.attn.proj,
            (Proj::Fc, FeedForward::Gelu(mlp)) => &mlp.fc,
            (Proj::Down, FeedForward::Gelu(mlp)) => &mlp.proj,
            (Proj::Gate, FeedForward::SwiGlu(mlp)) => &mlp.gate,
            (Proj::Up, FeedForward::SwiGlu(mlp)) => &mlp.up,
            (Proj::Down, FeedForward::SwiGlu(mlp)) => &mlp.proj,
            (p, _) => unreachable!("{p:?} is not a layer of this block's MLP"),
        };
        linear_layer(lin, x, m)
    }

    fn mlp_kind(&self, layer: usize) -> Mlp {
        match self.blocks[layer].mlp {
            FeedForward::Gelu(_) => Mlp::Gelu,
            FeedForward::SwiGlu(_) => Mlp::SwiGlu,
        }
    }

    fn rope_base(&self, layer: usize) -> Option<f32> {
        self.blocks[layer].attn.rope_base
    }

    /// Tied output head: logits[r, v] = Σ_c x[r, c] · wte[v, c], summed over c in order, which is
    /// what `x.matmul(wteᵀ)` computes.
    ///
    /// No transposed copy of wte is made: its rows are contiguous. `kernels::dot_rows` advances
    /// several rows together as independent chains (one dot product is latency-bound; the head is
    /// GPT-2's largest matmul, 50257 × 768); each output still sums over c in order with the
    /// matmul kernels' multiply-add.
    fn lm_head(&self, x: &[f32]) -> Vec<f32> {
        let wte = self.wte.weight.data();
        lm_head_f32(&wte, self.cfg.n_embd, self.cfg.vocab_size, x)
    }
}

/// The f32 tied output head (see [`CachedWeights::lm_head`] for [`Gpt`]): `wte` is `[V, C]`.
///
/// One row (a decode step) splits the vocabulary across threads. Several rows (a speculative
/// verification pass, a prefill's full logits) go block by block over the vocabulary, every row
/// through a block while its `wte` rows are in cache, so the table is read from memory once
/// rather than once per row. Each logit is the same `dot_rows` either way.
pub(crate) fn lm_head_f32(wte: &[f32], c: usize, vocab: usize, x: &[f32]) -> Vec<f32> {
    const PER_TASK: usize = 1024; // vocab rows per parallel task (one input row)
    const PER_BLOCK: usize = 256; // vocab rows per block (several input rows)
    let rows = x.len() / c;
    let mut out = vec![0.0f32; rows * vocab];
    let par = vocab * c >= PAR_MACS;
    if rows > 1 {
        // groups of up to SMALL_ROWS input rows (bounding the scratch buffer); in a group,
        // block b (vocab rows v0 ..) holds its logits for every row of the group, row-major
        let mut blocks = vec![0.0f32; rows.min(SMALL_ROWS) * vocab];
        for (xg, og) in x
            .chunks(SMALL_ROWS * c)
            .zip(out.chunks_mut(SMALL_ROWS * vocab))
        {
            let g = xg.len() / c;
            let blocks = &mut blocks[..g * vocab];
            let block = |(b, ob): (usize, &mut [f32])| {
                let v0 = b * PER_BLOCK;
                let width = ob.len() / g;
                let table = &wte[v0 * c..(v0 + width) * c];
                for (xr, o) in xg.chunks(c).zip(ob.chunks_mut(width)) {
                    kernels::dot_rows(xr, table, o);
                }
            };
            if par {
                blocks
                    .par_chunks_mut(g * PER_BLOCK)
                    .enumerate()
                    .for_each(block);
            } else {
                blocks.chunks_mut(g * PER_BLOCK).enumerate().for_each(block);
            }
            for (b, ob) in blocks.chunks(g * PER_BLOCK).enumerate() {
                let (v0, width) = (b * PER_BLOCK, ob.len() / g);
                for (r, src) in ob.chunks(width).enumerate() {
                    og[r * vocab + v0..r * vocab + v0 + width].copy_from_slice(src);
                }
            }
        }
        return out;
    }
    let task = |xr: &[f32], v0: usize, o: &mut [f32]| {
        kernels::dot_rows(xr, &wte[v0 * c..(v0 + o.len()) * c], o);
    };
    for (xr, orow) in x.chunks(c).zip(out.chunks_mut(vocab)) {
        if par {
            orow.par_chunks_mut(PER_TASK)
                .enumerate()
                .for_each(|(i, o)| task(xr, i * PER_TASK, o));
        } else {
            task(xr, 0, orow);
        }
    }
    out
}

impl Gpt {
    /// Run `ids` (the next positions of one sequence) through the model, reading and extending
    /// `cache`. Returns logits `[ids.len(), V]` for the new positions only.
    ///
    /// The first call with a whole prompt is the *prefill*; later calls with one token each are
    /// *decode* steps. Panics if the sequence would exceed the context length: GPT-2 has no
    /// position embedding past `ctx_len - 1` (and RoPE models are trained only up to it).
    pub fn forward_cached(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        run_cached(self, ids, cache, false)
    }

    /// Like [`Gpt::forward_cached`] but only the last position's logits `[V]`: skips the output
    /// head for the other positions (the head is the single largest matmul in GPT-2).
    pub fn next_logits(&self, ids: &[usize], cache: &mut KvCache) -> Vec<f32> {
        run_cached(self, ids, cache, true)
    }
}

/// The cached forward of one sequence on any [`CachedWeights`].
pub(crate) fn run_cached<W: CachedWeights + ?Sized>(
    w: &W,
    ids: &[usize],
    cache: &mut KvCache,
    last_only: bool,
) -> Vec<f32> {
    let cfg = *w.config();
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
    w.embed_rows(ids, pos0, &mut x);

    let mut h = vec![0.0f32; m * c];
    for l in 0..cfg.n_layer {
        w.norm_rows(NormAt::Ln1(l), &x, &mut h);
        let qkv = w.linear(l, Proj::Qkv, &h, m);
        let y = attend(
            &cfg,
            w.rope_base(l),
            &qkv,
            m,
            &mut cache.k[l],
            &mut cache.v[l],
        );
        let a = w.linear(l, Proj::AttnOut, &y, m);
        x.iter_mut().zip(&a).for_each(|(xi, ai)| *xi += ai);

        w.norm_rows(NormAt::Ln2(l), &x, &mut h);
        let f = mlp_cached(w, l, &h, m);
        x.iter_mut().zip(&f).for_each(|(xi, fi)| *xi += fi);
    }
    cache.len += m;

    let rows = if last_only { &x[(m - 1) * c..] } else { &x[..] };
    let mut hf = vec![0.0f32; rows.len()];
    w.norm_rows(NormAt::Final, rows, &mut hf);
    w.lm_head(&hf)
}

/// Block `l`'s MLP on `m` normalised rows `h` [m, C].
pub(crate) fn mlp_cached<W: CachedWeights + ?Sized>(
    w: &W,
    l: usize,
    h: &[f32],
    m: usize,
) -> Vec<f32> {
    match w.mlp_kind(l) {
        Mlp::Gelu => {
            let mut f = w.linear(l, Proj::Fc, h, m);
            f.iter_mut().for_each(|v| *v = kernels::gelu(*v));
            w.linear(l, Proj::Down, &f, m)
        }
        Mlp::SwiGlu => {
            let mut f = w.linear(l, Proj::Gate, h, m);
            let u = w.linear(l, Proj::Up, h, m);
            f.iter_mut()
                .zip(&u)
                .for_each(|(g, &uv)| *g = kernels::silu(*g) * uv);
            w.linear(l, Proj::Down, &f, m)
        }
    }
}

/// Causal self-attention for `m` new positions of one sequence, between the qkv projection and
/// the output projection: from qkv [m, qkv_width] to the attention output y [m, C], appending the
/// new keys and values (rotated, under RoPE) to that sequence's layer cache and attending each new
/// query to every cached position up to and including its own.
pub(crate) fn attend(
    cfg: &Config,
    rope_base: Option<f32>,
    qkv: &[f32],
    m: usize,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
) -> Vec<f32> {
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
    if let Some(base) = rope_base {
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
            .map(|j| kernels::dot(q, &kc[j * kw + g * d..j * kw + (g + 1) * d]))
            .collect();
        kernels::softmax_scaled(&mut p, scale);
        for (j, &pj) in p.iter().enumerate() {
            kernels::axpy(yo, pj, &vc[j * kw + g * d..j * kw + (g + 1) * d]);
        }
    };
    if m * (pos0 + m) * c >= PAR_MACS {
        y.par_chunks_mut(d).enumerate().for_each(head);
    } else {
        y.chunks_mut(d).enumerate().for_each(head);
    }
    y
}
