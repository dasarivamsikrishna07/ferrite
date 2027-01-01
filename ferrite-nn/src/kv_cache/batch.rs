//! The batched KV cache: several sequences of different lengths decoded in one pass.
//!
//! Rows are stored ragged: every row is a full [`KvCache`] with its own length, so a short prompt
//! is never padded. In one call, row `r` adds `m_r` new positions (a whole prompt for a prefill,
//! one token for a decode step, any mix of the two in one call). Every position-wise operation
//! (embeddings, norms, the qkv / output / MLP matmuls, the output head) runs once on all the new
//! rows stacked into one `[Σ m_r, C]` matrix; only attention is per row, each query reading the
//! keys of its own row up to its own position. So there is nothing to mask: a padded layout
//! would need a mask to hide pad keys from real queries and per-row position ids, and getting
//! either wrong silently mixes sequences. Ragged rows make that impossible by construction.
//!
//! Every output element is computed with the same operations in the same order as the
//! single-sequence path, so a row's logits are identical to running it alone (the tests check
//! `batch_next_logits` against [`Gpt::next_logits`] and the full forward).

use super::{CachedWeights, KvCache, NormAt, Proj, attend, mlp_cached};
use crate::gpt::{Config, Gpt};

/// One [`KvCache`] per sequence of a batch.
pub struct BatchKvCache {
    rows: Vec<KvCache>,
}

impl BatchKvCache {
    /// `batch` empty rows for this model. Each row reserves a full context
    /// (`2 · L · ctx · KV · D` floats, see [`KvCache`]).
    pub fn new(cfg: &Config, batch: usize) -> BatchKvCache {
        BatchKvCache {
            rows: (0..batch).map(|_| KvCache::new(cfg)).collect(),
        }
    }

    /// Number of rows.
    pub fn batch_size(&self) -> usize {
        self.rows.len()
    }

    /// Row `r`'s cache (its [`KvCache::len`] is the position its next token takes).
    pub fn row(&self, r: usize) -> &KvCache {
        &self.rows[r]
    }

    /// Forget row `r`'s positions (for example to re-prefill a slid window).
    pub fn clear_row(&mut self, r: usize) {
        self.rows[r].clear();
    }

    /// Roll row `r` back to its first `len` positions ([`KvCache::truncate`]).
    pub fn truncate_row(&mut self, r: usize, len: usize) {
        self.rows[r].truncate(len);
    }

    /// Forget every row.
    pub fn clear(&mut self) {
        self.rows.iter_mut().for_each(KvCache::clear);
    }
}

impl Gpt {
    /// Run new tokens for several rows of `cache` in one pass. `inputs` holds `(row, ids)` pairs:
    /// distinct rows, each with at least one id, in any order. Returns, per input in the same
    /// order, the logits `[ids.len(), V]` of its new positions.
    ///
    /// # Panics
    /// On a repeated or out-of-range row, an empty `ids`, a row that would pass the context
    /// length, an id outside the vocabulary, or a cache made for a different model.
    pub fn batch_forward_cached(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        run_batch(self, inputs, cache, false)
    }

    /// Like [`Gpt::batch_forward_cached`] but only each input's last-position logits `[V]`.
    pub fn batch_next_logits(
        &self,
        inputs: &[(usize, &[usize])],
        cache: &mut BatchKvCache,
    ) -> Vec<Vec<f32>> {
        run_batch(self, inputs, cache, true)
    }
}

/// The batched cached forward on any [`CachedWeights`] (see [`Gpt::batch_forward_cached`]).
pub(crate) fn run_batch<W: CachedWeights + ?Sized>(
    w: &W,
    inputs: &[(usize, &[usize])],
    cache: &mut BatchKvCache,
    last_only: bool,
) -> Vec<Vec<f32>> {
    let cfg = *w.config();
    let (c, v, qkv_w) = (cfg.n_embd, cfg.vocab_size, cfg.qkv_width());
    if inputs.is_empty() {
        return Vec::new();
    }
    let mut seen = vec![false; cache.rows.len()];
    for &(r, ids) in inputs {
        assert!(
            r < cache.rows.len(),
            "row {r} outside a batch of {}",
            seen.len()
        );
        assert!(!seen[r], "row {r} appears twice");
        seen[r] = true;
        assert!(!ids.is_empty(), "row {r}: forward needs at least one token");
        let kc = &cache.rows[r];
        assert!(
            kc.width == cfg.kv_heads() * cfg.head_dim() && kc.k.len() == cfg.n_layer,
            "cache was made for a different model"
        );
        assert!(
            kc.len + ids.len() <= cfg.ctx_len,
            "row {r}: sequence length {} exceeds context {}",
            kc.len + ids.len(),
            cfg.ctx_len
        );
    }
    // offs[i] = first stacked row of input i
    let mut offs = Vec::with_capacity(inputs.len() + 1);
    offs.push(0usize);
    for &(_, ids) in inputs {
        offs.push(offs[offs.len() - 1] + ids.len());
    }
    let total = offs[inputs.len()];

    let mut x = vec![0.0f32; total * c];
    for (i, &(r, ids)) in inputs.iter().enumerate() {
        let pos0 = cache.rows[r].len;
        w.embed_rows(ids, pos0, &mut x[offs[i] * c..offs[i + 1] * c]);
    }

    let mut h = vec![0.0f32; total * c];
    for l in 0..cfg.n_layer {
        w.norm_rows(NormAt::Ln1(l), &x, &mut h);
        let qkv = w.linear(l, Proj::Qkv, &h, total);
        let mut y = Vec::with_capacity(total * c);
        for (i, &(r, ids)) in inputs.iter().enumerate() {
            let seg = &qkv[offs[i] * qkv_w..offs[i + 1] * qkv_w];
            let row = &mut cache.rows[r];
            y.extend(attend(
                &cfg,
                w.rope_base(l),
                seg,
                ids.len(),
                &mut row.k[l],
                &mut row.v[l],
            ));
        }
        let a = w.linear(l, Proj::AttnOut, &y, total);
        x.iter_mut().zip(&a).for_each(|(xi, ai)| *xi += ai);

        w.norm_rows(NormAt::Ln2(l), &x, &mut h);
        let f = mlp_cached(w, l, &h, total);
        x.iter_mut().zip(&f).for_each(|(xi, fi)| *xi += fi);
    }
    for &(r, ids) in inputs {
        cache.rows[r].len += ids.len();
    }

    if last_only {
        let mut last = Vec::with_capacity(inputs.len() * c);
        for &end in &offs[1..] {
            last.extend_from_slice(&x[(end - 1) * c..end * c]);
        }
        let mut hf = vec![0.0f32; last.len()];
        w.norm_rows(NormAt::Final, &last, &mut hf);
        w.lm_head(&hf).chunks(v).map(<[f32]>::to_vec).collect()
    } else {
        let mut hf = vec![0.0f32; x.len()];
        w.norm_rows(NormAt::Final, &x, &mut hf);
        let logits = w.lm_head(&hf);
        offs.windows(2)
            .map(|ab| logits[ab[0] * v..ab[1] * v].to_vec())
            .collect()
    }
}
