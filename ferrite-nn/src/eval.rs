//! Perplexity of any [`Decoder`] (f32 or quantized) on a token sequence.

use crate::kv_cache::{Decoder, KvCache};

/// The result of [`perplexity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Perplexity {
    /// Tokens whose probability was scored (every token of a window but its first).
    pub scored: usize,
    /// Windows the sequence was cut into.
    pub windows: usize,
    /// Mean negative log-likelihood per scored token, nats.
    pub nll: f64,
}

impl Perplexity {
    /// exp(mean NLL).
    pub fn ppl(&self) -> f64 {
        self.nll.exp()
    }
}

/// Score `tokens` in consecutive non-overlapping windows of `window` tokens (the last may be
/// shorter; a window of one token scores nothing): each window runs from an empty cache through
/// [`Decoder::forward_cached`], and every position predicts the next token of its window. The
/// log-softmax is computed in f64.
///
/// Errors on `window` < 2 or > the model's context, a token outside the vocabulary, fewer than
/// two tokens, or non-finite logits.
pub fn perplexity(
    model: &dyn Decoder,
    tokens: &[usize],
    window: usize,
) -> Result<Perplexity, String> {
    let cfg = *model.config();
    if window < 2 || window > cfg.ctx_len {
        return Err(format!(
            "window {window} must be in 2..={} (the model's context)",
            cfg.ctx_len
        ));
    }
    if let Some(&t) = tokens.iter().find(|&&t| t >= cfg.vocab_size) {
        return Err(format!(
            "token id {t} is outside the vocabulary of {}",
            cfg.vocab_size
        ));
    }
    let v = cfg.vocab_size;
    let mut cache = KvCache::new(&cfg);
    let (mut sum, mut scored, mut windows) = (0.0f64, 0usize, 0usize);
    for w in tokens.chunks(window).filter(|w| w.len() >= 2) {
        cache.clear();
        let inputs = &w[..w.len() - 1];
        let logits = model.forward_cached(inputs, &mut cache);
        for (row, &target) in logits.chunks(v).zip(&w[1..]) {
            let max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
            if !max.is_finite() {
                return Err(format!("non-finite logits in window {windows}"));
            }
            let lse = max
                + row
                    .iter()
                    .map(|&z| (z as f64 - max).exp())
                    .sum::<f64>()
                    .ln();
            sum += lse - row[target] as f64;
            scored += 1;
        }
        windows += 1;
    }
    if scored == 0 {
        return Err("need at least two tokens to score".into());
    }
    Ok(Perplexity {
        scored,
        windows,
        nll: sum / scored as f64,
    })
}
