//! Speculative decoding (Leviathan et al. 2023, "Fast Inference from Transformers via Speculative
//! Decoding"; Chen et al. 2023, "Accelerating Large Language Model Decoding with Speculative
//! Sampling"): a small *draft* model proposes `k` tokens one by one, the *target* model scores all
//! of them in **one** cached forward pass, and an accept/reject rule keeps a prefix of the
//! proposals. The output has exactly the target's distribution; with greedy settings it is
//! token-for-token the target's own greedy output.
//!
//! # One round
//!
//! With the sequence `x` (prompt plus everything decided so far, length `L`):
//!
//! 1. **Draft.** For `i = 0 .. k`, the draft runs one cached decode step and its next-token
//!    distribution `q_i` (after the same repetition penalty, temperature, top-k and top-p as the
//!    target) gives `d_i ~ q_i`, appended to the sequence.
//! 2. **Verify.** The target runs `[x_{L-1}, d_0, …, d_{k-1}]` through its KV cache in one
//!    [`Decoder::forward_cached`] call, giving its distributions `p_0 … p_k` at once: `p_i` is the
//!    target's distribution for the token after `x, d_0 … d_{i-1}`.
//! 3. **Accept.** For `i = 0, 1, …`: accept `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`.
//!    At the first rejection, sample the replacement from the normalised residual
//!    `max(0, p_i − q_i)` and end the round. If all `k` are accepted, sample a *bonus* token from
//!    `p_k` (the verification pass computed it for free).
//! 4. **Roll back.** Both KV caches drop the positions of rejected proposals
//!    ([`KvCache::truncate`]); what remains is exactly what they would hold had they only seen the
//!    accepted tokens.
//!
//! Every round emits between 1 and `k + 1` tokens for one target pass. Why the output distribution
//! is the target's: token `d` is emitted at step `i` either as an accepted proposal, with
//! probability `q(d) · min(1, p(d)/q(d)) = min(q(d), p(d))`, or as a residual draw after a rejection
//! (total rejection probability `Σ max(0, q − p) = Σ max(0, p − q)`), with probability
//! `max(0, p(d) − q(d))`; the two add up to `p(d)`. `tests/speculative.rs` checks this with a
//! chi-square test against exact target probabilities.
//!
//! **Greedy** (`temperature <= 0`): `p_i` is the arg-max one-hot, so the rule becomes "accept
//! `d_i` iff it is the target's arg-max, otherwise emit the arg-max" and no random numbers are
//! drawn. The verification pass computes every row with the same operations in the same order as
//! a one-token decode step (the matmul kernels sum every output in the same order whatever the
//! number of rows: see [`crate::kv_cache`]), so the target logits are bit-identical to plain
//! decoding's and so is the output, which the tests check exactly, for f32 and quantized models.
//!
//! # Scope
//!
//! - **One sequence** (batch size 1). There is no batched speculative decoding: rows of a batch
//!   accept different numbers of tokens, so they would need per-row draft lengths and rollbacks.
//! - Draft and target are any two [`Decoder`]s (f32 [`Gpt`](crate::Gpt) or
//!   [`QuantGpt`](crate::QuantGpt), any mix) **with the same vocabulary size**
//!   ([`GenerateError::VocabMismatch`] otherwise). Their shapes and context lengths may differ.
//!   Only the size can be checked here; that both were trained with the same tokenizer is the
//!   caller's responsibility (`ferrite-train` checks the tokenizer hashes).
//! - **Context.** A round needs `L + k <= target ctx` and `L + k - 1 <= draft ctx`, so `k` shrinks
//!   near the end of either window. Once the draft's window is full, or once the sequence passes the
//!   target's context (where plain decoding re-prefills a sliding window every step), the stream
//!   decodes with the target alone, exactly like [`TokenStream`](crate::TokenStream): the output is
//!   still the target's, only without speed-up.
//! - `k` is also capped by the tokens still allowed (`max_new_tokens`), so no round drafts past
//!   the end.
//!
//! The sampling RNG is shared by drafting, acceptance and resampling, so a seed reproduces a run,
//! but the sampled text differs from plain decoding's with the same seed (the same distribution,
//! a different sample). Greedy output never depends on the seed.

use std::collections::VecDeque;

use crate::generation::{FinishReason, GenerateError, Generation, check};
use crate::kv_cache::{Decoder, KvCache};
use crate::sampling::{
    SampleRng, SamplingConfig, apply_repetition_penalty, filtered_distribution, sample_next,
};

/// Counters of one speculative run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// Draft-then-verify rounds.
    pub rounds: usize,
    /// Tokens proposed by the draft (over all rounds).
    pub drafted: usize,
    /// Proposals the target accepted.
    pub accepted: usize,
    /// Tokens decoded by the target alone (window full, or only one token left to generate).
    pub plain_steps: usize,
    /// Forward passes of the target: verifications, prompt prefills and plain steps.
    pub target_calls: usize,
    /// Forward passes of the draft (one per proposal, the prompt prefill included in the first).
    pub draft_calls: usize,
}

impl SpecStats {
    /// `accepted / drafted`: the share of proposals the target kept (0 when nothing was drafted).
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// Mean tokens decided per round: accepted proposals plus the one corrected or bonus token
    /// of every round (1.0 means the draft never helped; at most `k + 1`).
    pub fn tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.accepted + self.rounds) as f64 / self.rounds as f64
        }
    }
}

/// One sequence decoded speculatively, one token per [`Iterator::next`]. Tokens are decided a round
/// at a time (1 to `k + 1` per target pass) and handed out one by one, so this streams like
/// [`TokenStream`](crate::TokenStream). Made by [`stream`].
pub struct SpecStream<'m> {
    target: &'m dyn Decoder,
    draft: &'m dyn Decoder,
    k: usize,
    cfg: SamplingConfig,
    rng: SampleRng,
    /// The prompt followed by every decided token (yielded or still in `pending`).
    ids: Vec<usize>,
    prompt_len: usize,
    /// Decided tokens not yet yielded.
    pending: VecDeque<usize>,
    tcache: KvCache,
    dcache: KvCache,
    /// Set once the sequence is decided to end (after the pending tokens).
    finish: Option<FinishReason>,
    stats: SpecStats,
}

/// A uniform number in `[0, 1)` with 24 random bits (exactly representable in f32, never 1.0).
fn uniform(rng: &mut SampleRng) -> f32 {
    (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32
}

/// Draw an index proportionally to the non-negative weights `w` (not necessarily normalised).
/// Falls back to the last positive weight if rounding leaves the draw past the end.
fn draw(w: &[f32], rng: &mut SampleRng) -> usize {
    let total: f32 = w.iter().sum();
    let mut r = uniform(rng) * total;
    let mut last = 0;
    for (i, &wi) in w.iter().enumerate() {
        if wi > 0.0 {
            if r < wi {
                return i;
            }
            r -= wi;
            last = i;
        }
    }
    last
}

/// The distribution the sampler would draw from after `history`'s repetition penalty and the
/// temperature / top-k / top-p filters, as a dense vector over the vocabulary.
fn dense_distribution(logits: &[f32], history: &[usize], cfg: &SamplingConfig) -> Vec<f32> {
    let mut dense = vec![0.0f32; logits.len()];
    let pairs = if cfg.repetition_penalty == 1.0 {
        filtered_distribution(logits, cfg.temperature, cfg.top_k, cfg.top_p)
    } else {
        let mut z = logits.to_vec();
        apply_repetition_penalty(&mut z, history, cfg.repetition_penalty);
        filtered_distribution(&z, cfg.temperature, cfg.top_k, cfg.top_p)
    };
    for (i, p) in pairs {
        dense[i] = p;
    }
    dense
}

impl SpecStream<'_> {
    /// The prompt followed by every token yielded so far.
    pub fn ids(&self) -> &[usize] {
        &self.ids[..self.ids.len() - self.pending.len()]
    }

    /// The tokens yielded so far.
    pub fn generated(&self) -> &[usize] {
        &self.ids()[self.prompt_len..]
    }

    /// `None` while more tokens may come.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        if self.pending.is_empty() {
            self.finish
        } else {
            None
        }
    }

    /// The counters so far.
    pub fn stats(&self) -> SpecStats {
        self.stats
    }

    /// The draft length this stream was made with (rounds near a window's end use fewer).
    pub fn draft_len(&self) -> usize {
        self.k
    }

    /// Run to the end and return the result (tokens already yielded included) and the counters.
    pub fn finish(mut self) -> (Generation, SpecStats) {
        while self.next().is_some() {}
        let g = Generation {
            tokens: self.generated().to_vec(),
            finish: self.finish.unwrap_or(FinishReason::Length),
        };
        (g, self.stats)
    }

    fn decided(&self) -> usize {
        self.ids.len() - self.prompt_len
    }

    /// Decide `t` as the next token: a stop token ends the sequence (and is not kept). Returns
    /// whether the sequence goes on.
    fn emit(&mut self, t: usize) -> bool {
        if self.cfg.stop_tokens.contains(&t) {
            self.finish = Some(FinishReason::Stop(t));
            return false;
        }
        self.ids.push(t);
        self.pending.push_back(t);
        if self.decided() >= self.cfg.max_new_tokens {
            self.finish = Some(FinishReason::Length);
            return false;
        }
        true
    }

    /// One token from the target alone, exactly as [`TokenStream`](crate::TokenStream) decodes:
    /// past the target's context the window is re-prefilled.
    fn plain_step(&mut self) {
        let ctx = self.target.config().ctx_len;
        let l = self.ids.len();
        let logits = if l > ctx {
            self.tcache.clear();
            self.target
                .next_logits(&self.ids[l - ctx..], &mut self.tcache)
        } else {
            let c = self.tcache.len();
            self.target.next_logits(&self.ids[c..], &mut self.tcache)
        };
        self.stats.target_calls += 1;
        self.stats.plain_steps += 1;
        let t = sample_next(&logits, &self.ids, &self.cfg, &mut self.rng);
        self.emit(t);
    }

    /// One draft-then-verify round (or a plain step when no proposal fits).
    // `i` indexes the proposals, their draft distributions and the verification rows together
    #[allow(clippy::needless_range_loop)]
    fn round(&mut self) {
        if self.decided() >= self.cfg.max_new_tokens {
            self.finish = Some(FinishReason::Length);
            return;
        }
        let remaining = self.cfg.max_new_tokens - self.decided();
        let l = self.ids.len();
        let (tctx, dctx) = (self.target.config().ctx_len, self.draft.config().ctx_len);
        // the verification feeds positions up to l + k - 1 (needs l + k <= tctx); the draft
        // feeds up to l + k - 2 (needs l + k - 1 <= dctx); the last token left needs no draft
        let k = self
            .k
            .min(remaining - 1)
            .min(tctx.saturating_sub(l))
            .min((dctx + 1).saturating_sub(l));
        if k == 0 {
            self.plain_step();
            return;
        }
        let greedy = self.cfg.is_greedy();
        let v = self.target.config().vocab_size;

        // 1. draft k tokens, appended to `ids` for now
        let mut q: Vec<Vec<f32>> = Vec::with_capacity(if greedy { 0 } else { k });
        for _ in 0..k {
            let c = self.dcache.len();
            let z = self.draft.next_logits(&self.ids[c..], &mut self.dcache);
            self.stats.draft_calls += 1;
            let d = if greedy {
                sample_next(&z, &self.ids, &self.cfg, &mut self.rng)
            } else {
                let qi = dense_distribution(&z, &self.ids, &self.cfg);
                let d = draw(&qi, &mut self.rng);
                q.push(qi);
                d
            };
            self.ids.push(d);
        }

        // 2. verify: the target's rows for positions l-1 .. l+k-1 in one pass. A pending prompt
        // is prefilled first through `next_logits`, which skips the output head for its rows.
        let c = self.tcache.len();
        if c + 1 < l {
            self.target
                .next_logits(&self.ids[c..l - 1], &mut self.tcache);
            self.stats.target_calls += 1;
        }
        let logits = self
            .target
            .forward_cached(&self.ids[l - 1..l + k], &mut self.tcache);
        self.stats.target_calls += 1;
        let row = |i: usize| &logits[i * v..(i + 1) * v];

        // 3. accept / reject
        let mut accepted = 0;
        let mut next = None;
        for i in 0..k {
            let d = self.ids[l + i];
            let history = &self.ids[..l + i];
            if greedy {
                let t = sample_next(row(i), history, &self.cfg, &mut self.rng);
                if t != d {
                    next = Some(t);
                    break;
                }
            } else {
                let p = dense_distribution(row(i), history, &self.cfg);
                let qi = &q[i];
                // d was drawn from q, so q[d] > 0
                if uniform(&mut self.rng) * qi[d] >= p[d] {
                    let mut residual: Vec<f32> =
                        p.iter().zip(qi).map(|(&a, &b)| (a - b).max(0.0)).collect();
                    if residual.iter().sum::<f32>() <= 0.0 {
                        // only reachable through rounding (p == q rejects with probability 0)
                        residual = p;
                    }
                    next = Some(draw(&residual, &mut self.rng));
                    break;
                }
            }
            accepted += 1;
        }
        let next = match next {
            Some(t) => t,
            // every proposal accepted: the bonus token from the last row
            None => sample_next(row(k), &self.ids, &self.cfg, &mut self.rng),
        };
        self.stats.rounds += 1;
        self.stats.drafted += k;
        self.stats.accepted += accepted;

        // 4. roll back to the accepted prefix, then decide the tokens in order
        let kept: Vec<usize> = self.ids[l..l + accepted].to_vec();
        self.ids.truncate(l);
        self.tcache.truncate(l + accepted);
        self.dcache.truncate(l + accepted);
        for t in kept.into_iter().chain(std::iter::once(next)) {
            if !self.emit(t) {
                break;
            }
        }
    }
}

impl Iterator for SpecStream<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        loop {
            if let Some(t) = self.pending.pop_front() {
                return Some(t);
            }
            if self.finish.is_some() {
                return None;
            }
            self.round();
        }
    }
}

/// Start decoding after `prompt` with `target`, `draft` proposing `k` tokens per round.
///
/// Errors: `k == 0`, different vocabulary sizes, an empty prompt, an id outside the vocabulary
/// or invalid sampling settings.
pub fn stream<'m>(
    target: &'m dyn Decoder,
    draft: &'m dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
    k: usize,
) -> Result<SpecStream<'m>, GenerateError> {
    let (tv, dv) = (target.config().vocab_size, draft.config().vocab_size);
    if tv != dv {
        return Err(GenerateError::VocabMismatch {
            target: tv,
            draft: dv,
        });
    }
    if k == 0 {
        return Err(GenerateError::Config(
            "the draft length k must be at least 1".into(),
        ));
    }
    check(target, &[prompt], cfg)?;
    Ok(SpecStream {
        target,
        draft,
        k,
        cfg: cfg.clone(),
        rng: SampleRng::new(cfg.seed),
        ids: prompt.to_vec(),
        prompt_len: prompt.len(),
        pending: VecDeque::new(),
        tcache: KvCache::new(target.config()),
        dcache: KvCache::new(draft.config()),
        finish: None,
        stats: SpecStats::default(),
    })
}

/// Decode after `prompt` speculatively; the [`Generation`] has the target's distribution (with
/// greedy settings: exactly [`generate_with`](crate::generation::generate_with) on `target`).
pub fn generate(
    target: &dyn Decoder,
    draft: &dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
    k: usize,
) -> Result<(Generation, SpecStats), GenerateError> {
    Ok(stream(target, draft, prompt, cfg, k)?.finish())
}

/// [`generate`], calling `on_token` with each token as soon as it is decided.
pub fn generate_streaming(
    target: &dyn Decoder,
    draft: &dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
    k: usize,
    mut on_token: impl FnMut(usize),
) -> Result<(Generation, SpecStats), GenerateError> {
    let mut s = stream(target, draft, prompt, cfg, k)?;
    for t in s.by_ref() {
        on_token(t);
    }
    Ok(s.finish())
}
