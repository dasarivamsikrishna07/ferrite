//! Text generation on the KV cache: one sequence as a streaming iterator ([`TokenStream`]), or a
//! batch of sequences of different lengths decoded together ([`BatchStream`]).
//!
//! Both pick tokens with [`sampling::sample_next`](crate::sampling::sample_next) and stop at
//! `max_new_tokens` or at the first stop token. The model only sees the last `ctx_len` tokens; past
//! that, every step re-prefills the sliding window (positions shift, so cached keys no longer
//! apply), exactly as [`Gpt::generate_uncached_with`] recomputes it, so the cached and uncached
//! paths return the same tokens.
//!
//! A batch keeps one cache row per sequence with its own length ([`BatchKvCache`]): sequences are
//! stored *ragged*, not padded, so no position is ever a pad, nothing needs masking and every row
//! gets its own position ids. What is shared is the arithmetic: each step stacks the new tokens of
//! all unfinished rows into one matrix, so every weight matrix is read once per step instead of
//! once per sequence. Attention runs per row over that row's own cache. A finished row (stop token
//! or length) is simply left out of later steps. The per-element arithmetic is the same as the
//! single-sequence path, so row `r` of a batch returns exactly what a single [`Gpt::generate_with`]
//! call with seed `seed + r` returns.
//!
//! Everything here runs on any [`Decoder`]: the f32 [`Gpt`] and the weight-quantized
//! [`QuantGpt`](crate::quant::QuantGpt) have the same methods ([`Gpt::stream`],
//! [`Gpt::generate_batch`], ...), which call the free functions of this module ([`stream`],
//! [`generate_batch`], ...).

use std::fmt;

use crate::gpt::Gpt;
use crate::kv_cache::{BatchKvCache, Decoder, KvCache};
use crate::sampling::{SampleRng, SamplingConfig, sample_next};

/// Why a sequence stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// This stop token was sampled. It is not included in [`Generation::tokens`].
    Stop(usize),
    /// `max_new_tokens` tokens were generated.
    Length,
}

/// The result of generating one sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generation {
    /// The new tokens only (not the prompt, not the stop token).
    pub tokens: Vec<usize>,
    pub finish: FinishReason,
}

/// A request that cannot be generated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenerateError {
    /// A prompt (the `usize` is its row in a batch, 0 for a single sequence) has no tokens.
    EmptyPrompt(usize),
    /// A prompt holds a token id outside the vocabulary: (row, id, vocab size).
    TokenOutOfVocab(usize, usize, usize),
    /// A [`SamplingConfig`] setting is invalid ([`SamplingConfig::validate`]'s message), or
    /// another generation setting is (for example a speculative draft length of 0).
    Config(String),
    /// Speculative decoding ([`crate::speculative`]) with a draft model whose vocabulary size
    /// differs from the target's: their token ids would not mean the same tokens.
    VocabMismatch {
        /// The target model's vocabulary size.
        target: usize,
        /// The draft model's vocabulary size.
        draft: usize,
    },
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenerateError::EmptyPrompt(r) => write!(f, "prompt {r} is empty"),
            GenerateError::TokenOutOfVocab(r, id, v) => {
                write!(
                    f,
                    "prompt {r} holds token id {id}, outside the vocabulary of {v}"
                )
            }
            GenerateError::Config(m) => write!(f, "invalid sampling settings: {m}"),
            GenerateError::VocabMismatch { target, draft } => write!(
                f,
                "the draft model's vocabulary ({draft} tokens) differs from the target's ({target}); \
                 speculative decoding needs one shared vocabulary"
            ),
        }
    }
}

impl std::error::Error for GenerateError {}

pub(crate) fn check(
    model: &dyn Decoder,
    prompts: &[&[usize]],
    cfg: &SamplingConfig,
) -> Result<(), GenerateError> {
    cfg.validate().map_err(GenerateError::Config)?;
    let v = model.config().vocab_size;
    for (r, p) in prompts.iter().enumerate() {
        if p.is_empty() {
            return Err(GenerateError::EmptyPrompt(r));
        }
        if let Some(&id) = p.iter().find(|&&id| id >= v) {
            return Err(GenerateError::TokenOutOfVocab(r, id, v));
        }
    }
    Ok(())
}

/// What one sequence must feed the model before its next token can be sampled.
fn next_input(ids: &[usize], primed: bool, ctx: usize) -> (bool, &[usize]) {
    // (re-prefill?, tokens): the whole window on the first step or once the window slides,
    // otherwise only the token sampled last
    if !primed || ids.len() > ctx {
        (true, &ids[ids.len().saturating_sub(ctx)..])
    } else {
        (false, &ids[ids.len() - 1..])
    }
}

/// One sequence being generated, one token per [`Iterator::next`] (streaming).
///
/// Each call runs the model only for what the previous token added (one decode step; the prompt
/// prefill on the first call), so tokens can be shown as they arrive. Iteration ends at
/// `max_new_tokens` or at a stop token (which is not yielded); [`TokenStream::finish_reason`]
/// then says which. Made by [`stream`] ([`Gpt::stream`]).
pub struct TokenStream<'m> {
    model: &'m dyn Decoder,
    cfg: SamplingConfig,
    rng: SampleRng,
    ids: Vec<usize>,
    prompt_len: usize,
    cache: KvCache,
    primed: bool,
    finish: Option<FinishReason>,
}

impl TokenStream<'_> {
    /// The prompt followed by every token yielded so far.
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// The tokens yielded so far.
    pub fn generated(&self) -> &[usize] {
        &self.ids[self.prompt_len..]
    }

    /// `None` while more tokens may come.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.finish
    }

    /// Run to the end and return the result (tokens already yielded included).
    pub fn finish(mut self) -> Generation {
        while self.next().is_some() {}
        Generation {
            tokens: self.generated().to_vec(),
            finish: self.finish.unwrap_or(FinishReason::Length),
        }
    }
}

impl Iterator for TokenStream<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.finish.is_some() {
            return None;
        }
        if self.ids.len() - self.prompt_len >= self.cfg.max_new_tokens {
            self.finish = Some(FinishReason::Length);
            return None;
        }
        let ctx = self.model.config().ctx_len;
        let (refill, input) = next_input(&self.ids, self.primed, ctx);
        if refill {
            self.cache.clear();
        }
        let logits = self.model.next_logits(input, &mut self.cache);
        self.primed = true;
        let t = sample_next(&logits, &self.ids, &self.cfg, &mut self.rng);
        if self.cfg.stop_tokens.contains(&t) {
            self.finish = Some(FinishReason::Stop(t));
            return None;
        }
        self.ids.push(t);
        Some(t)
    }
}

/// A batch of sequences being generated together, one token per unfinished row per
/// [`BatchStream::step`]. Made by [`stream_batch`] ([`Gpt::stream_batch`]).
pub struct BatchStream<'m> {
    model: &'m dyn Decoder,
    cfg: SamplingConfig,
    rngs: Vec<SampleRng>,
    ids: Vec<Vec<usize>>,
    prompt_lens: Vec<usize>,
    cache: BatchKvCache,
    primed: Vec<bool>,
    finish: Vec<Option<FinishReason>>,
}

impl BatchStream<'_> {
    /// Number of sequences.
    pub fn batch_size(&self) -> usize {
        self.ids.len()
    }

    /// Per-row finished flags: `Some(reason)` once a row has stopped.
    pub fn finished(&self) -> &[Option<FinishReason>] {
        &self.finish
    }

    /// True once every row has stopped.
    pub fn is_done(&self) -> bool {
        self.finish.iter().all(Option::is_some)
    }

    /// Row `r`'s prompt followed by its tokens so far.
    pub fn ids(&self, r: usize) -> &[usize] {
        &self.ids[r]
    }

    /// Row `r`'s new tokens so far.
    pub fn generated(&self, r: usize) -> &[usize] {
        &self.ids[r][self.prompt_lens[r]..]
    }

    /// Advance every unfinished row by one token. Returns the `(row, token)` pairs produced, in
    /// row order; rows that stop during this step (a stop token) produce nothing. Empty once
    /// [`BatchStream::is_done`].
    pub fn step(&mut self) -> Vec<(usize, usize)> {
        let ctx = self.model.config().ctx_len;
        let max = self.cfg.max_new_tokens;
        for ((f, ids), &plen) in self.finish.iter_mut().zip(&self.ids).zip(&self.prompt_lens) {
            if f.is_none() && ids.len() - plen >= max {
                *f = Some(FinishReason::Length);
            }
        }
        let active: Vec<usize> = (0..self.ids.len())
            .filter(|&r| self.finish[r].is_none())
            .collect();
        if active.is_empty() {
            return Vec::new();
        }
        let logits = {
            let mut inputs: Vec<(usize, &[usize])> = Vec::with_capacity(active.len());
            for &r in &active {
                let (refill, input) = next_input(&self.ids[r], self.primed[r], ctx);
                if refill {
                    self.cache.clear_row(r);
                }
                inputs.push((r, input));
            }
            self.model.batch_next_logits(&inputs, &mut self.cache)
        };
        let mut out = Vec::with_capacity(active.len());
        for (&r, z) in active.iter().zip(&logits) {
            self.primed[r] = true;
            let t = sample_next(z, &self.ids[r], &self.cfg, &mut self.rngs[r]);
            if self.cfg.stop_tokens.contains(&t) {
                self.finish[r] = Some(FinishReason::Stop(t));
            } else {
                self.ids[r].push(t);
                out.push((r, t));
            }
        }
        out
    }

    /// Run to the end and return one [`Generation`] per row.
    pub fn finish(mut self) -> Vec<Generation> {
        while !self.is_done() {
            self.step();
        }
        (0..self.ids.len())
            .map(|r| Generation {
                tokens: self.generated(r).to_vec(),
                finish: self.finish[r].unwrap_or(FinishReason::Length),
            })
            .collect()
    }
}

/// Start generating after `prompt` with the KV cache; tokens come one per iteration.
pub fn stream<'m>(
    model: &'m dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
) -> Result<TokenStream<'m>, GenerateError> {
    check(model, &[prompt], cfg)?;
    Ok(TokenStream {
        model,
        cfg: cfg.clone(),
        rng: SampleRng::new(cfg.seed),
        ids: prompt.to_vec(),
        prompt_len: prompt.len(),
        cache: KvCache::new(model.config()),
        primed: false,
        finish: None,
    })
}

/// Generate after `prompt` with every [`SamplingConfig`] setting (KV cache).
pub fn generate_with(
    model: &dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
) -> Result<Generation, GenerateError> {
    Ok(stream(model, prompt, cfg)?.finish())
}

/// [`generate_with`], calling `on_token` with each token as soon as it is sampled.
pub fn generate_streaming(
    model: &dyn Decoder,
    prompt: &[usize],
    cfg: &SamplingConfig,
    mut on_token: impl FnMut(usize),
) -> Result<Generation, GenerateError> {
    let mut s = stream(model, prompt, cfg)?;
    for t in s.by_ref() {
        on_token(t);
    }
    Ok(s.finish())
}

/// Start generating after every prompt in `prompts` together (prompts may differ in length).
/// Row `r` samples with seed `cfg.seed + r`.
pub fn stream_batch<'m, P: AsRef<[usize]>>(
    model: &'m dyn Decoder,
    prompts: &[P],
    cfg: &SamplingConfig,
) -> Result<BatchStream<'m>, GenerateError> {
    let ps: Vec<&[usize]> = prompts.iter().map(AsRef::as_ref).collect();
    check(model, &ps, cfg)?;
    let b = ps.len();
    Ok(BatchStream {
        model,
        cfg: cfg.clone(),
        rngs: (0..b)
            .map(|r| SampleRng::new(cfg.seed.wrapping_add(r as u64)))
            .collect(),
        ids: ps.iter().map(|p| p.to_vec()).collect(),
        prompt_lens: ps.iter().map(|p| p.len()).collect(),
        cache: BatchKvCache::new(model.config(), b),
        primed: vec![false; b],
        finish: vec![None; b],
    })
}

/// Generate after every prompt together; one [`Generation`] per prompt, in order.
/// Row `r` equals `generate_with(&prompts[r], cfg with seed = cfg.seed + r)`.
pub fn generate_batch<P: AsRef<[usize]>>(
    model: &dyn Decoder,
    prompts: &[P],
    cfg: &SamplingConfig,
) -> Result<Vec<Generation>, GenerateError> {
    Ok(stream_batch(model, prompts, cfg)?.finish())
}

impl Gpt {
    /// Start generating after `prompt` with the KV cache; tokens come one per iteration.
    ///
    /// ```no_run
    /// # use ferrite_nn::{Config, Gpt, SamplingConfig};
    /// # let model = Gpt::new(Config::gpt2_small(), 0);
    /// let cfg = SamplingConfig { temperature: 0.8, top_p: 0.95, ..SamplingConfig::default() };
    /// for token in model.stream(&[464, 2068], &cfg)? {
    ///     println!("{token}"); // as soon as it is sampled
    /// }
    /// # Ok::<(), ferrite_nn::GenerateError>(())
    /// ```
    pub fn stream(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
    ) -> Result<TokenStream<'_>, GenerateError> {
        stream(self, prompt, cfg)
    }

    /// Generate after `prompt` with every [`SamplingConfig`] setting (KV cache).
    pub fn generate_with(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
    ) -> Result<Generation, GenerateError> {
        generate_with(self, prompt, cfg)
    }

    /// [`Gpt::generate_with`], calling `on_token` with each token as soon as it is sampled.
    pub fn generate_streaming(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
        on_token: impl FnMut(usize),
    ) -> Result<Generation, GenerateError> {
        generate_streaming(self, prompt, cfg, on_token)
    }

    /// The reference for [`Gpt::generate_with`]: no cache, the full (autograd-free) forward over
    /// the whole window for every token. Same tokens, much slower.
    pub fn generate_uncached_with(
        &self,
        prompt: &[usize],
        cfg: &SamplingConfig,
    ) -> Result<Generation, GenerateError> {
        check(self, &[prompt], cfg)?;
        let mut ids = prompt.to_vec();
        let mut rng = SampleRng::new(cfg.seed);
        let v = self.cfg.vocab_size;
        let finish = ferrite_core::no_grad(|| {
            for _ in 0..cfg.max_new_tokens {
                let window = &ids[ids.len().saturating_sub(self.cfg.ctx_len)..];
                let logits = self.forward(window, 1, window.len()).to_vec();
                let last = &logits[(window.len() - 1) * v..window.len() * v];
                let t = sample_next(last, &ids, cfg, &mut rng);
                if cfg.stop_tokens.contains(&t) {
                    return FinishReason::Stop(t);
                }
                ids.push(t);
            }
            FinishReason::Length
        });
        Ok(Generation {
            tokens: ids[prompt.len()..].to_vec(),
            finish,
        })
    }

    /// Start generating after every prompt in `prompts` together (prompts may differ in length).
    /// Row `r` samples with seed `cfg.seed + r`.
    pub fn stream_batch<P: AsRef<[usize]>>(
        &self,
        prompts: &[P],
        cfg: &SamplingConfig,
    ) -> Result<BatchStream<'_>, GenerateError> {
        stream_batch(self, prompts, cfg)
    }

    /// Generate after every prompt together; one [`Generation`] per prompt, in order.
    /// Row `r` equals `generate_with(&prompts[r], cfg with seed = cfg.seed + r)`.
    pub fn generate_batch<P: AsRef<[usize]>>(
        &self,
        prompts: &[P],
        cfg: &SamplingConfig,
    ) -> Result<Vec<Generation>, GenerateError> {
        generate_batch(self, prompts, cfg)
    }
}
