//! Choosing the next token from logits: repetition penalty, temperature, top-k, top-p (nucleus),
//! and a small seeded RNG so a seed always reproduces the same text.
//!
//! The order of operations is the one Hugging Face's `generate` uses:
//!
//! 1. **repetition penalty** on the raw logits of every token id already in the sequence
//!    ([`apply_repetition_penalty`]);
//! 2. **greedy** if `temperature <= 0`: the arg-max, and nothing else below applies (no RNG draw);
//! 3. **top-k**: keep the `top_k` largest logits (`0` = keep all);
//! 4. **temperature**: weights `exp((zᵢ − max z) / τ)` over the kept tokens;
//! 5. **top-p**: keep the smallest prefix of those (in descending order) whose probability mass
//!    reaches `top_p` (`1.0` = keep all; at least one token always survives);
//! 6. draw one token from what is left, proportionally to the weights.
//!
//! Candidates are ordered by logit, descending, ties by index ascending, so every filter is a
//! deterministic function of the logits.
//!
//! With `top_p = 1` and `repetition_penalty = 1` this is exactly the sampler `Gpt::generate` has
//! always used (same arithmetic, same RNG stream), so existing seeds still give the same text.

/// Every setting of one generation call. [`Default`] samples from the full distribution
/// (temperature 1, no top-k, no top-p, no penalty) for 64 tokens with seed 0 and no stop tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingConfig {
    /// Softmax temperature τ. `<= 0` means greedy (arg-max); `+∞` makes every kept token equally
    /// likely. Must not be NaN.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens before sampling. `0` disables the filter (also
    /// any value `>= vocab_size`).
    pub top_k: usize,
    /// Nucleus sampling: keep the smallest set of most likely tokens whose total probability is at
    /// least `top_p`. In `(0, 1]`; `1.0` disables the filter.
    pub top_p: f32,
    /// CTRL-style repetition penalty (Keskar et al. 2019, as in Hugging Face): the logit `z` of
    /// every distinct token already in the sequence (prompt included) becomes `z / penalty` if
    /// `z > 0`, else `z · penalty`. `1.0` disables it; `> 1` discourages repeats. Must be finite
    /// and `> 0`.
    pub repetition_penalty: f32,
    /// Stop after this many new tokens.
    pub max_new_tokens: usize,
    /// Stop as soon as one of these token ids is sampled. The stop token is not part of the
    /// output (see [`FinishReason::Stop`](crate::generation::FinishReason::Stop)).
    pub stop_tokens: Vec<usize>,
    /// RNG seed. In batched generation row `r` uses `seed + r` (wrapping), so row `r` of a batch
    /// reproduces a single-sequence call with that seed.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> SamplingConfig {
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            max_new_tokens: 64,
            stop_tokens: Vec::new(),
            seed: 0,
        }
    }
}

impl SamplingConfig {
    /// Greedy decoding (arg-max every step) for `max_new_tokens` tokens.
    pub fn greedy(max_new_tokens: usize) -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            max_new_tokens,
            ..SamplingConfig::default()
        }
    }

    /// True when `temperature <= 0`: every step takes the arg-max and the RNG is never used.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Check the settings; the message names the offending field.
    pub fn validate(&self) -> Result<(), String> {
        if self.temperature.is_nan() {
            return Err("temperature must be a number, got NaN".into());
        }
        if self.top_p.is_nan() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!("top_p must be in (0, 1], got {}", self.top_p));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(format!(
                "repetition_penalty must be a finite number > 0, got {}",
                self.repetition_penalty
            ));
        }
        Ok(())
    }
}

/// The sampler's random numbers: xorshift64 seeded through a multiplicative hash. Small,
/// dependency-free, and identical on every platform, so a seed reproduces its text anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleRng {
    state: u64,
}

impl SampleRng {
    /// The generator for `seed` (any value, 0 included: the state is forced odd, never 0).
    pub fn new(seed: u64) -> SampleRng {
        SampleRng {
            state: seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1,
        }
    }

    /// Continue from a raw xorshift state (must be non-zero to produce anything but zeros).
    pub fn from_state(state: u64) -> SampleRng {
        SampleRng { state }
    }

    /// The raw state (what [`SampleRng::from_state`] takes).
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// A uniform number in `[0, 1]`: the top 53 bits over 2⁵³, rounded to f32 (which can round
    /// up to exactly 1.0; the sampler handles that).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32
    }
}

/// Apply the repetition penalty in place: for every distinct id in `history` (ids outside the
/// vocabulary are ignored), `z ← z / penalty` if `z > 0`, else `z ← z · penalty`. A penalty of
/// exactly 1 changes nothing.
pub fn apply_repetition_penalty(logits: &mut [f32], history: &[usize], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for &t in history {
        if let Some(z) = logits.get_mut(t)
            && !seen[t]
        {
            seen[t] = true;
            *z = if *z > 0.0 { *z / penalty } else { *z * penalty };
        }
    }
}

/// Descending logit, then ascending index: a strict total order, so every filter is unique.
fn by_logit(logits: &[f32]) -> impl Fn(&usize, &usize) -> std::cmp::Ordering + '_ {
    |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b))
}

/// The arg-max (the lowest index among equal maxima). `None` for empty logits.
pub fn argmax(logits: &[f32]) -> Option<usize> {
    (0..logits.len()).min_by(by_logit(logits))
}

/// The tokens that survive top-k and top-p, in order, with their unnormalised weights
/// `exp((z − max z) / τ)`. Needs `temperature > 0` and non-empty logits.
fn kept(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> (Vec<usize>, Vec<f32>) {
    let order = by_logit(logits);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    // select the top k in O(V), then sort only those: same result as sorting everything
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, &order);
        idx.truncate(k);
    }
    idx.sort_unstable_by(&order);
    let mx = logits[idx[0]];
    let mut w: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - mx) / temperature).exp())
        .collect();
    if top_p < 1.0 {
        let threshold = top_p * w.iter().sum::<f32>();
        let mut cum = 0.0f32;
        let mut keep = w.len();
        for (i, wi) in w.iter().enumerate() {
            cum += wi;
            if cum >= threshold {
                keep = i + 1;
                break;
            }
        }
        idx.truncate(keep);
        w.truncate(keep);
    }
    (idx, w)
}

/// The distribution the sampler draws from after top-k, temperature and top-p (no repetition
/// penalty: apply [`apply_repetition_penalty`] first if wanted): `(token, probability)` pairs,
/// most likely first, probabilities summing to 1. With `temperature <= 0` it is the arg-max with
/// probability 1. Empty logits give an empty list.
pub fn filtered_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(usize, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if temperature <= 0.0 {
        return argmax(logits).map(|i| (i, 1.0)).into_iter().collect();
    }
    let (idx, w) = kept(logits, temperature, top_k, top_p);
    let total: f32 = w.iter().sum();
    idx.into_iter()
        .zip(w.into_iter().map(|x| x / total))
        .collect()
}

/// Draw from the filtered distribution (top-k, temperature, top-p; greedy if `temperature <= 0`,
/// which does not advance `rng`).
///
/// # Panics
/// If `logits` is empty.
pub fn sample_filtered(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SampleRng,
) -> usize {
    assert!(!logits.is_empty(), "sample needs at least one logit");
    if temperature <= 0.0 {
        // non-empty, so there is a maximum
        return argmax(logits).unwrap_or(0);
    }
    let (idx, w) = kept(logits, temperature, top_k, top_p);
    let total: f32 = w.iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, wi) in idx.iter().zip(&w) {
        r -= wi;
        if r <= 0.0 {
            return *i;
        }
    }
    idx[idx.len() - 1]
}

/// One sampling step with every [`SamplingConfig`] setting: the repetition penalty over `history`
/// (the whole sequence so far, prompt included), then [`sample_filtered`].
///
/// # Panics
/// If `logits` is empty.
pub fn sample_next(
    logits: &[f32],
    history: &[usize],
    cfg: &SamplingConfig,
    rng: &mut SampleRng,
) -> usize {
    if cfg.repetition_penalty == 1.0 {
        sample_filtered(logits, cfg.temperature, cfg.top_k, cfg.top_p, rng)
    } else {
        let mut z = logits.to_vec();
        apply_repetition_penalty(&mut z, history, cfg.repetition_penalty);
        sample_filtered(&z, cfg.temperature, cfg.top_k, cfg.top_p, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::{SampleRng, sample_filtered};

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

    /// The old `sample(logits, temperature, top_k, &mut u64)` signature on top of the new one.
    fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> usize {
        let mut r = SampleRng::from_state(*rng);
        let i = sample_filtered(logits, temperature, top_k, 1.0, &mut r);
        *rng = r.state();
        i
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
