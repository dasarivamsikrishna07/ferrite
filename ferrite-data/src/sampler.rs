//! A deterministic, resumable batch sampler.
//!
//! Every training window is a pure function of `(seed, step, k)`: `step` is the optimizer step
//! and `k` the row within that step's full batch (`0..batch_size * grad_accum`). Nothing is
//! drawn from a running RNG, so
//!
//! * a run resumed at step `s` sees exactly the windows an uninterrupted run sees from `s` on;
//!   the whole sampler state is [`SamplerState`] `{ seed, step }`;
//! * splitting a step's rows into micro-batches (gradient accumulation) does not change which
//!   windows the step trains on: micro-batch `m` of size `b` takes rows `m*b .. (m+1)*b`.
//!
//! A window is `T + 1` consecutive tokens inside one shard (inputs are the first `T`, targets the
//! last `T`). Start positions are uniform over every valid start in every shard of the split,
//! including the last one. Windows are drawn with replacement (no epochs); at TinyStories scale
//! a run sees a small fraction of the windows, so repeats are rare.
//!
//! Mapping: `r = mix(seed, step, k)` (SplitMix64 finalisers), then `index = (r * total) >> 64`
//! (Lemire's multiply-shift; bias at most `total / 2^64`), then a binary search over the
//! per-shard cumulative start counts.

use crate::dataset::SplitData;
use crate::{Error, Result};

/// SplitMix64's finaliser: a bijective 64-bit mixer.
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Everything a checkpoint needs to resume the data stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerState {
    pub seed: u64,
    /// The next optimizer step to draw.
    pub step: u64,
}

impl SamplerState {
    /// `"<seed>:<step>"`, for checkpoint metadata.
    pub fn encode(&self) -> String {
        format!("{}:{}", self.seed, self.step)
    }

    pub fn decode(s: &str) -> Result<SamplerState> {
        let bad = || Error(format!("bad sampler state {s:?} (expected <seed>:<step>)"));
        let (a, b) = s.split_once(':').ok_or_else(bad)?;
        Ok(SamplerState {
            seed: a.parse().map_err(|_| bad())?,
            step: b.parse().map_err(|_| bad())?,
        })
    }
}

/// Window positions over one split.
#[derive(Clone, Debug)]
pub struct Sampler {
    seed: u64,
    window: usize,
    /// `cum[i]` = valid start positions in shards `0..=i`.
    cum: Vec<u64>,
}

impl Sampler {
    /// `shard_tokens`: token count of each shard of the split; `window`: tokens per row (T + 1).
    pub fn new(shard_tokens: &[u64], window: usize, seed: u64) -> Result<Sampler> {
        if window == 0 {
            return Err(Error("sampler window must be at least 1 token".into()));
        }
        let mut cum = Vec::with_capacity(shard_tokens.len());
        let mut total = 0u64;
        for &n in shard_tokens {
            // starts 0 ..= n - window; a shard shorter than one window contributes none
            if n >= window as u64 {
                total += n - window as u64 + 1;
            }
            cum.push(total);
        }
        if total == 0 {
            return Err(Error(format!(
                "no shard holds a full window of {window} tokens (context + 1); shard sizes: \
                 {shard_tokens:?}. Use a shorter context or more data."
            )));
        }
        Ok(Sampler { seed, window, cum })
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn window(&self) -> usize {
        self.window
    }

    /// Number of distinct windows.
    pub fn num_windows(&self) -> u64 {
        self.cum.last().copied().unwrap_or(0)
    }

    /// (shard index, start offset) of row `k` of step `step`.
    pub fn position(&self, step: u64, k: u64) -> (usize, u64) {
        let r = splitmix64(splitmix64(splitmix64(self.seed) ^ step) ^ k);
        let total = self.num_windows();
        let idx = ((r as u128 * total as u128) >> 64) as u64;
        // first shard whose cumulative count exceeds idx
        let shard = self.cum.partition_point(|&c| c <= idx);
        let before = if shard == 0 { 0 } else { self.cum[shard - 1] };
        (shard, idx - before)
    }

    /// Rows `k0 .. k0 + rows` of step `step` as inputs and targets, each `[rows, window - 1]`.
    pub fn batch(
        &self,
        data: &SplitData,
        step: u64,
        k0: u64,
        rows: usize,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        let t = self.window - 1;
        let (mut x, mut y) = (Vec::with_capacity(rows * t), Vec::with_capacity(rows * t));
        let mut buf = Vec::with_capacity(self.window);
        for r in 0..rows as u64 {
            let (shard, off) = self.position(step, k0 + r);
            buf.clear();
            data.read(shard, off, self.window, &mut buf)?;
            x.extend(buf[..t].iter().map(|&v| v as usize));
            y.extend(buf[1..].iter().map(|&v| v as usize));
        }
        Ok((x, y))
    }
}
