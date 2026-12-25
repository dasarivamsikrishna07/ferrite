//! Supervised fine-tuning rows: a prompt and a response packed into one fixed-length training row
//! whose loss covers only the response.
//!
//! A row is the token sequence `prompt ++ response (++ eos)`, cut to `t + 1` tokens. As in
//! pre-training, the inputs are the first `t` tokens and the target of position `i` is token
//! `i + 1`. Targets that are prompt tokens get [`IGNORE_INDEX`], so
//! [`Gpt::loss_masked`](crate::Gpt::loss_masked) averages the cross-entropy over response tokens
//! only: the model is trained to produce the answer, not to reproduce the question. Rows shorter
//! than `t` are padded (input `pad`, target [`IGNORE_INDEX`]); padding never counts either.
//!
//! The mean is per batch over supervised tokens (PyTorch's `ignore_index` with
//! `reduction="mean"`), so a row with a long response weighs more than one with a short response.

/// The target value of positions that do not count in the loss (PyTorch's `-100`).
pub const IGNORE_INDEX: usize = usize::MAX;

/// One training row of length `t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SftRow {
    pub ids: Vec<usize>,
    /// Next-token targets; [`IGNORE_INDEX`] for prompt and padding positions.
    pub targets: Vec<usize>,
}

impl SftRow {
    /// Number of targets that count in the loss.
    pub fn supervised(&self) -> usize {
        self.targets.iter().filter(|&&t| t != IGNORE_INDEX).count()
    }
}

/// Build a row of length `t` from `prompt` and `response` token ids (`eos`, if given, is appended
/// after the response so the model learns to stop). `pad` fills inputs past the end.
///
/// Returns `None` when no response token survives the cut to `t + 1` tokens (a prompt of `t` or
/// more tokens, or an empty response without `eos`): such a row would contribute nothing but a
/// NaN batch if it were alone.
///
/// # Panics
/// If `t == 0`.
pub fn sft_row(
    prompt: &[usize],
    response: &[usize],
    eos: Option<usize>,
    t: usize,
    pad: usize,
) -> Option<SftRow> {
    assert!(t > 0, "sft_row needs t >= 1");
    let mut seq: Vec<usize> = prompt.iter().chain(response).copied().collect();
    seq.extend(eos);
    seq.truncate(t + 1);
    let mut ids = vec![pad; t];
    let mut targets = vec![IGNORE_INDEX; t];
    for (i, pair) in seq.windows(2).enumerate() {
        ids[i] = pair[0];
        // the target of position i is token i + 1: supervised if that token is past the prompt
        if i + 1 >= prompt.len() {
            targets[i] = pair[1];
        }
    }
    let row = SftRow { ids, targets };
    (row.supervised() > 0).then_some(row)
}

/// Concatenate rows into `[B, T]` inputs and targets for [`Gpt::loss_masked`](crate::Gpt::loss_masked).
pub fn batch(rows: &[&SftRow]) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for r in rows {
        x.extend_from_slice(&r.ids);
        y.extend_from_slice(&r.targets);
    }
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: usize = IGNORE_INDEX;

    #[test]
    fn prompt_targets_are_masked_and_padding_ignored() {
        // seq = 10 11 12 | 20 21 | 99 (eos), t = 8
        let r = sft_row(&[10, 11, 12], &[20, 21], Some(99), 8, 0).unwrap();
        assert_eq!(r.ids, [10, 11, 12, 20, 21, 0, 0, 0]);
        assert_eq!(r.targets, [I, I, 20, 21, 99, I, I, I]);
        assert_eq!(r.supervised(), 3);
    }

    #[test]
    fn truncation_keeps_t_plus_one_tokens() {
        let r = sft_row(&[1, 2], &[3, 4, 5, 6, 7], None, 4, 0).unwrap();
        assert_eq!(r.ids, [1, 2, 3, 4]);
        assert_eq!(r.targets, [I, 3, 4, 5]);
    }

    #[test]
    fn no_response_left_is_none() {
        assert!(sft_row(&[1, 2, 3, 4], &[5], None, 3, 0).is_none());
        assert!(sft_row(&[1, 2], &[], None, 8, 0).is_none());
        // the prompt exactly fills the inputs: the first response token is still a target
        let r = sft_row(&[1, 2, 3], &[4], None, 3, 0).unwrap();
        assert_eq!(r.targets, [I, I, 4]);
        // with eos an empty response still teaches the model to stop
        let r = sft_row(&[1, 2], &[], Some(9), 8, 0).unwrap();
        assert_eq!(r.supervised(), 1);
    }

    #[test]
    fn empty_prompt_supervises_every_predicted_token() {
        let r = sft_row(&[], &[5, 6, 7], None, 4, 0).unwrap();
        assert_eq!(r.targets, [6, 7, I, I]);
    }

    #[test]
    fn batch_concatenates_rows() {
        let a = sft_row(&[1], &[2], None, 2, 0).unwrap();
        let b = sft_row(&[3], &[4, 5], None, 2, 0).unwrap();
        let (x, y) = batch(&[&a, &b]);
        assert_eq!(x, [1, 0, 3, 4]);
        assert_eq!(y, [2, I, 4, 5]);
    }
}
