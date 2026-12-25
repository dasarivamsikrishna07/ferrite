//! Dynamic loss scaling for mixed-precision (fp16) training (milestone M8).
//!
//! With `ferrite_core::MatmulPrecision::F16`, every gradient that enters a matmul's backward is
//! rounded to fp16. Gradients of a mean loss are small (a logit's gradient is about
//! `p / (batch · tokens)`), and fp16 flushes everything below 2⁻²⁴ ≈ 6e-8 to zero. Loss scaling
//! multiplies the loss by a factor `S` before `backward`, so every gradient is `S` times larger
//! while it is in flight, and divides the accumulated (f32) gradients by `S` before the optimizer
//! sees them ([`crate::clip_grad_norm_scaled`] does that together with clipping).
//!
//! Too large an `S` overflows fp16 (65,504) somewhere in the backward pass, which shows up as an
//! infinity or a NaN in the gradients. The dynamic rule (as in PyTorch's `GradScaler`, Micikevicius
//! et al. 2018, "Mixed Precision Training"):
//!
//! - start at `init` (default 2¹⁶);
//! - if the gradients are not finite: **skip the step** (weights, moments and the Adam step
//!   counter untouched, as the non-finite-gradient protection always did) and halve `S`;
//! - after `growth_interval` consecutive finite steps (default 2000): double `S`.
//!
//! `S` is kept between [`LossScaler::MIN_SCALE`] (1: scaling below 1 only adds underflow) and
//! [`LossScaler::MAX_SCALE`] (2²⁴). Every value is a power of two, so scaling and unscaling are
//! exact in f32 (no rounding beyond what fp16 itself does). A non-finite step at the floor is no
//! longer an overflow the scaler can fix ([`LossScaler::at_floor`]): the trainer then counts it as
//! a genuinely non-finite step (toward `max_skips`).
//!
//! The state (scale and clean-step count) is two numbers, saved in checkpoints with
//! [`LossScaler::encode`] so a resumed run continues bit-identically.

/// The dynamic loss scale and its update rule (see the [module docs](self)).
#[derive(Clone, Debug, PartialEq)]
pub struct LossScaler {
    scale: f32,
    growth_interval: u64,
    /// Consecutive finite steps since the scale last changed.
    clean: u64,
}

/// What [`LossScaler::update`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleChange {
    /// Finite gradients; the scale is unchanged.
    Kept,
    /// Finite gradients for `growth_interval` steps in a row: the scale doubled.
    Grew,
    /// Non-finite gradients: the scale halved (the step must be skipped).
    Halved,
    /// Non-finite gradients at [`LossScaler::MIN_SCALE`]: the scale cannot go lower.
    AtFloor,
}

impl LossScaler {
    /// The default initial scale, 2¹⁶ (PyTorch's `GradScaler` default).
    pub const DEFAULT_INIT: f32 = 65_536.0;
    /// The default number of finite steps before the scale doubles (PyTorch's default).
    pub const DEFAULT_GROWTH_INTERVAL: u64 = 2000;
    /// The smallest scale, 1.
    pub const MIN_SCALE: f32 = 1.0;
    /// The largest scale, 2²⁴.
    pub const MAX_SCALE: f32 = 16_777_216.0;

    /// A scaler starting at `init` (a power of two in `[MIN_SCALE, MAX_SCALE]`), doubling after
    /// `growth_interval` (≥ 1) finite steps.
    pub fn new(init: f32, growth_interval: u64) -> Result<LossScaler, String> {
        if !is_valid_scale(init) {
            return Err(format!(
                "loss scale {init} must be a power of two between {} and {}",
                Self::MIN_SCALE,
                Self::MAX_SCALE
            ));
        }
        if growth_interval == 0 {
            return Err("loss scale growth interval must be at least 1".into());
        }
        Ok(LossScaler {
            scale: init,
            growth_interval,
            clean: 0,
        })
    }

    /// The current scale `S`: multiply the loss by it before `backward`.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Consecutive finite steps since the scale last changed.
    pub fn clean_steps(&self) -> u64 {
        self.clean
    }

    /// The growth interval this scaler was made with.
    pub fn growth_interval(&self) -> u64 {
        self.growth_interval
    }

    /// Whether the scale is at its floor, so a non-finite step cannot be blamed on it.
    pub fn at_floor(&self) -> bool {
        self.scale <= Self::MIN_SCALE
    }

    /// Record one step's outcome: `finite` is whether its gradients were all finite (a skipped
    /// step is `false`). Returns what happened to the scale.
    pub fn update(&mut self, finite: bool) -> ScaleChange {
        if !finite {
            self.clean = 0;
            if self.at_floor() {
                return ScaleChange::AtFloor;
            }
            self.scale = (self.scale * 0.5).max(Self::MIN_SCALE);
            return ScaleChange::Halved;
        }
        self.clean += 1;
        if self.clean >= self.growth_interval {
            self.clean = 0;
            if self.scale < Self::MAX_SCALE {
                self.scale = (self.scale * 2.0).min(Self::MAX_SCALE);
                return ScaleChange::Grew;
            }
        }
        ScaleChange::Kept
    }

    /// The state as text for a checkpoint: `<scale bits>:<clean steps>` (the scale's exact f32
    /// bits, so the round trip is exact). The growth interval is configuration, not state.
    pub fn encode(&self) -> String {
        format!("{}:{}", self.scale.to_bits(), self.clean)
    }

    /// Restore the state written by [`LossScaler::encode`] into this scaler (its growth interval
    /// is kept). Errors on malformed text or an invalid scale, changing nothing.
    pub fn restore(&mut self, s: &str) -> Result<(), String> {
        let bad = || format!("loss scaler state {s:?}: expected `<scale bits>:<clean steps>`");
        let (a, b) = s.split_once(':').ok_or_else(bad)?;
        let scale = f32::from_bits(a.parse().map_err(|_| bad())?);
        let clean: u64 = b.parse().map_err(|_| bad())?;
        if !is_valid_scale(scale) {
            return Err(format!("loss scaler state {s:?}: invalid scale {scale}"));
        }
        self.scale = scale;
        self.clean = clean;
        Ok(())
    }
}

fn is_valid_scale(s: f32) -> bool {
    s.is_finite()
        && (LossScaler::MIN_SCALE..=LossScaler::MAX_SCALE).contains(&s)
        && s.to_bits() & 0x007f_ffff == 0 // a power of two: no mantissa bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_on_overflow_and_grows_after_clean_steps() {
        let mut s = LossScaler::new(1024.0, 3).unwrap();
        assert_eq!(s.scale(), 1024.0);
        assert_eq!(s.update(true), ScaleChange::Kept);
        assert_eq!(s.update(true), ScaleChange::Kept);
        assert_eq!(s.clean_steps(), 2);
        // an overflow resets the clean count and halves
        assert_eq!(s.update(false), ScaleChange::Halved);
        assert_eq!((s.scale(), s.clean_steps()), (512.0, 0));
        assert_eq!(s.update(false), ScaleChange::Halved);
        assert_eq!(s.scale(), 256.0);
        // three clean steps double it, then the count restarts
        assert_eq!(s.update(true), ScaleChange::Kept);
        assert_eq!(s.update(true), ScaleChange::Kept);
        assert_eq!(s.update(true), ScaleChange::Grew);
        assert_eq!((s.scale(), s.clean_steps()), (512.0, 0));
        for _ in 0..2 {
            assert_eq!(s.update(true), ScaleChange::Kept);
        }
        assert_eq!(s.update(true), ScaleChange::Grew);
        assert_eq!(s.scale(), 1024.0);
    }

    #[test]
    fn clamped_to_its_range() {
        let mut s = LossScaler::new(2.0, 1).unwrap();
        assert!(!s.at_floor());
        assert_eq!(s.update(false), ScaleChange::Halved);
        assert!(s.at_floor());
        assert_eq!(s.update(false), ScaleChange::AtFloor);
        assert_eq!(s.scale(), 1.0);
        let mut s = LossScaler::new(LossScaler::MAX_SCALE, 1).unwrap();
        assert_eq!(s.update(true), ScaleChange::Kept, "at the ceiling");
        assert_eq!(s.scale(), LossScaler::MAX_SCALE);
        assert_eq!(s.clean_steps(), 0);
        // from the default, 16 overflows reach the floor
        let mut s = LossScaler::new(LossScaler::DEFAULT_INIT, 2000).unwrap();
        for _ in 0..16 {
            assert_eq!(s.update(false), ScaleChange::Halved);
        }
        assert_eq!(s.update(false), ScaleChange::AtFloor);
    }

    #[test]
    fn invalid_settings_are_errors() {
        for bad in [0.0, -2.0, 3.0, 0.5, f32::INFINITY, f32::NAN, 2f32.powi(25)] {
            assert!(LossScaler::new(bad, 10).is_err(), "{bad}");
        }
        assert!(LossScaler::new(8.0, 0).is_err());
        assert!(LossScaler::new(1.0, 1).is_ok());
    }

    #[test]
    fn state_round_trips_exactly() {
        let mut s = LossScaler::new(65_536.0, 5).unwrap();
        s.update(false);
        s.update(true);
        s.update(true);
        let text = s.encode();
        let mut r = LossScaler::new(1.0, 5).unwrap();
        r.restore(&text).unwrap();
        assert_eq!(r, s);
        // and evolves identically afterwards
        for f in [true, true, true, false, true] {
            assert_eq!(r.update(f), s.update(f));
            assert_eq!(r, s);
        }
        for bad in [
            "",
            "1",
            "x:1",
            "1065353216:x",
            "1077936128:0",
            "2143289344:0",
        ] {
            let before = r.clone();
            assert!(r.restore(bad).is_err(), "{bad:?}");
            assert_eq!(r, before, "{bad:?} changed the state");
        }
    }
}
