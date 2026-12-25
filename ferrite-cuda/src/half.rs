//! IEEE 754 binary16 ("half", fp16) as a plain 16-bit value: the element type of the fp16 GEMM
//! operands (milestone M8, mixed precision).
//!
//! Device-independent: the host conversions here are the reference the GPU conversion kernel
//! (`ferrite_to_f16`, PTX `cvt.rn.f16.f32`) is tested against, and they are unit-tested on any
//! machine. The format: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
//!
//! | quantity | value |
//! |---|---|
//! | largest finite | 65,504 |
//! | smallest normal | 2⁻¹⁴ ≈ 6.10e-5 |
//! | smallest subnormal | 2⁻²⁴ ≈ 5.96e-8 |
//! | relative precision (ε/2) | 2⁻¹¹ ≈ 4.88e-4 |
//!
//! `f32 → f16` rounds to nearest, ties to even, as the GPU's `cvt.rn` does: values whose
//! magnitude rounds above 65,504 become ±infinity (this is what dynamic loss scaling detects),
//! values below half the smallest subnormal become ±0. `f16 → f32` is exact.

/// One IEEE binary16 value, stored as its bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct F16(u16);

impl F16 {
    /// The largest finite fp16 value, 65,504.
    pub const MAX: f32 = 65_504.0;
    /// The smallest positive normal fp16 value, 2⁻¹⁴.
    pub const MIN_POSITIVE: f32 = 6.103_515_6e-5;

    /// The value with these bits.
    pub const fn from_bits(bits: u16) -> F16 {
        F16(bits)
    }

    /// The bits of the value.
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The nearest fp16 value to `x` (round to nearest, ties to even). Overflow gives ±infinity;
    /// NaN stays NaN (quiet, sign kept).
    pub fn from_f32(x: f32) -> F16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32;
        let man = b & 0x007f_ffff;
        if exp == 0xff {
            return F16(if man == 0 {
                sign | 0x7c00
            } else {
                sign | 0x7e00 | (man >> 13) as u16
            });
        }
        // the fp16 biased exponent of a normal result
        let e = exp - 127 + 15;
        if e >= 0x1f {
            return F16(sign | 0x7c00);
        }
        if e <= 0 {
            // a subnormal result, m · 2⁻²⁴ with m = full >> (14 − e), or zero
            if e < -10 {
                return F16(sign); // below 2⁻²⁵: rounds to zero (f32 subnormals included)
            }
            let full = man | 0x0080_0000;
            let shift = (14 - e) as u32; // 14..=24
            let q = full >> shift;
            let rem = full & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            let q = if rem > half || (rem == half && q & 1 == 1) {
                q + 1 // may carry into the smallest normal (bits 0x0400): still correct
            } else {
                q
            };
            return F16(sign | q as u16);
        }
        let q = ((e as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        // a carry out of the mantissa bumps the exponent; out of exponent 30 it gives infinity
        let q = if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        F16(sign | q as u16)
    }

    /// The exact f32 value.
    pub fn to_f32(self) -> f32 {
        let h = u32::from(self.0);
        let sign = (h & 0x8000) << 16;
        let e = (h >> 10) & 0x1f;
        let m = h & 0x03ff;
        let bits = match (e, m) {
            (0, 0) => sign,
            (0, m) => {
                // subnormal m · 2⁻²⁴: exact in f32
                let v = m as f32 * (1.0 / 16_777_216.0);
                return if sign != 0 { -v } else { v };
            }
            (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
            (e, m) => sign | ((e + 112) << 23) | (m << 13),
        };
        f32::from_bits(bits)
    }

    /// Whether the value is ±infinity or NaN.
    pub fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }
}

/// `x` rounded to fp16 and back: what an f32 value becomes as an fp16 GEMM operand.
pub fn round_to_f16(x: f32) -> f32 {
    F16::from_f32(x).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        for (x, bits) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65_504.0, 0x7bff),
            (F16::MIN_POSITIVE, 0x0400),
            (5.960_464_5e-8, 0x0001), // 2⁻²⁴, the smallest subnormal
            (f32::INFINITY, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            (1e6, 0x7c00),      // overflow
            (-1e6, 0xfc00),     // overflow
            (1e-9, 0x0000),     // underflow
            (f32::MAX, 0x7c00), // overflow
            (1e-40, 0x0000),    // an f32 subnormal
            (0.333_333_34, 0x3555),
        ] {
            assert_eq!(F16::from_f32(x).to_bits(), bits, "{x:e}");
        }
        assert!(F16::from_f32(f32::NAN).to_f32().is_nan());
        assert!(!F16::from_f32(f32::NAN).is_finite());
        assert!(!F16::from_f32(1e5).is_finite());
        assert!(F16::from_f32(65_504.0).is_finite());
        assert_eq!(F16::from_f32(-f32::NAN).to_bits() & 0x8000, 0x8000);
    }

    #[test]
    fn rounding_is_to_nearest_even() {
        // 1 + 2⁻¹¹ is halfway between 1 and 1 + 2⁻¹⁰: ties to the even mantissa (1)
        assert_eq!(F16::from_f32(1.0 + 2f32.powi(-11)).to_bits(), 0x3c00);
        // 1 + 3·2⁻¹¹ is halfway between 1 + 2⁻¹⁰ (odd) and 1 + 2⁻⁹ (even)
        assert_eq!(F16::from_f32(1.0 + 3.0 * 2f32.powi(-11)).to_bits(), 0x3c02);
        // just above the tie rounds up
        assert_eq!(
            F16::from_f32(f32::from_bits((1.0f32 + 2f32.powi(-11)).to_bits() + 1)).to_bits(),
            0x3c01
        );
        // 65,520 is halfway between 65,504 and 65,536 (= infinity): ties to even, i.e. infinity
        assert_eq!(F16::from_f32(65_519.996).to_bits(), 0x7bff);
        assert_eq!(F16::from_f32(65_520.0).to_bits(), 0x7c00);
        // 2⁻²⁵ is halfway between 0 and 2⁻²⁴: ties to even (0); a bit more rounds up
        assert_eq!(F16::from_f32(2f32.powi(-25)).to_bits(), 0x0000);
        assert_eq!(
            F16::from_f32(f32::from_bits(2f32.powi(-25).to_bits() + 1)).to_bits(),
            0x0001
        );
        // 1.5 · 2⁻²⁴ is halfway between subnormals 1 (odd) and 2 (even)
        assert_eq!(F16::from_f32(1.5 * 2f32.powi(-24)).to_bits(), 0x0002);
        // the largest subnormal rounds up into the smallest normal
        assert_eq!(
            F16::from_f32(F16::MIN_POSITIVE - 2f32.powi(-26)).to_bits(),
            0x0400
        );
    }

    #[test]
    fn every_f16_round_trips_exactly() {
        for bits in 0..=u16::MAX {
            let h = F16::from_bits(bits);
            let x = h.to_f32();
            if x.is_nan() {
                assert!(h.0 & 0x7c00 == 0x7c00 && h.0 & 0x3ff != 0, "{bits:#06x}");
                assert!(F16::from_f32(x).to_f32().is_nan());
                continue;
            }
            assert_eq!(F16::from_f32(x).to_bits(), bits, "{bits:#06x} = {x:e}");
        }
    }

    /// Against a slow reference: the nearest of the two fp16 neighbours, ties to even, over a
    /// sweep of f32 values across the whole fp16 range.
    #[test]
    fn matches_a_nearest_neighbour_reference() {
        // all finite fp16 values in increasing order (positive half; negatives mirror it)
        let pos: Vec<f64> = (0u16..0x7c00)
            .map(|b| F16::from_bits(b).to_f32() as f64)
            .collect();
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // exponents 2⁻²⁶ .. 2¹⁶ with a random mantissa
            let x = f32::from_bits(((s >> 32) as u32 % (42 << 23)) + (101 << 23));
            let got = F16::from_f32(x);
            let xd = x as f64;
            let i = pos.partition_point(|&v| v <= xd);
            let want = if i == pos.len() {
                // above 65,504: infinity unless it rounds down to 65,504 (below 65,520)
                if xd < 65_520.0 { 0x7bff } else { 0x7c00 }
            } else {
                let (lo, hi) = (pos[i - 1], pos[i]);
                let (dl, dh) = (xd - lo, hi - xd);
                if dl < dh || (dl == dh && (i - 1) % 2 == 0) {
                    (i - 1) as u16
                } else {
                    i as u16
                }
            };
            assert_eq!(got.to_bits(), want, "{x:e}");
            assert_eq!(F16::from_f32(-x).to_bits(), want | 0x8000, "{:e}", -x);
        }
    }

    #[test]
    fn round_to_f16_relative_error() {
        for x in [1.0f32, 3.141_592_7, 1234.567, 0.001_234_5, 60_000.0] {
            let r = round_to_f16(x);
            assert!(((r - x) / x).abs() <= 2f32.powi(-11), "{x} -> {r}");
        }
    }
}
