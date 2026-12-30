//! Weight-only quantization for CPU inference: symmetric per-group INT8 and INT4 matrices.
//!
//! A [`QMatrix`] holds a weight matrix W of shape `[rows, cols]` = `[outputs, inputs]` (the
//! PyTorch `nn.Linear` orientation; `y = x · Wᵀ`). Each row is cut into groups of
//! [`QuantFormat::group_size`] consecutive input columns (the last group may be shorter), and every
//! group has one f32 scale:
//!
//! ```text
//! s = max |w| over the group / qmax        qmax = 127 (INT8) or 7 (INT4)
//! q = clamp(round(w / s), -qmax, qmax)     round half away from zero; q = 0 when s = 0
//! w ≈ q · s                                (the dequantized value, one f32 multiply)
//! ```
//!
//! Symmetric (no zero point): weights of a trained transformer are centred on zero, and without
//! an offset the kernel needs one multiply per weight and nothing else. INT8 uses [-127, 127] and
//! INT4 [-7, 7], so both ranges are symmetric and `-qmax ..= qmax` holds every code; INT4 is stored
//! offset by 8 in a nibble (1..=15; 0 is never written and is rejected on load).
//!
//! # Why group size 32 (64 allowed) and f32 scales
//!
//! Smaller groups follow the weights' local range more closely; at INT4 that is most of the
//! accuracy. 32 is the common choice for 4-bit weights (llama.cpp's `Q4_0`/`Q8_0` use 32). A
//! scale costs 32 bits per group: 1 extra bit per weight at group 32, 0.5 at 64. f16 scales would
//! halve that, but an f16 scale is itself rounded (about 3 decimal digits, and tiny groups
//! underflow below 6e-5), which adds a second error on top of the weight rounding and a second
//! format to the reference. With f32 scales the dequantized value is exactly `q · s` computed in
//! f32, which is what makes the bit-exact test against an f32 model possible (see below). Bits per
//! weight, scales included: INT8 g32 9.0, INT8 g64 8.5, INT4 g32 5.0, INT4 g64 4.5.
//!
//! # Numerics of the kernels
//!
//! [`kernels::qmatmul`](crate::kernels::qmatmul) computes `out[i, j] = Σ_c x[i, c] · (q[j, c] · s)`
//! with each weight dequantized to f32 first (`q · s`, one rounding) and the products accumulated
//! from 0.0 in c order with the f32 matmul kernels' multiply-add (fused or not, see
//! [`kernels::fused_multiply_add`](crate::kernels::fused_multiply_add)). That is exactly the
//! arithmetic of `kernels::matmul` on the dequantized matrix, so a quantized model gives the same
//! bits as an f32 model holding the dequantized weights. Activations stay f32: this is weight-only
//! quantization, which on a CPU decode step (one row, every weight read once) is a memory-bandwidth
//! saving: 1 byte (INT8) or half a byte (INT4) read per weight instead of 4.
//!
//! # Layout
//!
//! In memory, rows are grouped into panels of [`PANEL`] (16) rows, the kernel's register tile
//! width. Within a panel the codes are interleaved by column, so one step of the kernel loads the
//! 16 codes of one input column in one go: INT8 `data[p][c][lane]` (16 bytes per column), INT4
//! `data[p][c][b]` with lane b in the low nibble and lane b + 8 in the high nibble (8 bytes per
//! column). Scales are `scales[p][group][lane]`. The rows past `rows` in the last panel are zero
//! (code 0, scale 0) and are never written to an output.
//!
//! Files use a plain, kernel-independent layout instead ([`QMatrix::to_storage`]): INT8 codes as
//! `[rows, cols]` i8, INT4 as `[rows, ceil(cols / 2)]` bytes with column 2i in the low nibble and
//! 2i + 1 in the high nibble (each code + 8; an odd last column pads the high nibble with 8, a
//! zero), scales as `[rows, groups]` f32. Loading repacks into panels.

use std::fmt;

/// Rows per panel (the kernel tile's width).
pub const PANEL: usize = 16;

/// The group sizes [`QuantFormat`] accepts.
pub const GROUP_SIZES: &[usize] = &[32, 64];

/// Bits per weight code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bits {
    /// Codes in [-127, 127], one byte each.
    Int8,
    /// Codes in [-7, 7], two per byte.
    Int4,
}

impl Bits {
    /// `Int8` for 8, `Int4` for 4, `None` otherwise.
    pub fn from_bits(n: u32) -> Option<Bits> {
        match n {
            8 => Some(Bits::Int8),
            4 => Some(Bits::Int4),
            _ => None,
        }
    }

    /// 8 or 4.
    pub fn bits(self) -> u32 {
        match self {
            Bits::Int8 => 8,
            Bits::Int4 => 4,
        }
    }

    /// The largest code magnitude: 127 or 7.
    pub fn qmax(self) -> i32 {
        match self {
            Bits::Int8 => 127,
            Bits::Int4 => 7,
        }
    }
}

/// Bits per code and the number of input columns sharing one scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuantFormat {
    pub bits: Bits,
    /// One of [`GROUP_SIZES`].
    pub group_size: usize,
}

impl QuantFormat {
    /// `bits` with the default group size 32.
    pub fn new(bits: Bits) -> QuantFormat {
        QuantFormat {
            bits,
            group_size: 32,
        }
    }

    /// An error unless the group size is one of [`GROUP_SIZES`].
    pub fn validate(&self) -> Result<(), QuantError> {
        if GROUP_SIZES.contains(&self.group_size) {
            Ok(())
        } else {
            Err(QuantError(format!(
                "group size {} is not supported (use one of {GROUP_SIZES:?})",
                self.group_size
            )))
        }
    }

    /// Bits per weight in a file, scales included, for a matrix with `cols` input columns.
    pub fn bits_per_weight(&self, cols: usize) -> f64 {
        if cols == 0 {
            return 0.0;
        }
        let groups = cols.div_ceil(self.group_size);
        let code_bytes = match self.bits {
            Bits::Int8 => cols,
            Bits::Int4 => cols.div_ceil(2),
        };
        (8 * code_bytes + 32 * groups) as f64 / cols as f64
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "INT{} g{}", self.bits.bits(), self.group_size)
    }
}

/// Why a matrix could not be quantized or loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantError(pub String);

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for QuantError {}

/// A quantized `[rows, cols]` weight matrix in the kernel's panel layout (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct QMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) format: QuantFormat,
    /// ceil(cols / group_size)
    pub(crate) groups: usize,
    /// Codes, panel layout.
    pub(crate) data: Vec<u8>,
    /// Scales, `[panel][group][lane]`.
    pub(crate) scales: Vec<f32>,
}

/// The code for `w` with scale `s` (see the module docs).
fn code(w: f32, s: f32, qmax: i32) -> i32 {
    if s == 0.0 {
        return 0;
    }
    // |w| <= amax and s = amax / qmax, so |w / s| <= qmax up to rounding; the clamp covers that
    ((w / s).round() as i32).clamp(-qmax, qmax)
}

impl QMatrix {
    /// Quantize a row-major `[rows, cols]` matrix (`w[r * cols + c]`, outputs by inputs).
    ///
    /// Errors on a wrong length, an unsupported group size, or a NaN / infinite weight (a scale
    /// would be meaningless).
    pub fn quantize(
        w: &[f32],
        rows: usize,
        cols: usize,
        format: QuantFormat,
    ) -> Result<QMatrix, QuantError> {
        Self::quantize_with(rows, cols, format, w.len(), |r, c| w[r * cols + c])
    }

    /// Quantize the transpose of a row-major `[cols, rows]` matrix: `w` is `[in, out]` (the
    /// `x @ W` orientation ferrite's `Linear` uses), the result is `[out, in]` with groups along
    /// the input dimension.
    pub fn quantize_transposed(
        w: &[f32],
        inputs: usize,
        outputs: usize,
        format: QuantFormat,
    ) -> Result<QMatrix, QuantError> {
        Self::quantize_with(outputs, inputs, format, w.len(), |r, c| w[c * outputs + r])
    }

    fn quantize_with(
        rows: usize,
        cols: usize,
        format: QuantFormat,
        len: usize,
        at: impl Fn(usize, usize) -> f32,
    ) -> Result<QMatrix, QuantError> {
        format.validate()?;
        let want = rows
            .checked_mul(cols)
            .ok_or_else(|| QuantError(format!("[{rows}, {cols}] overflows")))?;
        if len != want {
            return Err(QuantError(format!(
                "{len} values for a [{rows}, {cols}] matrix"
            )));
        }
        let mut m = QMatrix::zeros(rows, cols, format);
        let (gs, qmax) = (format.group_size, format.bits.qmax());
        for r in 0..rows {
            for g in 0..m.groups {
                let (c0, c1) = (g * gs, ((g + 1) * gs).min(cols));
                let mut amax = 0.0f32;
                for c in c0..c1 {
                    let v = at(r, c);
                    if !v.is_finite() {
                        return Err(QuantError(format!(
                            "weight [{r}, {c}] is {v}; only finite weights can be quantized"
                        )));
                    }
                    amax = amax.max(v.abs());
                }
                let s = amax / qmax as f32;
                m.set_scale(r, g, s);
                for c in c0..c1 {
                    m.set_code(r, c, code(at(r, c), s, qmax));
                }
            }
        }
        Ok(m)
    }

    /// All codes 0, all scales 0 (padding included): the starting point for filling.
    fn zeros(rows: usize, cols: usize, format: QuantFormat) -> QMatrix {
        let panels = rows.div_ceil(PANEL);
        let groups = cols.div_ceil(format.group_size);
        let data = match format.bits {
            Bits::Int8 => vec![0u8; panels * cols * PANEL],
            // code 0 is nibble 8: 0x88 holds two zeros
            Bits::Int4 => vec![0x88u8; panels * cols * PANEL / 2],
        };
        QMatrix {
            rows,
            cols,
            format,
            groups,
            data,
            scales: vec![0.0; panels * groups * PANEL],
        }
    }

    fn set_scale(&mut self, r: usize, g: usize, s: f32) {
        let (p, lane) = (r / PANEL, r % PANEL);
        self.scales[(p * self.groups + g) * PANEL + lane] = s;
    }

    /// Store code `q` (already in range) for element (r, c).
    fn set_code(&mut self, r: usize, c: usize, q: i32) {
        let (p, lane) = (r / PANEL, r % PANEL);
        match self.format.bits {
            Bits::Int8 => self.data[(p * self.cols + c) * PANEL + lane] = q as i8 as u8,
            Bits::Int4 => {
                let i = (p * self.cols + c) * (PANEL / 2) + lane % 8;
                let nib = (q + 8) as u8;
                let b = &mut self.data[i];
                *b = if lane < 8 {
                    (*b & 0xF0) | nib
                } else {
                    (*b & 0x0F) | (nib << 4)
                };
            }
        }
    }

    /// Rows (outputs).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns (inputs).
    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn format(&self) -> QuantFormat {
        self.format
    }

    /// Scale groups per row: ceil(cols / group_size).
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// The code of element (r, c), in `-qmax ..= qmax`.
    pub fn code(&self, r: usize, c: usize) -> i32 {
        assert!(r < self.rows && c < self.cols, "QMatrix::code out of range");
        let (p, lane) = (r / PANEL, r % PANEL);
        match self.format.bits {
            Bits::Int8 => self.data[(p * self.cols + c) * PANEL + lane] as i8 as i32,
            Bits::Int4 => {
                let b = self.data[(p * self.cols + c) * (PANEL / 2) + lane % 8];
                let nib = if lane < 8 { b & 0x0F } else { b >> 4 };
                nib as i32 - 8
            }
        }
    }

    /// The scale of row r's group g.
    pub fn scale(&self, r: usize, g: usize) -> f32 {
        assert!(
            r < self.rows && g < self.groups,
            "QMatrix::scale out of range"
        );
        self.scales[((r / PANEL) * self.groups + g) * PANEL + r % PANEL]
    }

    /// The dequantized element (r, c): `code · scale` in f32, the value every kernel uses.
    pub fn value(&self, r: usize, c: usize) -> f32 {
        self.code(r, c) as f32 * self.scale(r, c / self.format.group_size)
    }

    /// Row r dequantized into `out` (`cols` long): an embedding lookup.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols, "dequantize_row: out is not cols long");
        let gs = self.format.group_size;
        for (c, o) in out.iter_mut().enumerate() {
            *o = self.code(r, c) as f32 * self.scale(r, c / gs);
        }
    }

    /// The whole matrix dequantized, row-major `[rows, cols]` (the reference the kernels match).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        if self.cols > 0 {
            for (r, row) in out.chunks_mut(self.cols).enumerate() {
                self.dequantize_row(r, row);
            }
        }
        out
    }

    /// Bytes this matrix takes in a file (codes and scales).
    pub fn storage_bytes(&self) -> usize {
        let code_bytes = match self.format.bits {
            Bits::Int8 => self.rows * self.cols,
            Bits::Int4 => self.rows * self.cols.div_ceil(2),
        };
        code_bytes + 4 * self.rows * self.groups
    }

    /// The file layout (see the module docs): `(codes, scales)`, codes `[rows, cols]` bytes
    /// (INT8, two's complement) or `[rows, ceil(cols / 2)]` (INT4, packed), scales `[rows, groups]`.
    pub fn to_storage(&self) -> (Vec<u8>, Vec<f32>) {
        let mut codes = Vec::with_capacity(self.storage_bytes());
        for r in 0..self.rows {
            match self.format.bits {
                Bits::Int8 => {
                    codes.extend((0..self.cols).map(|c| self.code(r, c) as i8 as u8));
                }
                Bits::Int4 => {
                    for c in (0..self.cols).step_by(2) {
                        let lo = (self.code(r, c) + 8) as u8;
                        let hi = if c + 1 < self.cols {
                            (self.code(r, c + 1) + 8) as u8
                        } else {
                            8
                        };
                        codes.push(lo | (hi << 4));
                    }
                }
            }
        }
        let mut scales = Vec::with_capacity(self.rows * self.groups);
        for r in 0..self.rows {
            scales.extend((0..self.groups).map(|g| self.scale(r, g)));
        }
        (codes, scales)
    }

    /// Rebuild from the file layout ([`QMatrix::to_storage`]). Checks the lengths, that every
    /// code is in range (INT8 -128 and the INT4 nibble 0 are never written) and that every scale
    /// is finite and not negative.
    pub fn from_storage(
        rows: usize,
        cols: usize,
        format: QuantFormat,
        codes: &[u8],
        scales: &[f32],
    ) -> Result<QMatrix, QuantError> {
        format.validate()?;
        let mut m = QMatrix::zeros(rows, cols, format);
        let per_row = match format.bits {
            Bits::Int8 => cols,
            Bits::Int4 => cols.div_ceil(2),
        };
        let want_codes = rows.checked_mul(per_row);
        let want_scales = rows.checked_mul(m.groups);
        if want_codes != Some(codes.len()) || want_scales != Some(scales.len()) {
            return Err(QuantError(format!(
                "a [{rows}, {cols}] {format} matrix needs {} code bytes and {} scales, got {} and {}",
                rows.saturating_mul(per_row),
                rows.saturating_mul(m.groups),
                codes.len(),
                scales.len()
            )));
        }
        let qmax = format.bits.qmax();
        let check = |q: i32, r: usize, c: usize| {
            if (-qmax..=qmax).contains(&q) {
                Ok(q)
            } else {
                Err(QuantError(format!(
                    "code {q} at [{r}, {c}] is outside [-{qmax}, {qmax}]"
                )))
            }
        };
        for r in 0..rows {
            let row = &codes[r * per_row..(r + 1) * per_row];
            match format.bits {
                Bits::Int8 => {
                    for (c, &b) in row.iter().enumerate() {
                        let q = check(b as i8 as i32, r, c)?;
                        m.set_code(r, c, q);
                    }
                }
                Bits::Int4 => {
                    for (i, &b) in row.iter().enumerate() {
                        let c = 2 * i;
                        m.set_code(r, c, check((b & 0x0F) as i32 - 8, r, c)?);
                        let hi = (b >> 4) as i32 - 8;
                        if c + 1 < cols {
                            m.set_code(r, c + 1, check(hi, r, c + 1)?);
                        } else if hi != 0 {
                            return Err(QuantError(format!(
                                "row {r}: the padding nibble after the last column is not zero"
                            )));
                        }
                    }
                }
            }
            for g in 0..m.groups {
                let s = scales[r * m.groups + g];
                if !(s.is_finite() && s >= 0.0) {
                    return Err(QuantError(format!(
                        "scale [{r}, {g}] is {s}; scales must be finite and >= 0"
                    )));
                }
                m.set_scale(r, g, s);
            }
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn round_to_nearest_error_is_at_most_half_a_step() {
        for bits in [Bits::Int8, Bits::Int4] {
            for gs in [32, 64] {
                // odd sizes: a partial last group and a partial last panel
                let (rows, cols) = (37, 100);
                let mut w = data(rows * cols, 3);
                // a few large outliers and an all-zero group
                w[5] = 9.0;
                w[cols + 17] = -4.0;
                w[2 * cols..2 * cols + 32].fill(0.0);
                let f = QuantFormat {
                    bits,
                    group_size: gs,
                };
                let q = QMatrix::quantize(&w, rows, cols, f).unwrap();
                let d = q.dequantize();
                for r in 0..rows {
                    for c in 0..cols {
                        let s = q.scale(r, c / gs);
                        let g0 = (c / gs) * gs;
                        let amax = w[r * cols + g0..r * cols + (g0 + gs).min(cols)]
                            .iter()
                            .fold(0.0f32, |a, v| a.max(v.abs()));
                        assert_eq!(s, amax / bits.qmax() as f32);
                        let err = (w[r * cols + c] - d[r * cols + c]).abs();
                        assert!(
                            err <= 0.5 * s
                                + s * bits.qmax() as f32 * f32::EPSILON
                                + amax * f32::EPSILON,
                            "{f} [{r},{c}]: {} -> {} (scale {s})",
                            w[r * cols + c],
                            d[r * cols + c]
                        );
                        assert!(q.code(r, c).abs() <= bits.qmax());
                    }
                }
                // the zero group stays exactly zero
                assert!(d[2 * cols..2 * cols + 32].iter().all(|&v| v == 0.0));
                // the group maximum is represented exactly up to one rounding of q·s
                assert_eq!(q.code(0, 5), bits.qmax());
            }
        }
    }

    #[test]
    fn grid_values_quantize_exactly_and_ties_round_away_from_zero() {
        // values on the grid s·q come back exactly
        let s = 0.25f32;
        let mut w: Vec<f32> = (-7..=7).map(|q| q as f32 * s).collect();
        w.resize(32, 0.0);
        w[31] = 7.0 * s; // keeps amax = 1.75 -> s = 0.25
        let q = QMatrix::quantize(&w, 1, 32, QuantFormat::new(Bits::Int4)).unwrap();
        assert_eq!(q.scale(0, 0), 0.25);
        assert_eq!(q.dequantize(), w);
        // 0.125 / 0.25 = 0.5 rounds to 1, -0.375 / 0.25 = -1.5 to -2
        let mut t = vec![0.125f32, -0.375, 1.75];
        t.resize(32, 0.0);
        let q = QMatrix::quantize(&t, 1, 32, QuantFormat::new(Bits::Int4)).unwrap();
        assert_eq!((q.code(0, 0), q.code(0, 1), q.code(0, 2)), (1, -2, 7));
    }

    #[test]
    fn transposed_quantization_matches_quantizing_the_transpose() {
        let (k, n) = (70, 20);
        let w = data(k * n, 9); // [in, out]
        let mut wt = vec![0.0f32; k * n];
        for i in 0..k {
            for j in 0..n {
                wt[j * k + i] = w[i * n + j];
            }
        }
        let f = QuantFormat::new(Bits::Int8);
        assert_eq!(
            QMatrix::quantize_transposed(&w, k, n, f).unwrap(),
            QMatrix::quantize(&wt, n, k, f).unwrap()
        );
    }

    #[test]
    fn storage_round_trips_and_rejects_bad_files() {
        for bits in [Bits::Int8, Bits::Int4] {
            for cols in [64, 65] {
                let f = QuantFormat {
                    bits,
                    group_size: 32,
                };
                let q = QMatrix::quantize(&data(19 * cols, 4), 19, cols, f).unwrap();
                let (codes, scales) = q.to_storage();
                assert_eq!(codes.len() + 4 * scales.len(), q.storage_bytes());
                let back = QMatrix::from_storage(19, cols, f, &codes, &scales).unwrap();
                assert_eq!(back, q);
                assert!(QMatrix::from_storage(19, cols, f, &codes[1..], &scales).is_err());
                let mut bad = scales.clone();
                bad[3] = f32::NAN;
                assert!(QMatrix::from_storage(19, cols, f, &codes, &bad).is_err());
                let mut bad = codes.clone();
                match bits {
                    Bits::Int8 => bad[0] = 0x80,  // -128
                    Bits::Int4 => bad[0] &= 0xF0, // low nibble 0 = code -8
                }
                assert!(QMatrix::from_storage(19, cols, f, &bad, &scales).is_err());
            }
        }
    }

    #[test]
    fn rejects_non_finite_weights_bad_shapes_and_group_sizes() {
        let mut w = data(64, 1);
        w[10] = f32::INFINITY;
        assert!(QMatrix::quantize(&w, 1, 64, QuantFormat::new(Bits::Int8)).is_err());
        assert!(QMatrix::quantize(&w[..63], 1, 64, QuantFormat::new(Bits::Int8)).is_err());
        let f = QuantFormat {
            bits: Bits::Int8,
            group_size: 48,
        };
        assert!(QMatrix::quantize(&data(64, 1), 1, 64, f).is_err());
        assert_eq!(QuantFormat::new(Bits::Int4).bits_per_weight(768), 5.0);
        assert_eq!(QuantFormat::new(Bits::Int8).bits_per_weight(768), 9.0);
    }
}
