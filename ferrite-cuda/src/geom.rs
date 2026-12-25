//! Index geometry for the broadcasting, reduction and permutation kernels in `ops.cu`.
//!
//! Device-independent (built and unit-tested without the `cuda` feature): each kernel walks its
//! output in row-major order and turns a flat index into source offsets through the `dims` and
//! strides of a [`Geom`]. The functions here build those geometries from tensor shapes, and
//! [`Geom::offsets`] / [`ReduceGeom::sources`] replay the kernels' index arithmetic on the host,
//! so the tests below check it against ferrite-core's CPU ops without a GPU.

use crate::error::{CudaError, Result};

/// The largest tensor rank the kernels handle (GPT attention uses 5: `[B, T, 3, H, D]`).
pub const MAX_DIMS: usize = 8;

/// Kernel geometry, passed to the kernel by value (`struct FerriteGeom` in `ops.cu`).
///
/// - binary ops: output element `i` (row-major over `dims`) reads `a` at `Σ idx·sa` and `b` at
///   `Σ idx·sb`; `ndim == 0` means both operands are read at `i` (equal shapes).
/// - permute: output element `i` reads the source at `Σ idx·sa`.
/// - reduce: see [`ReduceGeom`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Geom {
    /// Number of used entries in the arrays.
    pub ndim: i64,
    /// Output shape (the walked index space).
    pub dims: [i64; MAX_DIMS],
    /// First operand strides (permute: source strides).
    pub sa: [i64; MAX_DIMS],
    /// Second operand strides (reduce: the operand's padded shape).
    pub sb: [i64; MAX_DIMS],
}

fn to_i64(v: usize) -> Result<i64> {
    i64::try_from(v).map_err(|_| CudaError::invalid(format!("size {v} exceeds i64")))
}

fn numel(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| CudaError::invalid(format!("shape {shape:?} overflows usize")))
}

/// Row-major strides of `shape`.
pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn check_rank(n: usize, what: &str) -> Result<()> {
    if n > MAX_DIMS {
        return Err(CudaError::invalid(format!(
            "{what}: rank {n} exceeds the GPU kernels' maximum of {MAX_DIMS}"
        )));
    }
    Ok(())
}

/// `s` padded with leading 1s to rank `n` (`s.len() <= n`).
fn pad(s: &[usize], n: usize) -> Vec<usize> {
    let mut v = vec![1; n - s.len()];
    v.extend_from_slice(s);
    v
}

impl Geom {
    /// Geometry of a broadcasting binary op: `a` (shape `sa`) and `b` (shape `sb`) read through
    /// the output shape `out` (NumPy rules: `out` must be their broadcast shape). Equal shapes use
    /// the direct-index fast path (`ndim == 0`).
    pub fn binary(sa: &[usize], sb: &[usize], out: &[usize]) -> Result<Geom> {
        if sa == out && sb == out {
            return Ok(Geom::default());
        }
        check_rank(out.len(), "binary")?;
        if sa.len() > out.len() || sb.len() > out.len() {
            return Err(CudaError::invalid(format!(
                "binary: {sa:?} and {sb:?} do not broadcast to {out:?}"
            )));
        }
        let mut g = Geom {
            ndim: to_i64(out.len())?,
            ..Geom::default()
        };
        let (pa, pb) = (pad(sa, out.len()), pad(sb, out.len()));
        let (ta, tb) = (strides(&pa), strides(&pb));
        for d in 0..out.len() {
            for (p, t, s) in [(&pa, &ta, &mut g.sa), (&pb, &tb, &mut g.sb)] {
                if p[d] != out[d] && p[d] != 1 {
                    return Err(CudaError::invalid(format!(
                        "binary: {sa:?} and {sb:?} do not broadcast to {out:?}"
                    )));
                }
                s[d] = if p[d] == 1 { 0 } else { to_i64(t[d])? };
            }
            g.dims[d] = to_i64(out[d])?;
        }
        Ok(g)
    }

    /// Geometry of `permute(perm)` of a tensor shaped `shape`: output dim `d` is input dim
    /// `perm[d]`.
    pub fn permute(shape: &[usize], perm: &[usize]) -> Result<Geom> {
        check_rank(shape.len(), "permute")?;
        let mut seen = [false; MAX_DIMS];
        if perm.len() != shape.len() || perm.iter().any(|&p| p >= shape.len()) {
            return Err(CudaError::invalid(format!(
                "permute: {perm:?} for shape {shape:?}"
            )));
        }
        for &p in perm {
            if std::mem::replace(&mut seen[p], true) {
                return Err(CudaError::invalid(format!(
                    "permute: {perm:?} is not a permutation"
                )));
            }
        }
        let st = strides(shape);
        let mut g = Geom {
            ndim: to_i64(shape.len())?,
            ..Geom::default()
        };
        for (d, &p) in perm.iter().enumerate() {
            g.dims[d] = to_i64(shape[p])?;
            g.sa[d] = to_i64(st[p])?;
        }
        Ok(g)
    }

    /// The source offsets output element `i` reads: `(a, b)` for a binary op, `(src, _)` for a
    /// permute. The same arithmetic as the kernels, for host-side checks.
    pub fn offsets(&self, i: usize) -> (usize, usize) {
        if self.ndim == 0 {
            return (i, i);
        }
        let (mut rem, mut oa, mut ob) = (i as i64, 0i64, 0i64);
        for d in (0..self.ndim as usize).rev() {
            let id = rem % self.dims[d];
            rem /= self.dims[d];
            oa += id * self.sa[d];
            ob += id * self.sb[d];
        }
        (oa as usize, ob as usize)
    }

    /// Element count of the walked index space (`None` for the `ndim == 0` fast path, where it
    /// is the length of the buffers).
    pub fn numel(&self) -> Option<usize> {
        (self.ndim > 0).then(|| {
            self.dims[..self.ndim as usize]
                .iter()
                .map(|&d| d as usize)
                .product()
        })
    }

    /// The largest offset any element reads through strides `st` (0 for an empty index space).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by the launch wrappers
    pub(crate) fn max_offset(&self, st: &[i64; MAX_DIMS]) -> usize {
        (0..self.ndim as usize)
            .map(|d| (self.dims[d].max(1) - 1) as usize * st[d] as usize)
            .sum()
    }

    /// Validate a geometry built by hand: rank, non-negative entries, and an index space whose
    /// size is representable.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))] // used by the launch wrappers
    pub(crate) fn validate(&self) -> Result<()> {
        let n = self.ndim;
        let ok = (0..=MAX_DIMS as i64).contains(&n)
            && (0..n as usize).all(|d| self.dims[d] >= 0 && self.sa[d] >= 0 && self.sb[d] >= 0);
        if !ok {
            return Err(CudaError::invalid(format!(
                "malformed kernel geometry {self:?}"
            )));
        }
        Ok(())
    }
}

/// Geometry of summing a broadcast gradient down to an operand's shape (`ferrite_reduce_bcast`,
/// the CPU's `broadcast::reduce_to`): `geom.dims` is the gradient's shape, `geom.sa` its strides,
/// `geom.sb` the operand's shape padded to the same rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceGeom {
    /// The geometry passed to the kernel.
    pub geom: Geom,
    /// Elements of the operand (the output of the reduction).
    pub n_out: usize,
    /// Gradient elements summed into each operand element.
    pub n_red: usize,
    /// If the reduced dims are exactly a leading block, the distance between consecutive summed
    /// elements (`n_out`); 0 otherwise.
    pub lead: usize,
}

impl ReduceGeom {
    /// Reduce a gradient of shape `out` to `target` (which must broadcast to `out`). Errors if it
    /// does not, or if either side is empty (the caller handles empty tensors and the
    /// equal-element-count case, where the reduction is a plain copy).
    pub fn new(out: &[usize], target: &[usize]) -> Result<ReduceGeom> {
        check_rank(out.len(), "reduce")?;
        let bad =
            || CudaError::invalid(format!("reduce: {target:?} does not broadcast to {out:?}"));
        if target.len() > out.len() {
            return Err(bad());
        }
        let pt = pad(target, out.len());
        if pt.iter().zip(out).any(|(&t, &o)| t != o && t != 1) {
            return Err(bad());
        }
        let (n_g, n_out) = (numel(out)?, numel(target)?);
        if n_out == 0 || n_g == 0 {
            return Err(CudaError::invalid(
                "reduce: empty tensors are handled by the caller",
            ));
        }
        let st = strides(out);
        let mut geom = Geom {
            ndim: to_i64(out.len())?,
            ..Geom::default()
        };
        for d in 0..out.len() {
            geom.dims[d] = to_i64(out[d])?;
            geom.sa[d] = to_i64(st[d])?;
            geom.sb[d] = to_i64(pt[d])?;
        }
        // leading block: dims [0, p) reduced (target 1), dims [p, n) kept with the full size
        let p = pt.iter().position(|&t| t != 1).unwrap_or(pt.len());
        let lead_ok = pt[p..] == out[p..];
        Ok(ReduceGeom {
            geom,
            n_out,
            n_red: n_g / n_out,
            lead: if lead_ok { n_out } else { 0 },
        })
    }

    /// The gradient offsets summed into operand element `e`, in the kernel's (and the CPU's)
    /// order. Host-side replay of `ferrite_reduce_bcast`, for tests.
    pub fn sources(&self, e: usize) -> Vec<usize> {
        let g = &self.geom;
        let nd = g.ndim as usize;
        let (mut rem, mut base) = (e as i64, 0i64);
        for d in (0..nd).rev() {
            let id = rem % g.sb[d];
            rem /= g.sb[d];
            base += id * g.sa[d];
        }
        (0..self.n_red as i64)
            .map(|r| {
                if self.lead > 0 {
                    return (base + r * self.lead as i64) as usize;
                }
                let (mut rr, mut off) = (r, base);
                for d in (0..nd).rev() {
                    if g.sb[d] == 1 {
                        let id = rr % g.dims[d];
                        rr /= g.dims[d];
                        off += id * g.sa[d];
                    }
                }
                off as usize
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_core::Tensor;

    fn rand(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, 1.0, seed)
    }

    /// The kernel's index arithmetic, replayed on the host, reproduces ferrite-core's broadcasting
    /// add (and the reduction its backward does) on every broadcast pattern the CPU tests use.
    #[test]
    fn binary_and_reduce_match_the_cpu_ops() {
        let cases: &[(&[usize], &[usize])] = &[
            (&[3, 4], &[3, 4]),
            (&[2, 3, 4], &[4]),
            (&[2, 3, 4], &[3, 4]),
            (&[3, 1], &[1, 4]),
            (&[2, 1, 4], &[3, 1]),
            (&[4], &[2, 3, 4]),
            (&[2, 3, 4], &[2, 1, 4]),
            (&[2, 3, 4], &[1]),
            (&[5, 1, 3, 1], &[1, 2, 1, 6]),
        ];
        for (k, &(sa, sb)) in cases.iter().enumerate() {
            let a = rand(sa, 10 + k as u64).requires_grad();
            let b = rand(sb, 50 + k as u64).requires_grad();
            let y = a.add(&b);
            let out = y.shape().to_vec();
            let g = Geom::binary(sa, sb, &out).unwrap();
            let (ad, bd) = (a.to_vec(), b.to_vec());
            let got: Vec<f32> = (0..y.numel())
                .map(|i| {
                    let (oa, ob) = g.offsets(i);
                    ad[oa] + bd[ob]
                })
                .collect();
            assert_eq!(got, y.to_vec(), "{sa:?} + {sb:?}");

            // backward with a non-uniform upstream gradient; reduce it on the "host kernel"
            let up = rand(&out, 99);
            y.backward_with(&up.to_vec());
            let upd = up.to_vec();
            for (t, shape) in [(&a, sa), (&b, sb)] {
                let want = t.grad().unwrap();
                let got: Vec<f32> = if numel(shape).unwrap() == upd.len() {
                    upd.clone()
                } else {
                    let r = ReduceGeom::new(&out, shape).unwrap();
                    (0..r.n_out)
                        .map(|e| r.sources(e).iter().fold(0.0f32, |s, &o| s + upd[o]))
                        .collect()
                };
                assert_eq!(got, want, "grad of {shape:?} in {sa:?} + {sb:?}");
            }
        }
    }

    #[test]
    fn leading_reductions_use_the_strided_fast_path() {
        assert_eq!(ReduceGeom::new(&[2, 3, 4], &[4]).unwrap().lead, 4);
        assert_eq!(ReduceGeom::new(&[2, 3, 4], &[1, 3, 4]).unwrap().lead, 12);
        assert_eq!(ReduceGeom::new(&[2, 3, 4], &[2, 1, 4]).unwrap().lead, 0);
        assert_eq!(ReduceGeom::new(&[3, 4], &[3, 1]).unwrap().lead, 0);
    }

    #[test]
    fn permute_matches_the_cpu_kernel() {
        let cases: &[(&[usize], &[usize])] = &[
            (&[3, 4], &[1, 0]),
            (&[2, 3, 4], &[2, 0, 1]),
            (&[2, 5, 3, 3, 4], &[2, 0, 3, 1, 4]),
            (&[1, 2, 1, 3], &[3, 2, 1, 0]),
        ];
        for (k, &(shape, perm)) in cases.iter().enumerate() {
            let x = rand(shape, 200 + k as u64);
            let want = x.permute(perm).to_vec();
            let g = Geom::permute(shape, perm).unwrap();
            let xd = x.to_vec();
            let got: Vec<f32> = (0..xd.len()).map(|i| xd[g.offsets(i).0]).collect();
            assert_eq!(got, want, "permute {shape:?} by {perm:?}");
        }
    }

    #[test]
    fn bad_shapes_are_errors() {
        assert!(Geom::binary(&[3, 4], &[3], &[3, 4]).is_err());
        assert!(Geom::binary(&[1; 9], &[1; 9], &[2; 9]).is_err());
        assert!(Geom::permute(&[2, 3], &[0, 0]).is_err());
        assert!(Geom::permute(&[2, 3], &[0]).is_err());
        assert!(ReduceGeom::new(&[3, 4], &[2]).is_err());
        assert!(ReduceGeom::new(&[3, 0], &[0]).is_err());
        let mut g = Geom::permute(&[2, 3], &[1, 0]).unwrap();
        assert!(g.validate().is_ok());
        g.sa[0] = -1;
        assert!(g.validate().is_err());
    }
}
