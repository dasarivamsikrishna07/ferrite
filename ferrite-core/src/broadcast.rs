//! NumPy / PyTorch broadcasting and the index arithmetic shared by the elementwise and axis ops.
//!
//! Broadcasting rule (identical to NumPy and PyTorch): align the two shapes at their last
//! dimension, pad the shorter one with leading 1s, and in every position the sizes must be equal
//! or one of them must be 1; the output takes the larger size (a 1 broadcast against a 0 gives 0).
//!
//! Every function keeps a fast path for the layout ferrite-core supported before general
//! broadcasting existed (the smaller operand's shape is a suffix of the larger one's, e.g.
//! `[B,T,C] + [C]`): that path runs exactly the old arithmetic, so results on those shapes are
//! bit-identical to earlier versions.

use crate::kernels;
use crate::tensor::numel;

/// The broadcast shape of `a` and `b`, or `None` if they are incompatible.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let dim = |s: &[usize], i: usize| {
        // size of dim i (counted in the n-dim output) of `s`, 1 for a padded leading dim
        if i + s.len() >= n {
            s[i + s.len() - n]
        } else {
            1
        }
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (da, db) = (dim(a, i), dim(b, i));
        out.push(if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return None;
        });
    }
    Some(out)
}

/// `s` without its leading size-1 dims (they do not change the row-major layout).
fn strip_leading_ones(s: &[usize]) -> &[usize] {
    let first = s.iter().position(|&d| d != 1).unwrap_or(s.len());
    &s[first..]
}

/// True if an operand of shape `s` broadcast to `out` is laid out so that output element `i`
/// reads operand element `i % numel(s)`: `s`, minus leading 1s, equals the trailing dims of `out`.
pub(crate) fn is_suffix_broadcast(s: &[usize], out: &[usize]) -> bool {
    let s = strip_leading_ones(s);
    s.len() <= out.len() && out[out.len() - s.len()..] == *s
}

/// Element strides of an operand of shape `s` read through the broadcast output shape `out`
/// (`s` must broadcast to `out`): 0 on padded and size-1 dims, the row-major stride elsewhere.
fn broadcast_strides(s: &[usize], out: &[usize]) -> Vec<usize> {
    let pad = out.len() - s.len();
    let st = kernels::strides(s);
    (0..out.len())
        .map(|i| {
            if i < pad || s[i - pad] == 1 {
                0
            } else {
                st[i - pad]
            }
        })
        .collect()
}

/// Call `f(i, offset)` for every element `i` of `shape` in row-major order, where `offset` is
/// Σ index_d · `strides[d]` (an odometer, so no division per element).
pub(crate) fn for_each_offset(shape: &[usize], strides: &[usize], mut f: impl FnMut(usize, usize)) {
    for_each_offset2(shape, strides, strides, |i, o, _| f(i, o));
}

/// [`for_each_offset`] for two operands at once: `f(i, offset_a, offset_b)`.
fn for_each_offset2(
    shape: &[usize],
    st_a: &[usize],
    st_b: &[usize],
    mut f: impl FnMut(usize, usize, usize),
) {
    let n = numel(shape);
    if n == 0 {
        return;
    }
    let nd = shape.len();
    let mut idx = vec![0usize; nd];
    let (mut oa, mut ob) = (0usize, 0usize);
    for i in 0..n {
        f(i, oa, ob);
        // advance the odometer; a dim that wraps subtracts what it added (never below 0)
        let mut d = nd;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            oa += st_a[d];
            ob += st_b[d];
            if idx[d] < shape[d] {
                break;
            }
            oa -= st_a[d] * shape[d];
            ob -= st_b[d] * shape[d];
            idx[d] = 0;
        }
    }
}

/// `f(a, b)` elementwise over the broadcast of `a` (shape `sa`) and `b` (shape `sb`) to `out`
/// (which must be `broadcast_shape(sa, sb)`).
pub(crate) fn zip_broadcast(
    a: &[f32],
    sa: &[usize],
    b: &[f32],
    sb: &[usize],
    out: &[usize],
    f: impl Fn(f32, f32) -> f32,
) -> Vec<f32> {
    if sa == out && is_suffix_broadcast(sb, out) {
        // the original ferrite layout; bn > 0 whenever a is non-empty
        let bn = b.len();
        return a
            .iter()
            .enumerate()
            .map(|(i, &x)| f(x, b[i % bn]))
            .collect();
    }
    if sb == out && is_suffix_broadcast(sa, out) {
        let an = a.len();
        return b
            .iter()
            .enumerate()
            .map(|(i, &y)| f(a[i % an], y))
            .collect();
    }
    let (st_a, st_b) = (broadcast_strides(sa, out), broadcast_strides(sb, out));
    let mut res = vec![0.0f32; numel(out)];
    for_each_offset2(out, &st_a, &st_b, |i, oa, ob| res[i] = f(a[oa], b[ob]));
    res
}

/// Sum a gradient `g` of the broadcast output shape `out` down to an operand's shape `target`:
/// every output element is added into the operand element it read. Accumulates in f32 in
/// row-major output order. Shapes the old suffix rule supported use the old chunked loop.
pub(crate) fn reduce_to(g: &[f32], out: &[usize], target: &[usize]) -> Vec<f32> {
    let n = numel(target);
    if g.len() == n {
        return g.to_vec(); // same element count: only size-1 dims were added, the layout is equal
    }
    if n == 0 {
        return Vec::new();
    }
    let mut acc = vec![0.0f32; n];
    if is_suffix_broadcast(target, out) {
        for chunk in g.chunks(n) {
            for (o, x) in acc.iter_mut().zip(chunk) {
                *o += x;
            }
        }
        return acc;
    }
    let st = broadcast_strides(target, out);
    for_each_offset(out, &st, |i, off| acc[off] += g[i]);
    acc
}

/// (outer, size, inner) of `shape` around `dim`: the element at (o, j, i) is at (o·size + j)·inner + i.
pub(crate) fn split_at_dim(shape: &[usize], dim: usize) -> (usize, usize, usize) {
    let outer: usize = shape[..dim].iter().product();
    let inner: usize = shape[dim + 1..].iter().product();
    (outer, shape[dim], inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes() {
        assert_eq!(broadcast_shape(&[3, 4], &[4]), Some(vec![3, 4]));
        assert_eq!(broadcast_shape(&[3, 1], &[1, 4]), Some(vec![3, 4]));
        assert_eq!(broadcast_shape(&[2, 1, 4], &[3, 1]), Some(vec![2, 3, 4]));
        assert_eq!(broadcast_shape(&[], &[2, 3]), Some(vec![2, 3]));
        assert_eq!(broadcast_shape(&[0, 1], &[1, 3]), Some(vec![0, 3]));
        assert_eq!(broadcast_shape(&[2, 3], &[0, 3]), None);
        assert_eq!(broadcast_shape(&[3, 4], &[3]), None);
    }

    #[test]
    fn general_path_matches_a_direct_index_computation() {
        let (sa, sb) = ([2usize, 1, 4], [3usize, 1]);
        let out = broadcast_shape(&sa, &sb).unwrap();
        let a: Vec<f32> = (0..8).map(|x| x as f32).collect();
        let b: Vec<f32> = (0..3).map(|x| 100.0 * x as f32).collect();
        let got = zip_broadcast(&a, &sa, &b, &sb, &out, |x, y| x + y);
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(got[(i * 3 + j) * 4 + k], a[i * 4 + k] + b[j]);
                }
            }
        }
        // reduce back: b's gradient sums over i and k
        let r = reduce_to(&[1.0; 24], &out, &sb);
        assert_eq!(r, vec![8.0; 3]);
        let r = reduce_to(&[1.0; 24], &out, &sa);
        assert_eq!(r, vec![3.0; 8]);
    }
}
