//! GPU backward passes: the device twin of `Op::backward_cpu` in `ops.rs`, op by op, with the
//! same formulas (docs/guide/03-backward-derivations.md). `g` is the gradient of the op's output,
//! on the GPU; every input gradient is accumulated on the input's (same) device.

use std::rc::Rc;

use ferrite_cuda::CudaError;
use ferrite_cuda::gemm::{RowMajorGemm, RowMajorGemmAt};
use ferrite_cuda::geom::ReduceGeom;
use ferrite_cuda::ops::{BinaryOp, EmbeddingGroups, SliceCopy, Targets, UnaryOp};

use super::ops::{
    bin, fp16_gemms, gemm, gemm_at, gemm_at_h, gemm_h, half, permute_buf, scale_buf, unary_op,
};
use super::{CudaBuf, Runtime, accumulate, accumulate_ref, dbuf, last_dim, ok, saved, split_dims};
use crate::device::Storage;
use crate::kernels;
use crate::ops::Op;
use crate::tensor::{Tensor, numel};

/// `g` (shape `out`) summed down to `target`; `None` when no reduction is needed (equal element
/// counts: only size-1 dims differ, so the layout is the same).
fn reduced(
    rt: &Rc<Runtime>,
    g: &CudaBuf,
    out: &[usize],
    target: &[usize],
) -> Result<Option<CudaBuf>, CudaError> {
    let n = numel(target);
    if n == g.len() {
        return Ok(None);
    }
    if n == 0 || g.len() == 0 {
        return rt.zeros(n).map(Some); // nothing to sum: zeros (or empty)
    }
    let r = ReduceGeom::new(out, target)?;
    let mut o = rt.alloc(n)?;
    rt.kernels
        .reduce_bcast(&rt.stream, g.buf(), &r, o.buf_mut())?;
    Ok(Some(o))
}

fn acc_reduced(rt: &Rc<Runtime>, t: &Tensor, g: &CudaBuf, out: &[usize], what: &str) {
    if !t.is_tracked() {
        return;
    }
    match ok(reduced(rt, g, out, t.shape()), what) {
        None => accumulate_ref(t, g),
        Some(r) => accumulate(t, r),
    }
}

fn acc_reduced_owned(rt: &Rc<Runtime>, t: &Tensor, g: CudaBuf, out: &[usize], what: &str) {
    match ok(reduced(rt, &g, out, t.shape()), what) {
        None => accumulate(t, g),
        Some(r) => accumulate(t, r),
    }
}

/// Give every tracked tensor in `ts` an empty gradient (an op over a zero-size dim).
fn acc_empty(rt: &Rc<Runtime>, ts: &[&Tensor], what: &str) {
    for t in ts {
        if t.is_tracked() {
            accumulate(t, ok(rt.alloc(t.numel()), what));
        }
    }
}

/// Run `op`'s backward on the GPU. `out` is the op's output node, `g` its gradient.
pub(crate) fn run(op: &Op, out: &Tensor, g: &CudaBuf) {
    let rt = Rc::clone(g.rt());
    let what = format!("backward of {}", op.name());
    let what = what.as_str();
    let so = out.shape();
    match op {
        Op::Add { a, b } => {
            acc_reduced(&rt, a, g, so, what);
            acc_reduced(&rt, b, g, so, what);
        }
        Op::Sub { a, b } => {
            acc_reduced(&rt, a, g, so, what);
            if b.is_tracked() {
                let neg = ok(scale_buf(&rt, g, -1.0), what);
                acc_reduced_owned(&rt, b, neg, so, what);
            }
        }
        Op::Mul { a, b } => {
            if a.is_tracked() {
                let ga = ok(
                    bin(&rt, BinaryOp::Mul, g, so, &dbuf(b), b.shape(), so),
                    what,
                );
                acc_reduced_owned(&rt, a, ga, so, what);
            }
            if b.is_tracked() {
                let gb = ok(
                    bin(&rt, BinaryOp::Mul, g, so, &dbuf(a), a.shape(), so),
                    what,
                );
                acc_reduced_owned(&rt, b, gb, so, what);
            }
        }
        Op::Div { a, b } => {
            // d/da = g / b;  d/db = −g · ((a / b) / b), as on the CPU
            if a.is_tracked() {
                let ga = ok(
                    bin(&rt, BinaryOp::Div, g, so, &dbuf(b), b.shape(), so),
                    what,
                );
                acc_reduced_owned(&rt, a, ga, so, what);
            }
            if b.is_tracked() {
                let run = || -> Result<CudaBuf, CudaError> {
                    let (ab, bb) = (dbuf(a), dbuf(b));
                    let q = bin(&rt, BinaryOp::Div, &ab, a.shape(), &bb, b.shape(), so)?;
                    let q = bin(&rt, BinaryOp::Div, &q, so, &bb, b.shape(), so)?;
                    let gq = bin(&rt, BinaryOp::Mul, g, so, &q, so, so)?;
                    scale_buf(&rt, &gq, -1.0)
                };
                let gb = ok(run(), what);
                acc_reduced_owned(&rt, b, gb, so, what);
            }
        }
        Op::Scale { a, s } => {
            if a.is_tracked() {
                accumulate(a, ok(scale_buf(&rt, g, *s), what));
            }
        }
        Op::MatMul {
            a,
            b,
            batch,
            m,
            k,
            n,
            b_batched,
        } => {
            let (batch, m, k, n, b_batched) = (*batch, *m, *k, *n, *b_batched);
            // dA = dC · Bᵀ, B as stored ([K, N] or [batch, K, N]) read transposed
            let ga = RowMajorGemm {
                batch,
                m,
                n: k,
                k: n,
                trans_b: true,
                b_batched,
            };
            // dB = Aᵀ · dC per batch entry, or summed over the batch for a shared B (the batch
            // folds into the contraction: [batch·M, K]ᵀ · [batch·M, N])
            let gb = if b_batched {
                RowMajorGemmAt {
                    batch,
                    m: k,
                    n,
                    k: m,
                }
            } else {
                RowMajorGemmAt {
                    batch: 1,
                    m: k,
                    n,
                    k: batch * m,
                }
            };
            if fp16_gemms() {
                // mixed precision: the output gradient is converted to fp16 once for both GEMMs
                let gh = ok(half(&rt, g), what);
                if a.is_tracked() {
                    let run = || -> Result<CudaBuf, CudaError> {
                        gemm_h(&rt, &ga, &gh, &half(&rt, &dbuf(b))?)
                    };
                    accumulate(a, ok(run(), what));
                }
                if b.is_tracked() {
                    let run = || -> Result<CudaBuf, CudaError> {
                        gemm_at_h(&rt, &gb, &half(&rt, &dbuf(a))?, &gh)
                    };
                    accumulate(b, ok(run(), what));
                }
            } else {
                if a.is_tracked() {
                    accumulate(a, ok(gemm(&rt, &ga, g, &dbuf(b)), what));
                }
                if b.is_tracked() {
                    accumulate(b, ok(gemm_at(&rt, &gb, &dbuf(a), g), what));
                }
            }
        }
        Op::MatMulT { a, b, rows, k, n } => {
            let (rows, k, n) = (*rows, *k, *n);
            // out = a · bᵀ:  da = g · b (b is [n, k]: a plain product)
            let ga = RowMajorGemm {
                batch: 1,
                m: rows,
                n: k,
                k: n,
                trans_b: false,
                b_batched: false,
            };
            // db = gᵀ · a: [rows, n]ᵀ · [rows, k]
            let gb = RowMajorGemmAt {
                batch: 1,
                m: n,
                n: k,
                k: rows,
            };
            if fp16_gemms() {
                let gh = ok(half(&rt, g), what);
                if a.is_tracked() {
                    let run = || -> Result<CudaBuf, CudaError> {
                        gemm_h(&rt, &ga, &gh, &half(&rt, &dbuf(b))?)
                    };
                    accumulate(a, ok(run(), what));
                }
                if b.is_tracked() {
                    let run = || -> Result<CudaBuf, CudaError> {
                        gemm_at_h(&rt, &gb, &gh, &half(&rt, &dbuf(a))?)
                    };
                    accumulate(b, ok(run(), what));
                }
            } else {
                if a.is_tracked() {
                    accumulate(a, ok(gemm(&rt, &ga, g, &dbuf(b)), what));
                }
                if b.is_tracked() {
                    accumulate(b, ok(gemm_at(&rt, &gb, g, &dbuf(a)), what));
                }
            }
        }
        Op::Permute { a, perm } => {
            if a.is_tracked() {
                let inv = kernels::invert(perm);
                accumulate(a, ok(permute_buf(&rt, g, so, &inv), what));
            }
        }
        Op::Reshape { a } => {
            if a.is_tracked() {
                accumulate_ref(a, g);
            }
        }
        Op::Narrow { a, dim, start } => {
            if a.is_tracked() {
                let (outer, src_len, inner) = split_dims(a.shape(), *dim);
                let len = so[*dim];
                let run = || -> Result<CudaBuf, CudaError> {
                    let mut ga = rt.zeros(a.numel())?;
                    let copy = SliceCopy {
                        outer,
                        src_dim: len,
                        src_start: 0,
                        dst_dim: src_len,
                        dst_start: *start,
                        len,
                        inner,
                    };
                    rt.kernels
                        .slice_copy(&rt.stream, g.buf(), ga.buf_mut(), &copy)?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::Sum { a } | Op::Mean { a } => {
            if a.is_tracked() {
                let div = if matches!(op, Op::Mean { .. }) {
                    a.numel() as f32
                } else {
                    1.0
                };
                let run = || -> Result<CudaBuf, CudaError> {
                    let mut ga = rt.alloc(a.numel())?;
                    rt.kernels
                        .fill_div(&rt.stream, g.buf(), div, ga.buf_mut())?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::Softmax { a, out: s, scale } => {
            if a.is_tracked() {
                let c = last_dim(a.shape());
                let run = || -> Result<CudaBuf, CudaError> {
                    let mut ga = rt.alloc(g.len())?;
                    rt.kernels.softmax_backward(
                        &rt.stream,
                        saved(s).buf(),
                        g.buf(),
                        c,
                        *scale,
                        ga.buf_mut(),
                    )?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::Gelu { a } | Op::Silu { a } => {
            if a.is_tracked() {
                let kind = if matches!(op, Op::Gelu { .. }) {
                    UnaryOp::Gelu
                } else {
                    UnaryOp::Silu
                };
                accumulate(a, ok(unary_bwd(&rt, kind, &dbuf(a), g), what));
            }
        }
        Op::Unary { a, kind } => {
            if a.is_tracked() {
                accumulate(a, ok(unary_bwd(&rt, unary_op(*kind), &dbuf(a), g), what));
            }
        }
        Op::LayerNorm {
            x,
            w,
            b,
            mean,
            rstd,
        } => {
            let c = w.numel();
            if c == 0 {
                acc_empty(&rt, &[x, w, b], what);
                return;
            }
            let run = || -> Result<(CudaBuf, CudaBuf, CudaBuf), CudaError> {
                let mut dx = rt.alloc(x.numel())?;
                let mut dw = rt.alloc(c)?;
                let mut db = rt.alloc(c)?;
                rt.kernels.layernorm_backward(
                    &rt.stream,
                    dbuf(x).buf(),
                    dbuf(w).buf(),
                    g.buf(),
                    saved(mean).buf(),
                    saved(rstd).buf(),
                    dx.buf_mut(),
                    dw.buf_mut(),
                    db.buf_mut(),
                )?;
                Ok((dx, dw, db))
            };
            let (dx, dw, db) = ok(run(), what);
            for (t, grad) in [(x, dx), (w, dw), (b, db)] {
                if t.is_tracked() {
                    accumulate(t, grad);
                }
            }
        }
        Op::RmsNorm { x, w, rstd } => {
            let c = w.numel();
            if c == 0 {
                acc_empty(&rt, &[x, w], what);
                return;
            }
            let run = || -> Result<(CudaBuf, CudaBuf), CudaError> {
                let mut dx = rt.alloc(x.numel())?;
                let mut dw = rt.alloc(c)?;
                rt.kernels.rmsnorm_backward(
                    &rt.stream,
                    dbuf(x).buf(),
                    dbuf(w).buf(),
                    g.buf(),
                    saved(rstd).buf(),
                    dx.buf_mut(),
                    dw.buf_mut(),
                )?;
                Ok((dx, dw))
            };
            let (dx, dw) = ok(run(), what);
            for (t, grad) in [(x, dx), (w, dw)] {
                if t.is_tracked() {
                    accumulate(t, grad);
                }
            }
        }
        Op::Rope { a, cos, sin, t } => {
            if a.is_tracked() {
                // dx = R(θ)ᵀ·dy = R(−θ)·dy
                let d = last_dim(a.shape());
                let run = || -> Result<CudaBuf, CudaError> {
                    let (cb, sb) = (rt.upload(cos)?, rt.upload(sin)?);
                    let mut ga = rt.alloc(g.len())?;
                    rt.kernels.rope(
                        &rt.stream,
                        g.buf(),
                        cb.buf(),
                        sb.buf(),
                        *t,
                        d,
                        true,
                        ga.buf_mut(),
                    )?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::RepeatInterleave { a, dim, reps } => {
            if a.is_tracked() {
                let (outer, n, inner) = split_dims(a.shape(), *dim);
                let run = || -> Result<CudaBuf, CudaError> {
                    let mut ga = rt.alloc(a.numel())?;
                    rt.kernels.repeat_interleave_backward(
                        &rt.stream,
                        g.buf(),
                        outer,
                        n,
                        *reps,
                        inner,
                        ga.buf_mut(),
                    )?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::Embedding { table, ids } => {
            if table.is_tracked() {
                embedding_backward(&rt, table, ids, g, what);
            }
        }
        Op::CrossEntropy {
            logits,
            targets,
            probs,
        } => {
            if logits.is_tracked() {
                accumulate(
                    logits,
                    ok(ce_backward(&rt, logits, targets, None, probs, g), what),
                );
            }
        }
        Op::CrossEntropyMasked {
            logits,
            targets,
            ignore_index,
            probs,
            ..
        } => {
            if logits.is_tracked() {
                let gl = ce_backward(&rt, logits, targets, Some(*ignore_index), probs, g);
                accumulate(logits, ok(gl, what));
            }
        }
        Op::SumDim { a, dim } | Op::MeanDim { a, dim } => {
            if a.is_tracked() {
                let mean = matches!(op, Op::MeanDim { .. });
                let (outer, n, inner) = split_dims(a.shape(), *dim);
                let run = || -> Result<CudaBuf, CudaError> {
                    let mut ga = rt.alloc(a.numel())?;
                    rt.kernels.sum_dim_backward(
                        &rt.stream,
                        g.buf(),
                        outer,
                        n,
                        inner,
                        mean,
                        ga.buf_mut(),
                    )?;
                    Ok(ga)
                };
                accumulate(a, ok(run(), what));
            }
        }
        Op::Concat { parts, dim } => {
            let total: usize = parts.iter().map(|t| t.shape()[*dim]).sum();
            let (outer, _, inner) = split_dims(parts[0].shape(), *dim);
            let mut start = 0;
            for t in parts {
                let len = t.shape()[*dim];
                if t.is_tracked() {
                    let run = || -> Result<CudaBuf, CudaError> {
                        let mut gt = rt.alloc(t.numel())?;
                        let copy = SliceCopy {
                            outer,
                            src_dim: total,
                            src_start: start,
                            dst_dim: len,
                            dst_start: 0,
                            len,
                            inner,
                        };
                        rt.kernels
                            .slice_copy(&rt.stream, g.buf(), gt.buf_mut(), &copy)?;
                        Ok(gt)
                    };
                    accumulate(t, ok(run(), what));
                }
                start += len;
            }
        }
        Op::ToDevice { a } => super::grad_to_device(a, &Storage::Cuda(ok(g.duplicate(), what))),
        // each output element's gradient goes to the input element it was read from; repeated
        // sources (index_select, gather) sum, in output order, as the CPU's scatter-add does
        Op::MaxDim { a, dim, idx } => {
            if a.is_tracked() {
                let (_, n, inner) = split_dims(a.shape(), *dim);
                let src: Vec<usize> = idx
                    .iter()
                    .enumerate()
                    .map(|(p, &j)| ((p / inner) * n + j) * inner + p % inner)
                    .collect();
                scatter_add_rows(&rt, a, a.numel(), 1, &src, g, what);
            }
        }
        Op::IndexSelect { a, dim, index } => {
            if a.is_tracked() {
                let (outer, n, inner) = split_dims(a.shape(), *dim);
                let rows = super::ops::select_rows(outer, n, index);
                scatter_add_rows(&rt, a, outer * n, inner, &rows, g, what);
            }
        }
        Op::Gather {
            a,
            dim,
            index,
            index_shape,
        } => {
            if a.is_tracked() {
                let src = crate::ops_ext::gather_sources(a.shape(), *dim, index, index_shape);
                scatter_add_rows(&rt, a, a.numel(), 1, &src, g, what);
            }
        }
    }
}

fn unary_bwd(
    rt: &Rc<Runtime>,
    op: UnaryOp,
    x: &CudaBuf,
    g: &CudaBuf,
) -> Result<CudaBuf, CudaError> {
    let mut o = rt.alloc(g.len())?;
    rt.kernels
        .unary_backward(&rt.stream, op, x.buf(), g.buf(), o.buf_mut())?;
    Ok(o)
}

/// Scatter-add `g` (`[ids, C]`) into the table's gradient rows, deterministically.
fn embedding_backward(rt: &Rc<Runtime>, table: &Tensor, ids: &[usize], g: &CudaBuf, what: &str) {
    let (v, c) = (table.shape()[0], table.shape()[1]);
    scatter_add_rows(rt, table, v, c, ids, g, what);
}

/// Scatter-add `g` (`[rows.len(), c]`) into `t`'s gradient viewed as `[v, c]`: row `rows[i]`
/// receives gradient row `i`; a repeated row gets the sum of its gradient rows in order. No
/// atomics (the ids are grouped on the host), so the result is deterministic.
fn scatter_add_rows(
    rt: &Rc<Runtime>,
    t: &Tensor,
    v: usize,
    c: usize,
    rows: &[usize],
    g: &CudaBuf,
    what: &str,
) {
    let groups = ok(EmbeddingGroups::upload(&rt.stream, rows, v), what);
    let mut slot = t.0.grad.borrow_mut();
    if slot.is_none() {
        *slot = Some(Storage::Cuda(ok(rt.zeros(v * c), what)));
    }
    match slot.as_mut() {
        Some(Storage::Cuda(acc)) => ok(
            rt.kernels
                .embedding_backward(&rt.stream, g.buf(), &groups, c, acc.buf_mut()),
            what,
        ),
        _ => panic!("internal: {what}: GPU gradient for a CPU gradient slot"),
    }
    rt.defer_drop(Box::new(groups));
}

fn ce_backward(
    rt: &Rc<Runtime>,
    logits: &Tensor,
    targets: &[usize],
    ignore: Option<usize>,
    probs: &Storage,
    g: &CudaBuf,
) -> Result<CudaBuf, CudaError> {
    let v = logits.shape()[1];
    let tb = Targets::upload(&rt.stream, targets, v, ignore)?;
    let mut gl = rt.alloc(logits.numel())?;
    rt.kernels.cross_entropy_backward(
        &rt.stream,
        saved(probs).buf(),
        &tb,
        g.buf(),
        gl.buf_mut(),
    )?;
    rt.defer_drop(Box::new(tb));
    Ok(gl)
}
