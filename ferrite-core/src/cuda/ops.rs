//! GPU forward passes. Each function returns `None` when its operands are on the CPU (the caller
//! then runs the CPU kernel); otherwise it runs the op on the operands' GPU and records the same
//! [`Op`] the CPU path records, with any saved values (softmax output, LayerNorm statistics,
//! cross-entropy probabilities) on the device. Shape checks happen in the public op before these
//! are called, so the panics for bad shapes are the CPU path's.

use std::rc::Rc;

use ferrite_cuda::CudaError;
use ferrite_cuda::gemm::RowMajorGemm;
use ferrite_cuda::geom::Geom;
use ferrite_cuda::ops::{BinaryOp, SliceCopy, Targets, UnaryOp, sum_scratch_len};

use super::{CudaBuf, Runtime, dbuf, gpu, last_dim, ok, split_dims};
use crate::device::Storage;
use crate::ops::Op;
use crate::ops_ext::UnaryKind;
use crate::tensor::{Tensor, numel};

fn out(buf: CudaBuf, shape: Vec<usize>, op: Op) -> Tensor {
    Tensor::from_op_storage(Storage::Cuda(buf), shape, op)
}

pub(crate) fn binary_op(name: &str) -> BinaryOp {
    match name {
        "add" => BinaryOp::Add,
        "sub" => BinaryOp::Sub,
        "mul" => BinaryOp::Mul,
        "div" => BinaryOp::Div,
        other => panic!("internal: no GPU kernel for binary op {other}"),
    }
}

pub(crate) fn unary_op(kind: UnaryKind) -> UnaryOp {
    match kind {
        UnaryKind::Exp => UnaryOp::Exp,
        UnaryKind::Log => UnaryOp::Log,
        UnaryKind::Relu => UnaryOp::Relu,
        UnaryKind::Sigmoid => UnaryOp::Sigmoid,
        UnaryKind::Tanh => UnaryOp::Tanh,
        UnaryKind::Neg => UnaryOp::Neg,
        UnaryKind::Sqrt => UnaryOp::Sqrt,
    }
}

// ---- building blocks shared with the backward passes ------------------------------------------

/// `a ∘ b` broadcast to `out_shape`.
pub(crate) fn bin(
    rt: &Rc<Runtime>,
    op: BinaryOp,
    a: &CudaBuf,
    sa: &[usize],
    b: &CudaBuf,
    sb: &[usize],
    out_shape: &[usize],
) -> Result<CudaBuf, CudaError> {
    let geom = Geom::binary(sa, sb, out_shape)?;
    let mut o = rt.alloc(numel(out_shape))?;
    rt.kernels
        .binary(&rt.stream, op, a.buf(), b.buf(), &geom, o.buf_mut())?;
    Ok(o)
}

pub(crate) fn scale_buf(rt: &Rc<Runtime>, x: &CudaBuf, s: f32) -> Result<CudaBuf, CudaError> {
    let mut o = rt.alloc(x.len())?;
    rt.kernels.scale(&rt.stream, x.buf(), s, o.buf_mut())?;
    Ok(o)
}

pub(crate) fn unary_buf(rt: &Rc<Runtime>, op: UnaryOp, x: &CudaBuf) -> Result<CudaBuf, CudaError> {
    let mut o = rt.alloc(x.len())?;
    rt.kernels.unary(&rt.stream, op, x.buf(), o.buf_mut())?;
    Ok(o)
}

pub(crate) fn gemm(
    rt: &Rc<Runtime>,
    g: &RowMajorGemm,
    a: &CudaBuf,
    b: &CudaBuf,
) -> Result<CudaBuf, CudaError> {
    let mut o = rt.alloc(g.c_len()?)?;
    rt.blas.gemm(g, a.buf(), b.buf(), o.buf_mut())?;
    Ok(o)
}

pub(crate) fn permute_buf(
    rt: &Rc<Runtime>,
    x: &CudaBuf,
    shape: &[usize],
    perm: &[usize],
) -> Result<CudaBuf, CudaError> {
    let geom = Geom::permute(shape, perm)?;
    let mut o = rt.alloc(x.len())?;
    rt.kernels
        .permute(&rt.stream, x.buf(), &geom, o.buf_mut())?;
    Ok(o)
}

/// `out[0] = Σ x / div` in f64.
pub(crate) fn sum_buf(rt: &Rc<Runtime>, x: &CudaBuf, div: f64) -> Result<CudaBuf, CudaError> {
    let mut o = rt.alloc(1)?;
    let mut scratch = rt.alloc(sum_scratch_len(x.len()))?;
    rt.kernels
        .sum_all(&rt.stream, x.buf(), div, scratch.buf_mut(), o.buf_mut())?;
    // `scratch` goes back to the free list: a later reuse is ordered after these launches
    Ok(o)
}

// ---- forward ops ------------------------------------------------------------------------------

/// `add` / `sub` / `mul` / `div` with broadcasting, into `shape` (already validated).
pub(crate) fn binary(a: &Tensor, b: &Tensor, name: &str, shape: &[usize]) -> Option<Storage> {
    let rt = gpu(&[a, b], name)?;
    let o = bin(
        &rt,
        binary_op(name),
        &dbuf(a),
        a.shape(),
        &dbuf(b),
        b.shape(),
        shape,
    );
    Some(Storage::Cuda(ok(o, name)))
}

pub(crate) fn scale(a: &Tensor, s: f32) -> Option<Tensor> {
    let rt = gpu(&[a], "scale")?;
    let o = ok(scale_buf(&rt, &dbuf(a), s), "scale");
    Some(out(o, a.shape().to_vec(), Op::Scale { a: a.clone(), s }))
}

#[allow(clippy::too_many_arguments)] // the MatMul record's fields
pub(crate) fn matmul(
    a: &Tensor,
    b: &Tensor,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    b_batched: bool,
    shape: Vec<usize>,
) -> Option<Tensor> {
    let rt = gpu(&[a, b], "matmul")?;
    let g = RowMajorGemm {
        batch,
        m,
        n,
        k,
        trans_b: false,
        b_batched,
    };
    let o = ok(gemm(&rt, &g, &dbuf(a), &dbuf(b)), "matmul");
    Some(out(
        o,
        shape,
        Op::MatMul {
            a: a.clone(),
            b: b.clone(),
            batch,
            m,
            k,
            n,
            b_batched,
        },
    ))
}

pub(crate) fn matmul_t(
    a: &Tensor,
    b: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    shape: Vec<usize>,
) -> Option<Tensor> {
    let rt = gpu(&[a, b], "matmul_t")?;
    let g = RowMajorGemm {
        batch: 1,
        m: rows,
        n,
        k,
        trans_b: true,
        b_batched: false,
    };
    let o = ok(gemm(&rt, &g, &dbuf(a), &dbuf(b)), "matmul_t");
    Some(out(
        o,
        shape,
        Op::MatMulT {
            a: a.clone(),
            b: b.clone(),
            rows,
            k,
            n,
        },
    ))
}

pub(crate) fn permute(a: &Tensor, perm: &[usize]) -> Option<Tensor> {
    let rt = gpu(&[a], "permute")?;
    let o = ok(permute_buf(&rt, &dbuf(a), a.shape(), perm), "permute");
    let shape = perm.iter().map(|&p| a.shape()[p]).collect();
    Some(out(
        o,
        shape,
        Op::Permute {
            a: a.clone(),
            perm: perm.to_vec(),
        },
    ))
}

pub(crate) fn reshape(a: &Tensor, shape: &[usize]) -> Option<Tensor> {
    let _rt = gpu(&[a], "reshape")?;
    // a copy, as on the CPU (storage is never shared between tensors)
    let o = ok(dbuf(a).duplicate(), "reshape");
    Some(out(o, shape.to_vec(), Op::Reshape { a: a.clone() }))
}

pub(crate) fn narrow(a: &Tensor, dim: usize, start: usize, len: usize) -> Option<Tensor> {
    let rt = gpu(&[a], "narrow")?;
    let (outer, src_len, inner) = split_dims(a.shape(), dim);
    let mut o = ok(rt.alloc(outer * len * inner), "narrow");
    let copy = SliceCopy {
        outer,
        src_dim: src_len,
        src_start: start,
        dst_dim: len,
        dst_start: 0,
        len,
        inner,
    };
    ok(
        rt.kernels
            .slice_copy(&rt.stream, dbuf(a).buf(), o.buf_mut(), &copy),
        "narrow",
    );
    let mut shape = a.shape().to_vec();
    shape[dim] = len;
    Some(out(
        o,
        shape,
        Op::Narrow {
            a: a.clone(),
            dim,
            start,
        },
    ))
}

/// `sum` (`mean == false`) or `mean` of all elements, accumulated in f64.
pub(crate) fn sum(a: &Tensor, mean: bool) -> Option<Tensor> {
    let name = if mean { "mean" } else { "sum" };
    let rt = gpu(&[a], name)?;
    let div = if mean { a.numel() as f64 } else { 1.0 };
    let o = ok(sum_buf(&rt, &dbuf(a), div), name);
    let op = if mean {
        Op::Mean { a: a.clone() }
    } else {
        Op::Sum { a: a.clone() }
    };
    Some(out(o, vec![1], op))
}

pub(crate) fn softmax(a: &Tensor, scale: f32, causal: bool) -> Option<Tensor> {
    let rt = gpu(&[a], "softmax")?;
    let c = last_dim(a.shape());
    let t = if causal { a.shape()[a.ndim() - 2] } else { 0 };
    let x = dbuf(a);
    let mut o = ok(rt.alloc(x.len()), "softmax");
    ok(
        rt.kernels
            .softmax_forward(&rt.stream, x.buf(), c, scale, t, o.buf_mut()),
        "softmax",
    );
    // the backward reads the output; keep a copy, like the CPU path (an in-place update of the
    // output tensor must not change its gradient)
    let saved = ok(o.duplicate(), "softmax");
    drop(x);
    Some(out(
        o,
        a.shape().to_vec(),
        Op::Softmax {
            a: a.clone(),
            out: Storage::Cuda(saved),
            scale,
        },
    ))
}

pub(crate) fn gelu(a: &Tensor) -> Option<Tensor> {
    let rt = gpu(&[a], "gelu")?;
    let o = ok(unary_buf(&rt, UnaryOp::Gelu, &dbuf(a)), "gelu");
    Some(out(o, a.shape().to_vec(), Op::Gelu { a: a.clone() }))
}

pub(crate) fn silu(a: &Tensor) -> Option<Tensor> {
    let rt = gpu(&[a], "silu")?;
    let o = ok(unary_buf(&rt, UnaryOp::Silu, &dbuf(a)), "silu");
    Some(out(o, a.shape().to_vec(), Op::Silu { a: a.clone() }))
}

pub(crate) fn unary(a: &Tensor, kind: UnaryKind) -> Option<Tensor> {
    let rt = gpu(&[a], kind.name())?;
    let o = ok(unary_buf(&rt, unary_op(kind), &dbuf(a)), kind.name());
    Some(out(o, a.shape().to_vec(), Op::Unary { a: a.clone(), kind }))
}

pub(crate) fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f32) -> Option<Tensor> {
    let rt = gpu(&[x, w, b], "layernorm")?;
    let c = w.numel();
    let rows = x.numel().checked_div(c).unwrap_or(0); // C = 0: no rows to normalise
    let run = || -> Result<(CudaBuf, CudaBuf, CudaBuf), CudaError> {
        let mut o = rt.alloc(x.numel())?;
        let mut mean = rt.alloc(rows)?;
        let mut rstd = rt.alloc(rows)?;
        if rows > 0 {
            rt.kernels.layernorm_rows(
                &rt.stream,
                dbuf(x).buf(),
                dbuf(w).buf(),
                dbuf(b).buf(),
                eps,
                o.buf_mut(),
                mean.buf_mut(),
                rstd.buf_mut(),
            )?;
        }
        Ok((o, mean, rstd))
    };
    let (o, mean, rstd) = ok(run(), "layernorm");
    Some(out(
        o,
        x.shape().to_vec(),
        Op::LayerNorm {
            x: x.clone(),
            w: w.clone(),
            b: b.clone(),
            mean: Storage::Cuda(mean),
            rstd: Storage::Cuda(rstd),
        },
    ))
}

pub(crate) fn rmsnorm(x: &Tensor, w: &Tensor, eps: f32) -> Option<Tensor> {
    let rt = gpu(&[x, w], "rmsnorm")?;
    let c = w.numel();
    let rows = x.numel().checked_div(c).unwrap_or(0);
    let run = || -> Result<(CudaBuf, CudaBuf), CudaError> {
        let mut o = rt.alloc(x.numel())?;
        let mut rstd = rt.alloc(rows)?;
        if rows > 0 {
            rt.kernels.rmsnorm_rows(
                &rt.stream,
                dbuf(x).buf(),
                dbuf(w).buf(),
                eps,
                o.buf_mut(),
                rstd.buf_mut(),
            )?;
        }
        Ok((o, rstd))
    };
    let (o, rstd) = ok(run(), "rmsnorm");
    Some(out(
        o,
        x.shape().to_vec(),
        Op::RmsNorm {
            x: x.clone(),
            w: w.clone(),
            rstd: Storage::Cuda(rstd),
        },
    ))
}

/// RoPE with the host tables `cos`/`sin` (`[t, d/2]`). Gives the tables back (`Err`) when `a` is
/// on the CPU, so the CPU path can use them.
pub(crate) fn rope(
    a: &Tensor,
    cos: Vec<f32>,
    sin: Vec<f32>,
    t: usize,
) -> Result<Tensor, (Vec<f32>, Vec<f32>)> {
    let Some(rt) = gpu(&[a], "rope") else {
        return Err((cos, sin));
    };
    let d = last_dim(a.shape());
    let run = || -> Result<CudaBuf, CudaError> {
        let (cb, sb) = (rt.upload(&cos)?, rt.upload(&sin)?);
        let mut o = rt.alloc(a.numel())?;
        rt.kernels.rope(
            &rt.stream,
            dbuf(a).buf(),
            cb.buf(),
            sb.buf(),
            t,
            d,
            false,
            o.buf_mut(),
        )?;
        Ok(o)
    };
    let o = ok(run(), "rope");
    Ok(out(
        o,
        a.shape().to_vec(),
        Op::Rope {
            a: a.clone(),
            cos,
            sin,
            t,
        },
    ))
}

pub(crate) fn repeat_interleave(
    a: &Tensor,
    dim: usize,
    reps: usize,
    shape: Vec<usize>,
) -> Option<Tensor> {
    let rt = gpu(&[a], "repeat_interleave")?;
    let (outer, n, inner) = split_dims(a.shape(), dim);
    let run = || -> Result<CudaBuf, CudaError> {
        let mut o = rt.alloc(numel(&shape))?;
        rt.kernels.repeat_interleave(
            &rt.stream,
            dbuf(a).buf(),
            outer,
            n,
            reps,
            inner,
            o.buf_mut(),
        )?;
        Ok(o)
    };
    let o = ok(run(), "repeat_interleave");
    Some(out(
        o,
        shape,
        Op::RepeatInterleave {
            a: a.clone(),
            dim,
            reps,
        },
    ))
}

pub(crate) fn embedding(table: &Tensor, ids: &[usize], ids_shape: &[usize]) -> Option<Tensor> {
    let rt = gpu(&[table], "embedding")?;
    let (v, c) = (table.shape()[0], table.shape()[1]);
    for &id in ids {
        assert!(id < v, "token id {id} out of range for vocab {v}");
    }
    let run = || -> Result<CudaBuf, CudaError> {
        let idb = ferrite_cuda::token_ids(&rt.stream, ids, v)?;
        let mut o = rt.alloc(ids.len() * c)?;
        rt.kernels
            .embedding(&rt.stream, dbuf(table).buf(), v, c, &idb, o.buf_mut())?;
        rt.defer_drop(Box::new(idb));
        Ok(o)
    };
    let o = ok(run(), "embedding");
    let mut shape = ids_shape.to_vec();
    shape.push(c);
    Some(out(
        o,
        shape,
        Op::Embedding {
            table: table.clone(),
            ids: ids.to_vec(),
        },
    ))
}

/// Mean cross-entropy (`ignore == None`) or the masked variant.
pub(crate) fn cross_entropy(
    logits: &Tensor,
    targets: &[usize],
    ignore: Option<usize>,
) -> Option<Tensor> {
    let name = if ignore.is_some() {
        "cross_entropy_masked"
    } else {
        "cross_entropy"
    };
    let rt = gpu(&[logits], name)?;
    let (n, v) = (logits.shape()[0], logits.shape()[1]);
    for &t in targets {
        if Some(t) != ignore {
            assert!(t < v, "target {t} out of range for vocab {v}");
        }
    }
    let run = || -> Result<(CudaBuf, CudaBuf, usize), CudaError> {
        let tb = Targets::upload(&rt.stream, targets, v, ignore)?;
        let mut probs = rt.alloc(n * v)?;
        let mut rows = rt.alloc(n)?;
        rt.kernels.cross_entropy_forward(
            &rt.stream,
            dbuf(logits).buf(),
            &tb,
            probs.buf_mut(),
            rows.buf_mut(),
        )?;
        let n_valid = tb.n_valid();
        rt.defer_drop(Box::new(tb));
        // mean over the counted rows, in f64 (0/0 = NaN when none is counted, as on the CPU)
        let loss = sum_buf(&rt, &rows, n_valid as f64)?;
        Ok((loss, probs, n_valid))
    };
    let (loss, probs, n_valid) = ok(run(), name);
    let op = match ignore {
        None => Op::CrossEntropy {
            logits: logits.clone(),
            targets: targets.to_vec(),
            probs: Storage::Cuda(probs),
        },
        Some(ignore_index) => Op::CrossEntropyMasked {
            logits: logits.clone(),
            targets: targets.to_vec(),
            ignore_index,
            probs: Storage::Cuda(probs),
            n_valid,
        },
    };
    Some(out(loss, vec![1], op))
}

/// `sum_dim` / `mean_dim`.
pub(crate) fn sum_dim(a: &Tensor, dim: usize, keepdim: bool, mean: bool) -> Option<Tensor> {
    let name = if mean { "mean_dim" } else { "sum_dim" };
    let rt = gpu(&[a], name)?;
    let (outer, n, inner) = split_dims(a.shape(), dim);
    let run = || -> Result<CudaBuf, CudaError> {
        let mut o = rt.alloc(outer * inner)?;
        rt.kernels.sum_dim(
            &rt.stream,
            dbuf(a).buf(),
            outer,
            n,
            inner,
            mean,
            o.buf_mut(),
        )?;
        Ok(o)
    };
    let o = ok(run(), name);
    let mut shape = a.shape().to_vec();
    if keepdim {
        shape[dim] = 1;
    } else {
        shape.remove(dim);
    }
    let op = if mean {
        Op::MeanDim { a: a.clone(), dim }
    } else {
        Op::SumDim { a: a.clone(), dim }
    };
    Some(out(o, shape, op))
}

pub(crate) fn concat(tensors: &[&Tensor], dim: usize, shape: Vec<usize>) -> Option<Tensor> {
    let rt = gpu(tensors, "concat")?;
    let (outer, total, inner) = split_dims(&shape, dim);
    let run = || -> Result<CudaBuf, CudaError> {
        let mut o = rt.alloc(numel(&shape))?;
        let mut start = 0;
        for t in tensors {
            let len = t.shape()[dim];
            let copy = SliceCopy {
                outer,
                src_dim: len,
                src_start: 0,
                dst_dim: total,
                dst_start: start,
                len,
                inner,
            };
            rt.kernels
                .slice_copy(&rt.stream, dbuf(t).buf(), o.buf_mut(), &copy)?;
            start += len;
        }
        Ok(o)
    };
    let o = ok(run(), "concat");
    Some(out(
        o,
        shape,
        Op::Concat {
            parts: tensors.iter().map(|&t| t.clone()).collect(),
            dim,
        },
    ))
}
