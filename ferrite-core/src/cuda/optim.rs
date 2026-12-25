//! The GPU side of [`crate::optim`]: fused AdamW, in-place gradient scaling, and per-tensor f64
//! sums of squares gathered into one buffer per device.

use std::rc::Rc;

use ferrite_cuda::Kernels;
use ferrite_cuda::ops::{AdamWStep, f64_values, sum_scratch_len};

use super::{CudaBuf, Runtime, ok};
use crate::device::Storage;
use crate::optim::AdamWHyper;
use crate::tensor::Tensor;

pub(crate) fn scale_inplace(g: &mut CudaBuf, s: f32) {
    let rt = Rc::clone(g.rt());
    ok(
        rt.kernels.scale_inplace(&rt.stream, g.buf_mut(), s),
        "scale_grad",
    );
}

pub(crate) fn adamw(
    w: &mut CudaBuf,
    g: &CudaBuf,
    m: &mut CudaBuf,
    v: &mut CudaBuf,
    h: &AdamWHyper,
) {
    let rt = Rc::clone(w.rt());
    let step = AdamWStep {
        lr: h.lr,
        beta1: h.beta1,
        beta2: h.beta2,
        eps: h.eps,
        weight_decay: h.weight_decay,
        bc1: h.bc1,
        bc2: h.bc2,
    };
    ok(
        rt.kernels.adamw(
            &rt.stream,
            w.buf_mut(),
            g.buf(),
            m.buf_mut(),
            v.buf_mut(),
            &step,
        ),
        "adamw_update",
    );
}

/// Fill `out[i]` for every `i` in `idx` (tensors whose gradient is on a GPU) with that
/// gradient's `Σ g²`: one launch pair per gradient into one buffer per device, one copy back per
/// device.
pub(crate) fn squared_norms(ts: &[&Tensor], idx: &[usize], out: &mut [Option<f64>]) {
    let rt_of = |i: usize| match ts[i].0.grad.borrow().as_ref() {
        Some(Storage::Cuda(g)) => Rc::clone(g.rt()),
        _ => panic!("internal: gradient {i} is not on a GPU"),
    };
    let mut groups: Vec<(Rc<Runtime>, Vec<usize>)> = Vec::new();
    for &i in idx {
        let rt = rt_of(i);
        match groups.iter_mut().find(|(r, _)| Rc::ptr_eq(r, &rt)) {
            Some((_, members)) => members.push(i),
            None => groups.push((rt, vec![i])),
        }
    }
    for (rt, members) in groups {
        let run = || -> Result<Vec<f64>, ferrite_cuda::CudaError> {
            let longest = members.iter().map(|&i| ts[i].numel()).max().unwrap_or(0);
            let mut scratch = rt.alloc(sum_scratch_len(longest))?;
            let mut sums = rt.alloc(Kernels::f64_slots_len(members.len()))?;
            for (slot, &i) in members.iter().enumerate() {
                let grad = ts[i].0.grad.borrow();
                let Some(Storage::Cuda(g)) = grad.as_ref() else {
                    panic!("internal: gradient {i} is not on a GPU");
                };
                rt.kernels.sum_squares_slot(
                    &rt.stream,
                    g.buf(),
                    scratch.buf_mut(),
                    sums.buf_mut(),
                    slot,
                )?;
            }
            Ok(f64_values(&sums.to_host()?))
        };
        let values = ok(run(), "gradient norm");
        for (&i, v) in members.iter().zip(values) {
            out[i] = Some(v);
        }
    }
}
