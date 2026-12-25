//! Optimizer primitives that run where the parameters live: the fused AdamW update, per-tensor
//! squared gradient norms and in-place gradient scaling.
//!
//! ferrite-nn's `AdamW` and `clip_grad_norm` use these for parameters on a GPU, so the optimizer
//! part of a training step stays on the device: no gradient, weight or moment is copied to the
//! host, and the only value read back is one f64 per parameter for the global gradient norm (one
//! copy per device per step). On the CPU each function computes exactly what ferrite-nn's CPU
//! loops compute, operation for operation, so the two devices share one definition.

use crate::device::Storage;
use crate::tensor::Tensor;

/// The constants of one AdamW update ([`Tensor::adamw_update`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWHyper {
    /// Learning rate of this step.
    pub lr: f32,
    /// First-moment decay β1.
    pub beta1: f32,
    /// Second-moment decay β2.
    pub beta2: f32,
    /// ε added to √v̂.
    pub eps: f32,
    /// Decoupled weight decay λ for this parameter (0 for vectors).
    pub weight_decay: f32,
    /// Bias correction `1 − β1ᵗ` for this parameter's update count `t`.
    pub bc1: f32,
    /// Bias correction `1 − β2ᵗ`.
    pub bc2: f32,
}

impl Tensor {
    /// Whether this tensor has an accumulated gradient. Unlike `grad().is_some()` it copies
    /// nothing (and so never waits for a GPU).
    pub fn has_grad(&self) -> bool {
        self.0.grad.borrow().is_some()
    }

    /// Multiply the accumulated gradient by `s` in place, on its device (each element becomes
    /// `g · s` in f32, as `set_grad(g.map(|x| x * s))` would make it). No-op without a gradient.
    /// Does not bump [`Tensor::version`] (gradients are never saved for backward).
    ///
    /// # Panics
    /// If the GPU kernel launch fails.
    pub fn scale_grad(&self, s: f32) {
        let mut slot = self.0.grad.borrow_mut();
        match slot.as_mut() {
            None => {}
            Some(Storage::Cpu(g)) => g.iter_mut().for_each(|x| *x *= s),
            #[cfg(feature = "cuda")]
            Some(Storage::Cuda(g)) => crate::cuda::optim::scale_inplace(g, s),
        }
    }

    /// One AdamW update of this parameter from its accumulated gradient `g`, with first and
    /// second moments `m` and `v` (tensors with the same element count, on the same device),
    /// elementwise in f32:
    ///
    /// ```text
    /// m ← β1·m + (1−β1)·g        v ← β2·v + (1−β2)·g·g
    /// w ← w − lr·( (m / bc1) / (√(v / bc2) + ε) + λ·w )
    /// ```
    ///
    /// On a GPU this is one fused kernel (`ferrite_adamw`), bit-identical to the CPU loop (the
    /// kernels are compiled without FMA contraction and with IEEE division and square root). It
    /// is an in-place write: the versions of the parameter and both moments are bumped, as by
    /// [`Tensor::update_data`].
    ///
    /// # Panics
    /// If the parameter has no gradient, `m` or `v` has a different element count or device, `m`
    /// or `v` is the parameter itself, or the GPU kernel launch fails.
    pub fn adamw_update(&self, m: &Tensor, v: &Tensor, h: &AdamWHyper) {
        let n = self.numel();
        assert!(
            m.numel() == n && v.numel() == n,
            "adamw_update: moments of {} and {} elements for a parameter of {n}",
            m.numel(),
            v.numel()
        );
        let device = self.device();
        assert!(
            m.device() == device && v.device() == device,
            "adamw_update: parameter on {device}, moments on {} and {}",
            m.device(),
            v.device()
        );
        {
            let grad = self.0.grad.borrow();
            let g = grad
                .as_ref()
                .unwrap_or_else(|| panic!("adamw_update: the parameter has no gradient"));
            let mut w = self.0.data.borrow_mut();
            let mut ms = m.0.data.borrow_mut();
            let mut vs = v.0.data.borrow_mut();
            match (&mut *w, g, &mut *ms, &mut *vs) {
                (Storage::Cpu(w), Storage::Cpu(g), Storage::Cpu(m), Storage::Cpu(v)) => {
                    let (b1, b2) = (h.beta1, h.beta2);
                    for i in 0..w.len() {
                        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                        let mhat = m[i] / h.bc1;
                        let vhat = v[i] / h.bc2;
                        w[i] -= h.lr * (mhat / (vhat.sqrt() + h.eps) + h.weight_decay * w[i]);
                    }
                }
                #[cfg(feature = "cuda")]
                (Storage::Cuda(w), Storage::Cuda(g), Storage::Cuda(m), Storage::Cuda(v)) => {
                    crate::cuda::optim::adamw(w, g, m, v, h)
                }
                // a gradient lives on its tensor's device, and the devices were checked above
                #[cfg(feature = "cuda")]
                _ => panic!("internal: adamw_update storage on different devices"),
            }
        }
        for t in [self, m, v] {
            t.0.version.set(t.0.version.get() + 1);
        }
    }
}

/// `Σ g²` of each tensor's accumulated gradient, accumulated in f64 (`None` where a tensor has
/// no gradient), in the order given: the per-parameter terms of a global gradient norm.
///
/// CPU gradients are summed serially, exactly as ferrite-nn's CPU `clip_grad_norm` does. GPU
/// gradients are reduced on the device (two-stage f64 tree sums, so the last bits can differ from
/// the serial sum) into one buffer per device, which is copied back once: a whole norm costs one
/// synchronisation per device however many parameters there are.
///
/// # Panics
/// If a GPU kernel launch or the copy back fails.
pub fn grad_squared_norms(ts: &[&Tensor]) -> Vec<Option<f64>> {
    let mut out = vec![None; ts.len()];
    #[cfg(feature = "cuda")]
    let mut on_gpu = Vec::new();
    for (i, t) in ts.iter().enumerate() {
        match t.0.grad.borrow().as_ref() {
            None => {}
            Some(Storage::Cpu(g)) => {
                out[i] = Some(g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>());
            }
            #[cfg(feature = "cuda")]
            Some(Storage::Cuda(_)) => on_gpu.push(i),
        }
    }
    #[cfg(feature = "cuda")]
    crate::cuda::optim::squared_norms(ts, &on_gpu, &mut out);
    out
}
