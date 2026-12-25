//! The [`Module`] trait: a layer that owns named parameters, possibly through child layers.
//!
//! A module lists its parameters to a visitor, each under a *local* dotted name, in a fixed
//! order. A parent visits its children with [`visit_child`], which prefixes their names with the
//! child's name, so the full name of a parameter is the path of field names that leads to it:
//! `h0.attn.qkv.w` is the weight of the `qkv` [`Linear`](crate::layers::Linear) of the attention of
//! block 0. Everything else (the parameter list, counts, freezing) is derived from that one method.
//!
//! The order is the order of the `visit_parameters` calls, so it is deterministic and does not
//! depend on hashing; [`Gpt`](crate::Gpt) relies on it for checkpoint names and for the parameter
//! order the optimizer state is stored in.
//!
//! # Freezing
//!
//! A parameter is *frozen* when its tensor does not track gradients
//! ([`Tensor::set_requires_grad`]`(false)`). The flag lives in the tensor, so it is shared by every
//! handle to it (the model's field, the list given to the optimizer, a checkpoint writer):
//!
//! - backward computes no gradient for a frozen parameter (in particular no weight-gradient
//!   matmul), and an op whose inputs are all frozen or constant records nothing;
//! - [`AdamW`](crate::AdamW) leaves a frozen parameter's weights, moments and update count exactly
//!   as they are, even if a stale gradient is still attached;
//! - [`clip_grad_norm`](crate::clip_grad_norm) ignores it.
//!
//! [`Module::freeze`] / [`Module::unfreeze`] switch every parameter under a name prefix.
//!
//! # Wrapping a layer (adapters)
//!
//! The trait is object safe and a module decides the names of its own parameters, so a wrapper
//! can extend a layer without renaming it: a LoRA adapter around a `Linear` can visit the base
//! weights under their original local names (`w`, `b`) and add its own (`lora_a`, `lora_b`),
//! which keeps base checkpoints loadable and lets `freeze("")` + `unfreeze` of the adapter names
//! train only the adapter.

use ferrite_core::{Device, DeviceError, Tensor};

/// A layer that owns parameters. See the [module docs](self).
pub trait Module {
    /// Call `f(name, tensor)` for every parameter, in a fixed order, with names local to this
    /// module (`"w"`, `"qkv.b"`, ...). Implementations list their own tensors directly and their
    /// child modules through [`visit_child`].
    fn visit_parameters(&self, f: &mut dyn FnMut(&str, &Tensor));

    /// Every parameter with its full dotted name, in visiting order. Cheap: clones handles, not
    /// data.
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        self.visit_parameters(&mut |n, t| out.push((n.to_string(), t.clone())));
        out
    }

    /// The parameter tensors in visiting order (what [`AdamW::new`](crate::AdamW::new) takes).
    fn parameter_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        self.visit_parameters(&mut |_, t| out.push(t.clone()));
        out
    }

    /// The parameters that are not frozen, with their names, in visiting order.
    fn trainable_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        self.visit_parameters(&mut |n, t| {
            if t.is_tracked() {
                out.push((n.to_string(), t.clone()));
            }
        });
        out
    }

    /// Total number of parameter values (frozen or not).
    fn parameter_count(&self) -> usize {
        let mut n = 0;
        self.visit_parameters(&mut |_, t| n += t.numel());
        n
    }

    /// Number of parameter values that are not frozen.
    fn trainable_parameter_count(&self) -> usize {
        let mut n = 0;
        self.visit_parameters(&mut |_, t| {
            if t.is_tracked() {
                n += t.numel();
            }
        });
        n
    }

    /// Freeze every parameter whose name is `prefix` or starts with `prefix.` (so `"h1"` matches
    /// `h1.ln1.w` but not `h10.ln1.w`); `""` matches everything. Returns how many parameters
    /// matched (0 usually means a misspelt prefix). See the [module docs](self) for what freezing
    /// does.
    fn freeze(&self, prefix: &str) -> usize {
        set_trainable(self, prefix, false)
    }

    /// Undo [`Module::freeze`] for every parameter under `prefix` (same matching rule). Returns
    /// how many parameters matched.
    fn unfreeze(&self, prefix: &str) -> usize {
        set_trainable(self, prefix, true)
    }

    /// Move every parameter (and its gradient) to `device` in place
    /// ([`Tensor::move_to`]): every handle to a parameter sees the move, including the list an
    /// optimizer holds. With the `cuda` feature, `model.move_to(Device::Cuda(0))` runs the
    /// model's forward and backward on the GPU.
    ///
    /// # Panics
    /// As [`Module::try_move_to`] would return an error.
    fn move_to(&self, device: Device) {
        self.try_move_to(device)
            .unwrap_or_else(|e| panic!("move_to({device}): {e}"));
    }

    /// [`Module::move_to`] returning the first error (a CUDA device without the `cuda` feature, a
    /// missing device, a failed copy). Parameters visited before the failure have moved.
    fn try_move_to(&self, device: Device) -> Result<(), DeviceError> {
        let mut result = Ok(());
        self.visit_parameters(&mut |_, t| {
            if result.is_ok() {
                result = t.try_move_to(device);
            }
        });
        result
    }
}

/// Visit `child`'s parameters as `name.<child's local name>`. A child whose local name is empty
/// is listed under `name` itself.
pub fn visit_child(name: &str, child: &dyn Module, f: &mut dyn FnMut(&str, &Tensor)) {
    child.visit_parameters(&mut |n, t| {
        if n.is_empty() {
            f(name, t)
        } else {
            f(&format!("{name}.{n}"), t)
        }
    });
}

/// Whether the dotted `name` is `prefix` itself or lies under it.
pub fn name_matches(name: &str, prefix: &str) -> bool {
    prefix.is_empty()
        || name
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

fn set_trainable<M: Module + ?Sized>(m: &M, prefix: &str, on: bool) -> usize {
    let mut n = 0;
    m.visit_parameters(&mut |name, t| {
        if name_matches(name, prefix) {
            t.set_requires_grad(on);
            n += 1;
        }
    });
    n
}
