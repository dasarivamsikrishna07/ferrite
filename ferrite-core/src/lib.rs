//! ferrite-core: an f32 tensor with define-by-run reverse-mode automatic differentiation.
//!
//! Design in one paragraph: every [`Tensor`] is a reference-counted node. An operation computes its
//! output eagerly and, if gradients are enabled and any input needs one, records an `Op` that
//! remembers its inputs plus whatever the backward pass needs (softmax keeps its output,
//! layernorm keeps mean and 1/std). `loss.backward()` topologically sorts the graph reachable from
//! the loss and walks it in reverse; each op turns its output gradient into input gradients
//! (hand-derived, see docs/guide/03-backward-derivations.md). Storage is always contiguous
//! row-major and ops that rearrange memory (permute, narrow) copy. That keeps every kernel simple,
//! and the CPU engine is the reference any future backend (e.g. CUDA, not implemented yet) will be
//! tested against.
//!
//! In-place safety: [`Tensor::update_data`] bumps a per-tensor version counter. Ops record the
//! versions of the tensors their backward reads, and backward fails with
//! [`AutogradError::ModifiedInPlace`] (panics, for [`Tensor::backward`]) if one changed in between,
//! instead of silently computing gradients from the new values.
//!
//! Errors: the `try_*` functions ([`Tensor::try_from_vec`], [`Tensor::try_zeros`],
//! [`Tensor::try_backward`], ...) return [`ShapeError`] / [`AutogradError`]. The plain functions
//! keep their signatures and panic with the same message. Ops panic on shape mismatches between
//! their operands (a programming error, documented on each op).

mod broadcast;
pub mod error;
/// The raw CPU kernels on plain slices, public so inference paths without autograd (the KV-cache
/// decoder in ferrite-nn) run exactly the same arithmetic as the tensor ops.
pub mod kernels;
mod ops;
mod ops_ext;
pub mod safetensors;
mod tensor;

pub use error::{AutogradError, ShapeError};
pub use tensor::{Tensor, checked_numel, is_grad_enabled, no_grad};
