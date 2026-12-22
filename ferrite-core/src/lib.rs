//! ferrite-core: an f32 tensor with define-by-run reverse-mode automatic differentiation.
//!
//! Design in one paragraph: every [`Tensor`] is a reference-counted node. An operation computes its
//! output eagerly and, if gradients are enabled and any input needs one, records an `Op` that
//! remembers its inputs plus whatever the backward pass needs (softmax keeps its output,
//! layernorm keeps mean and 1/std). `loss.backward()` topologically sorts the graph reachable from
//! the loss and walks it in reverse; each op turns its output gradient into input gradients
//! (hand-derived, see docs/guide/03-backward-derivations.md). Storage is always contiguous
//! row-major and ops that rearrange memory (permute, narrow) copy. That keeps every kernel simple,
//! and the CPU engine is the reference the CUDA backend is tested against.

/// The raw CPU kernels on plain slices, public so inference paths without autograd (the KV-cache
/// decoder in ferrite-nn) run exactly the same arithmetic as the tensor ops.
pub mod kernels;
mod ops;
pub mod safetensors;
mod tensor;

pub use tensor::{Tensor, is_grad_enabled, no_grad};
