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
//!
//! Devices: every tensor lives on one [`Device`]. The default build is CPU-only. With the
//! **`cuda`** feature, [`Tensor::to`] / [`Tensor::move_to`] put tensors on a GPU and the ops
//! listed in `docs/guide/07-gpu.md` §7.2 run there, forward and backward, through
//! `ferrite-cuda` (cuBLAS for matmuls, Ferrite's own NVRTC kernels for the rest). The graph, the
//! `Op` records, version counters and the backward walk are the same on both devices; each op
//! dispatches on its operands' device at the kernel boundary. Operands on different devices are a
//! panic, never an implicit copy. Every op has a GPU implementation. [`optim`] holds the
//! optimizer primitives (fused AdamW, per-tensor gradient norms, gradient scaling) that let
//! ferrite-nn's optimizer run on the device too. [`precision`] switches GPU matrix products to
//! fp16 operands with f32 accumulation (tensor cores; mixed precision, M8) while every tensor
//! stays f32. [`ddp`] runs one replica per device (one thread each) and all-reduces their
//! gradients: synchronous data parallelism over several GPUs.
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
#[cfg(feature = "cuda")]
mod cuda;
pub mod ddp;
mod device;
pub mod error;
/// The raw CPU kernels on plain slices, public so inference paths without autograd (the KV-cache
/// decoder in ferrite-nn) run exactly the same arithmetic as the tensor ops.
pub mod kernels;
mod ops;
mod ops_ext;
pub mod optim;
pub mod precision;
/// Weight-only INT8 / INT4 matrices for CPU inference ([`kernels::qmatmul`]).
pub mod quant;
pub mod safetensors;
mod tensor;

pub use device::{Device, cuda_memory_info, cuda_synchronize};
pub use error::{AutogradError, DeviceError, ShapeError};
pub use optim::{AdamWHyper, grad_squared_norms};
pub use precision::{
    MatmulPrecision, matmul_precision, set_matmul_precision, with_matmul_precision,
};
pub use tensor::{Tensor, checked_numel, is_grad_enabled, no_grad};
