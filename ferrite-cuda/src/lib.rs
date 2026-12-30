//! ferrite-cuda: Ferrite's CUDA backend, written against the raw C APIs (no CUDA crates).
//!
//! Layers, bottom up:
//!
//! - `ffi` — `extern "C"` declarations for the CUDA driver API, cuBLAS and NVRTC.
//! - `device` — `Context` (a device's primary context), `Stream`, `DeviceBuffer` (RAII
//!   device memory with host↔device copies, ranged and peer-to-peer device copies), `Event`
//!   (GPU-side timing) and `PeerView` (another thread's allocation, for the data-parallel
//!   all-reduce).
//! - `nvrtc` — run-time compilation of CUDA C++ source to PTX and loading it as a `Module`.
//! - `kernels` — Ferrite's own kernels ([`source::SOURCE`]): add, mul, scale, GELU, SiLU, row
//!   softmax, LayerNorm forward, embedding gather.
//! - `blas` — `Blas`: cuBLAS SGEMM for row-major matrices, plain and strided-batched, `A·B`,
//!   `A·Bᵀ` and `Aᵀ·B` (the last for matmul backward); and the same products with fp16 operands
//!   and f32 accumulation (`cublasGemmEx`, tensor cores), for mixed precision (M8).
//! - `ops` — the autograd kernels (`ops.cu`): broadcasting binary ops and their reductions,
//!   unary ops and derivatives, f64 sums, permute / slice / repeat copies, causal softmax,
//!   LayerNorm / RMSNorm backward, RoPE, deterministic embedding backward, fused cross-entropy,
//!   AdamW, and the f32 ↔ fp16 conversions. ferrite-core's `cuda` feature builds its device
//!   tensors on these.
//!
//! Everything that touches the GPU is behind the **`cuda`** cargo feature, which is also what makes
//! `build.rs` link `libcuda`, `libcublas` and `libnvrtc`. Without it (the default, and what CI
//! builds) the crate contains only the device-independent parts, all unit-tested on the CPU:
//! [`error`], [`gemm`] (how a row-major product maps onto column-major cuBLAS), [`geom`] (the
//! index geometry of the broadcasting / permuting kernels), [`half`] (the fp16 type and its
//! host conversions) and [`source`] (kernel source and launch geometry).
//!
//! Every fallible call returns [`Result`]; a failing CUDA call becomes a [`CudaError`] naming the
//! call and the library's error name. Nothing in the library panics on a CUDA failure.
//!
//! ferrite-core's optional `cuda` feature puts its tensors on the GPU through this crate
//! (`docs/guide/07-gpu.md`, §7.2).

pub mod error;
pub mod gemm;
pub mod geom;
pub mod half;
pub mod source;

#[cfg(feature = "cuda")]
mod blas;
#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
#[allow(dead_code, missing_docs)] // C declarations, used selectively by the wrappers
mod ffi;
#[cfg(feature = "cuda")]
pub mod kernels;
#[cfg(feature = "cuda")]
mod nvrtc;
#[cfg(feature = "cuda")]
pub mod ops;

#[cfg(feature = "cuda")]
pub use blas::Blas;
#[cfg(feature = "cuda")]
pub use device::{
    Context, DeviceBuffer, DeviceCopy, Event, PeerView, Stream, device_count, driver_version,
};
#[cfg(feature = "cuda")]
pub use kernels::{Kernels, token_ids};
#[cfg(feature = "cuda")]
pub use nvrtc::{Module, compile_ptx, nvrtc_version};

pub use error::{CudaError, Result};
pub use half::F16;
