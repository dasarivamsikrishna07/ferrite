//! Where a tensor's storage lives.
//!
//! Every tensor is on exactly one [`Device`]. Without the `cuda` feature that is always
//! [`Device::Cpu`]; with it, [`Tensor::to`](crate::Tensor::to) copies a tensor to a GPU (a
//! differentiable op) and [`Tensor::move_to`](crate::Tensor::move_to) moves a leaf in place.
//! Ops require all their operands on one device and run there: mixing devices is an error, never
//! an implicit copy, so no PCIe transfer can hide in a training step.

use std::fmt;

/// A compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host memory and ferrite-core's CPU kernels (the reference implementation).
    #[default]
    Cpu,
    /// CUDA device `ordinal` (needs the `cuda` feature and a GPU).
    Cuda(usize),
}

impl Device {
    /// Whether this is a CUDA device.
    pub fn is_cuda(self) -> bool {
        matches!(self, Device::Cuda(_))
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda(i) => write!(f, "cuda:{i}"),
        }
    }
}

/// A tensor's values (or gradient): host memory, or a buffer on a GPU.
pub(crate) enum Storage {
    Cpu(Vec<f32>),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::CudaBuf),
}

impl Storage {
    pub(crate) fn len(&self) -> usize {
        match self {
            Storage::Cpu(v) => v.len(),
            #[cfg(feature = "cuda")]
            Storage::Cuda(b) => b.len(),
        }
    }

    pub(crate) fn device(&self) -> Device {
        match self {
            Storage::Cpu(_) => Device::Cpu,
            #[cfg(feature = "cuda")]
            Storage::Cuda(b) => b.device(),
        }
    }

    /// The host values of CPU storage.
    ///
    /// # Panics
    /// On device storage. Callers are CPU code paths, which only run when every operand (and so
    /// everything an op saved) is on the CPU; reaching this with device storage is a bug in
    /// ferrite-core, not a user error (user-facing accessors check the device first).
    pub(crate) fn host(&self) -> &[f32] {
        match self {
            Storage::Cpu(v) => v,
            #[cfg(feature = "cuda")]
            Storage::Cuda(b) => panic!(
                "internal: host access to {} storage in a CPU code path",
                b.device()
            ),
        }
    }
}
