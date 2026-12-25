//! Where a tensor's storage lives.
//!
//! Every tensor is on exactly one [`Device`]. Without the `cuda` feature that is always
//! [`Device::Cpu`]; with it, [`Tensor::to`](crate::Tensor::to) copies a tensor to a GPU (a
//! differentiable op) and [`Tensor::move_to`](crate::Tensor::move_to) moves a leaf in place.
//! Ops require all their operands on one device and run there: mixing devices is an error, never
//! an implicit copy, so no PCIe transfer can hide in a training step.

use std::fmt;

use crate::error::DeviceError;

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

/// Wait until all work queued on CUDA device `ordinal` (by this thread) has finished: for timing
/// a step without copying anything back.
///
/// # Errors
/// [`DeviceError::NotCompiled`] without the `cuda` feature; [`DeviceError::Cuda`] if the device
/// does not exist or the stream reports an error.
#[cfg(feature = "cuda")]
pub fn cuda_synchronize(ordinal: usize) -> Result<(), DeviceError> {
    crate::cuda::synchronize(ordinal)
}

/// Wait until all work queued on CUDA device `ordinal` has finished. This build has no `cuda`
/// feature, so it always returns [`DeviceError::NotCompiled`].
///
/// # Errors
/// Always [`DeviceError::NotCompiled`].
#[cfg(not(feature = "cuda"))]
pub fn cuda_synchronize(ordinal: usize) -> Result<(), DeviceError> {
    Err(DeviceError::NotCompiled {
        device: Device::Cuda(ordinal),
    })
}

/// `(free, total)` bytes of memory on CUDA device `ordinal`, as the driver reports them. Ferrite
/// keeps freed device buffers in a cache for reuse instead of returning them to the driver, so
/// after some training steps `total − free` is the most the run has needed at once (plus the
/// CUDA context), not what is live right now.
///
/// # Errors
/// As [`cuda_synchronize`].
#[cfg(feature = "cuda")]
pub fn cuda_memory_info(ordinal: usize) -> Result<(usize, usize), DeviceError> {
    crate::cuda::memory_info(ordinal)
}

/// `(free, total)` bytes of memory on CUDA device `ordinal`. This build has no `cuda` feature,
/// so it always returns [`DeviceError::NotCompiled`].
///
/// # Errors
/// Always [`DeviceError::NotCompiled`].
#[cfg(not(feature = "cuda"))]
pub fn cuda_memory_info(ordinal: usize) -> Result<(usize, usize), DeviceError> {
    Err(DeviceError::NotCompiled {
        device: Device::Cuda(ordinal),
    })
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
