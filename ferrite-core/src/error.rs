//! Error types for the fallible entry points of ferrite-core.
//!
//! Convention: every `try_*` function returns one of these. The non-`try` function of the same
//! name keeps its original signature and panics with exactly the `Display` text of the error, so
//! the message is the same whichever entry point a caller uses.

use std::fmt;

/// A shape that cannot describe a tensor, or data that does not fit its shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// The product of the dimensions does not fit in `usize`.
    Overflow { shape: Vec<usize> },
    /// `data.len()` differs from the product of the dimensions.
    DataLength { len: usize, shape: Vec<usize> },
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeError::Overflow { shape } => {
                write!(f, "shape {shape:?}: element count overflows usize")
            }
            ShapeError::DataLength { len, shape } => {
                write!(f, "data length {len} does not match shape {shape:?}")
            }
        }
    }
}

impl std::error::Error for ShapeError {}

/// Why a backward pass refused to run. When `try_backward` returns one of these, no gradient
/// anywhere in the graph has been changed: the graph is validated before any op runs backward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutogradError {
    /// `backward()` (seed gradient 1.0) was called on a tensor with more than one element.
    NotScalar { shape: Vec<usize> },
    /// The explicit upstream gradient has the wrong number of elements.
    GradLength { expected: usize, got: usize },
    /// A tensor an op saved for its backward pass was modified in place (`update_data`) after
    /// the op ran, so the gradient would be computed from the wrong values.
    ModifiedInPlace {
        /// The op whose backward needs the tensor, e.g. `"matmul"`.
        op: &'static str,
        /// Which of that op's inputs, in argument order (0 = `self`).
        input: usize,
        /// `Tensor::id()` of the modified tensor.
        tensor_id: usize,
        /// The tensor's version when the op recorded it.
        saved_version: u64,
        /// The tensor's version at backward time.
        current_version: u64,
    },
}

impl fmt::Display for AutogradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AutogradError::NotScalar { shape } => write!(
                f,
                "backward() without an explicit gradient needs a scalar, got {shape:?}"
            ),
            AutogradError::GradLength { expected, got } => write!(
                f,
                "backward_with: gradient has {got} elements, the output has {expected}"
            ),
            AutogradError::ModifiedInPlace {
                op,
                input,
                tensor_id,
                saved_version,
                current_version,
            } => write!(
                f,
                "one of the tensors needed for gradient computation has been modified by an \
                 in-place operation: input {input} of `{op}` (tensor id {tensor_id}) is at \
                 version {current_version}, but `{op}` saved it at version {saved_version}. \
                 Run backward before updating it (e.g. before the optimizer step), or detach() \
                 a copy for the op"
            ),
        }
    }
}

impl std::error::Error for AutogradError {}

/// A device placement or transfer that cannot be done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceError {
    /// A CUDA device was requested from a build without the `cuda` feature.
    NotCompiled { device: crate::Device },
    /// The CUDA runtime failed (no such device, driver or NVRTC error, out of memory, ...);
    /// `message` is the underlying error's text, naming the failing call.
    Cuda { message: String },
    /// [`Tensor::try_move_to`](crate::Tensor::try_move_to) was called on the output of an op:
    /// only leaves (parameters, inputs) can change device in place.
    NotLeaf,
    /// A data-parallel group ([`crate::ddp`]) cannot be built or used: an invalid device list,
    /// replicas whose parameters differ, or another replica failed (the group is then aborted
    /// and every replica's next collective call returns this).
    DataParallel { message: String },
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::NotCompiled { device } => write!(
                f,
                "{device} requested, but ferrite-core was built without the `cuda` feature"
            ),
            DeviceError::Cuda { message } => write!(f, "CUDA error: {message}"),
            DeviceError::DataParallel { message } => write!(f, "data parallel: {message}"),
            DeviceError::NotLeaf => write!(
                f,
                "move_to() changes a leaf tensor's device in place; use to() for op outputs"
            ),
        }
    }
}

impl std::error::Error for DeviceError {}
