//! The crate's error type. Every CUDA, cuBLAS and NVRTC status code that is not success becomes a
//! [`CudaError`] carrying the name of the failing call and the library's own name for the code
//! (`CUDA_ERROR_OUT_OF_MEMORY`, `CUBLAS_STATUS_INVALID_VALUE`, ...), so a failure on a remote
//! machine is diagnosable from the log line alone.

use std::fmt;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, CudaError>;

/// Everything that can go wrong talking to the GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// A CUDA driver API call (`cu*`) returned a non-zero `CUresult`.
    Driver {
        /// The driver function that failed, e.g. `"cuMemAlloc_v2"`.
        call: &'static str,
        /// The raw `CUresult` value.
        code: i32,
        /// `cuGetErrorName`, e.g. `"CUDA_ERROR_OUT_OF_MEMORY"`.
        name: String,
        /// `cuGetErrorString`, a human-readable description.
        message: String,
    },
    /// A cuBLAS call returned a non-zero `cublasStatus_t`.
    Blas {
        /// The cuBLAS function that failed, e.g. `"cublasSgemm_v2"`.
        call: &'static str,
        /// The raw status value.
        code: i32,
        /// `cublasGetStatusName`, e.g. `"CUBLAS_STATUS_INVALID_VALUE"`.
        name: String,
    },
    /// An NVRTC call failed; for compilation errors `log` holds the compiler output.
    Nvrtc {
        /// The NVRTC function that failed, e.g. `"nvrtcCompileProgram"`.
        call: &'static str,
        /// The raw `nvrtcResult` value.
        code: i32,
        /// `nvrtcGetErrorString`, e.g. `"NVRTC_ERROR_COMPILATION"`.
        name: String,
        /// The program log (empty unless the failure was a compilation).
        log: String,
    },
    /// The requested device ordinal does not exist.
    NoDevice {
        /// The ordinal that was asked for.
        requested: usize,
        /// How many CUDA devices the driver reported.
        available: usize,
    },
    /// The caller passed arguments the operation cannot accept (mismatched lengths, buffers from
    /// another context, sizes that overflow the 32-bit integers cuBLAS takes, ...).
    InvalidArgument(String),
}

impl CudaError {
    /// Shorthand for [`CudaError::InvalidArgument`].
    pub fn invalid(msg: impl Into<String>) -> CudaError {
        CudaError::InvalidArgument(msg.into())
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::Driver {
                call,
                code,
                name,
                message,
            } => write!(f, "{call} failed: {name} ({code}): {message}"),
            CudaError::Blas { call, code, name } => write!(f, "{call} failed: {name} ({code})"),
            CudaError::Nvrtc {
                call,
                code,
                name,
                log,
            } => {
                write!(f, "{call} failed: {name} ({code})")?;
                if !log.is_empty() {
                    write!(f, "\n--- NVRTC log ---\n{log}")?;
                }
                Ok(())
            }
            CudaError::NoDevice {
                requested,
                available,
            } => write!(
                f,
                "CUDA device {requested} requested but the driver reports {available} device(s)"
            ),
            CudaError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for CudaError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_names_the_call_and_the_code() {
        let e = CudaError::Driver {
            call: "cuMemAlloc_v2",
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            message: "out of memory".into(),
        };
        assert_eq!(
            e.to_string(),
            "cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (2): out of memory"
        );
        let e = CudaError::Nvrtc {
            call: "nvrtcCompileProgram",
            code: 6,
            name: "NVRTC_ERROR_COMPILATION".into(),
            log: "kernels.cu(3): error".into(),
        };
        assert!(
            e.to_string()
                .contains("--- NVRTC log ---\nkernels.cu(3): error")
        );
        assert!(
            CudaError::invalid("x")
                .to_string()
                .contains("invalid argument: x")
        );
    }
}
