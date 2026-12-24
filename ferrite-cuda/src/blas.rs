//! cuBLAS SGEMM for row-major Ferrite matrices. The layout mapping (why the operands swap and
//! nothing is transposed in memory) is in [`crate::gemm`] and is tested on the CPU.

use std::ffi::{CStr, c_int};

use crate::device::{DeviceBuffer, Stream};
use crate::error::{CudaError, Result};
use crate::ffi::{self, cublasHandle_t, cublasStatus_t};
use crate::gemm::RowMajorGemm;

fn blas_check(code: cublasStatus_t, call: &'static str) -> Result<()> {
    if code == ffi::CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    // SAFETY: returns a static NUL-terminated string for any value ("unknown" ones included).
    let p = unsafe { ffi::cublasGetStatusName(code) };
    let name = if p.is_null() {
        "unknown cublasStatus_t".to_string()
    } else {
        // SAFETY: non-null, static, NUL-terminated.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };
    Err(CudaError::Blas { call, code, name })
}

/// A cuBLAS handle bound to one [`Stream`]: every GEMM it runs is queued on that stream, in order
/// with the stream's kernels and copies. Borrowing the stream keeps it alive.
#[derive(Debug)]
pub struct Blas<'s> {
    handle: cublasHandle_t,
    stream: &'s Stream,
}

impl<'s> Blas<'s> {
    /// Create a cuBLAS handle on `stream`'s device and bind it to `stream`.
    pub fn new(stream: &'s Stream) -> Result<Blas<'s>> {
        stream.context().bind()?;
        let mut handle: cublasHandle_t = std::ptr::null_mut();
        // SAFETY: a current (primary) context; we own the handle, destroyed in Drop.
        blas_check(
            unsafe { ffi::cublasCreate_v2(&mut handle) },
            "cublasCreate_v2",
        )?;
        let blas = Blas { handle, stream };
        // SAFETY: live handle and stream (the stream outlives `'s`).
        blas_check(
            unsafe { ffi::cublasSetStream_v2(blas.handle, stream.raw()) },
            "cublasSetStream_v2",
        )?;
        Ok(blas)
    }

    /// cuBLAS's version number (e.g. 130101 for 13.1.1).
    pub fn version(&self) -> Result<i32> {
        let mut v: c_int = 0;
        // SAFETY: live handle; writes one int.
        blas_check(
            unsafe { ffi::cublasGetVersion_v2(self.handle, &mut v) },
            "cublasGetVersion_v2",
        )?;
        Ok(v)
    }

    /// `c = a · op(b)` in row-major layout, shapes per `g` (see [`RowMajorGemm`]). Queued on the
    /// handle's stream; `c` is overwritten. Errors on length or context mismatches and on
    /// dimensions beyond cuBLAS's 32-bit `int`.
    pub fn gemm(
        &self,
        g: &RowMajorGemm,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        c: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        for (buf, want, what) in [
            (a.len(), g.a_len()?, "a"),
            (b.len(), g.b_len()?, "b"),
            (c.len(), g.c_len()?, "c"),
        ] {
            if buf != want {
                return Err(CudaError::invalid(format!(
                    "gemm {g:?}: `{what}` has {buf} elements, expected {want}"
                )));
            }
        }
        for buf in [a.context(), b.context(), c.context()] {
            if !std::rc::Rc::ptr_eq(buf, self.stream.context()) {
                return Err(CudaError::invalid("gemm: buffer from another context"));
            }
        }
        if c.is_empty() {
            return Ok(()); // batch, M or N is 0
        }
        if g.k == 0 {
            // an empty sum: C = 0 (don't rely on cuBLAS's quick-return rules for k = 0)
            return c.fill_zero(self.stream);
        }
        let call = g.cublas_call()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        // cuBLAS's first operand is our B, its second is our A (crate::gemm explains why)
        let (pa, pb, pc) = (
            b.device_ptr() as *const f32,
            a.device_ptr() as *const f32,
            c.device_ptr() as *mut f32,
        );
        self.stream.context().bind()?;
        if call.batch == 1 {
            // SAFETY: the pointers are live device allocations of the lengths checked above,
            // which are exactly what the (m, n, k, ld*) of `call` address.
            blas_check(
                unsafe {
                    ffi::cublasSgemm_v2(
                        self.handle,
                        call.transa.raw(),
                        call.transb.raw(),
                        call.m,
                        call.n,
                        call.k,
                        &alpha,
                        pa,
                        call.lda,
                        pb,
                        call.ldb,
                        &beta,
                        pc,
                        call.ldc,
                    )
                },
                "cublasSgemm_v2",
            )
        } else {
            // SAFETY: as above, with `batch` matrices at the given strides inside each buffer.
            blas_check(
                unsafe {
                    ffi::cublasSgemmStridedBatched(
                        self.handle,
                        call.transa.raw(),
                        call.transb.raw(),
                        call.m,
                        call.n,
                        call.k,
                        &alpha,
                        pa,
                        call.lda,
                        call.stride_a,
                        pb,
                        call.ldb,
                        call.stride_b,
                        &beta,
                        pc,
                        call.ldc,
                        call.stride_c,
                        call.batch,
                    )
                },
                "cublasSgemmStridedBatched",
            )
        }
    }
}

impl Drop for Blas<'_> {
    fn drop(&mut self) {
        // SAFETY: we own the handle.
        unsafe {
            let _ = self.stream.context().bind();
            ffi::cublasDestroy_v2(self.handle);
        }
    }
}
