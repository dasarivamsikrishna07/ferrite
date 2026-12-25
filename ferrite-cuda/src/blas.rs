//! cuBLAS GEMMs for row-major Ferrite matrices: SGEMM (f32 everywhere) and, for mixed precision
//! (M8), `cublasGemmEx` with fp16 operands, f32 accumulation (`CUBLAS_COMPUTE_32F`) and an f32
//! result, which runs on the tensor cores of Volta and later GPUs (the T4 is Turing, sm_75). The
//! layout mapping (why the operands swap and nothing is transposed in memory) is in
//! [`crate::gemm`] and is tested on the CPU; it is the same for both element types.

use std::ffi::{CStr, c_int, c_void};
use std::rc::Rc;

use crate::device::{Context, DeviceBuffer, Stream};
use crate::error::{CudaError, Result};
use crate::ffi::{self, cublasHandle_t, cublasStatus_t};
use crate::gemm::{CublasGemm, RowMajorGemm, RowMajorGemmAt};
use crate::half::F16;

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

#[derive(Debug)]
enum StreamRef<'s> {
    Borrowed(&'s Stream),
    Shared(Rc<Stream>),
}

/// A cuBLAS handle bound to one [`Stream`]: every GEMM it runs is queued on that stream, in order
/// with the stream's kernels and copies. The handle keeps the stream alive, by borrowing it
/// ([`Blas::new`]) or by holding an `Rc` to it ([`Blas::shared`], for long-lived runtimes).
#[derive(Debug)]
pub struct Blas<'s> {
    handle: cublasHandle_t,
    stream: StreamRef<'s>,
}

impl<'s> Blas<'s> {
    /// Create a cuBLAS handle on `stream`'s device and bind it to `stream`.
    pub fn new(stream: &'s Stream) -> Result<Blas<'s>> {
        Blas::create(StreamRef::Borrowed(stream))
    }

    fn create(stream: StreamRef<'s>) -> Result<Blas<'s>> {
        let raw_stream = match &stream {
            StreamRef::Borrowed(s) => s.raw(),
            StreamRef::Shared(s) => s.raw(),
        };
        let ctx = match &stream {
            StreamRef::Borrowed(s) => Rc::clone(s.context()),
            StreamRef::Shared(s) => Rc::clone(s.context()),
        };
        ctx.bind()?;
        let mut handle: cublasHandle_t = std::ptr::null_mut();
        // SAFETY: a current (primary) context; we own the handle, destroyed in Drop.
        blas_check(
            unsafe { ffi::cublasCreate_v2(&mut handle) },
            "cublasCreate_v2",
        )?;
        let blas = Blas { handle, stream };
        // SAFETY: live handle and stream (the stream outlives the handle, see StreamRef).
        blas_check(
            unsafe { ffi::cublasSetStream_v2(blas.handle, raw_stream) },
            "cublasSetStream_v2",
        )?;
        Ok(blas)
    }

    /// The stream every GEMM of this handle is queued on.
    pub fn stream(&self) -> &Stream {
        match &self.stream {
            StreamRef::Borrowed(s) => s,
            StreamRef::Shared(s) => s,
        }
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
        self.check_ctx(&[a.context(), b.context(), c.context()])?;
        if c.is_empty() {
            return Ok(()); // batch, M or N is 0
        }
        if g.k == 0 {
            // an empty sum: C = 0 (don't rely on cuBLAS's quick-return rules for k = 0)
            return c.fill_zero(self.stream());
        }
        // cuBLAS's first operand is our B, its second is our A (crate::gemm explains why)
        self.run(&g.cublas_call()?, b, a, c)
    }

    /// [`Blas::gemm`] with fp16 operands: `c = a · op(b)` with `a` and `b` in fp16, products and
    /// sums in f32 (`CUBLAS_COMPUTE_32F`), `c` written in f32. cuBLAS uses tensor cores for it.
    /// Each output differs from the f32 GEMM of the *rounded* operands only by summation order;
    /// the rounding of the operands to fp16 (relative 2⁻¹¹ each) is the caller's.
    /// Errors as [`Blas::gemm`].
    pub fn gemm_f16(
        &self,
        g: &RowMajorGemm,
        a: &DeviceBuffer<F16>,
        b: &DeviceBuffer<F16>,
        c: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        check_lens(
            "gemm_f16",
            g,
            [a.len(), b.len(), c.len()],
            [g.a_len()?, g.b_len()?, g.c_len()?],
        )?;
        self.check_ctx(&[a.context(), b.context(), c.context()])?;
        if c.is_empty() {
            return Ok(());
        }
        if g.k == 0 {
            return c.fill_zero(self.stream());
        }
        self.run_f16(&g.cublas_call()?, b, a, c)
    }

    /// [`Blas::gemm_at`] with fp16 operands, f32 accumulation and an f32 result (see
    /// [`Blas::gemm_f16`]).
    pub fn gemm_at_f16(
        &self,
        g: &RowMajorGemmAt,
        a: &DeviceBuffer<F16>,
        b: &DeviceBuffer<F16>,
        c: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        check_lens(
            "gemm_at_f16",
            g,
            [a.len(), b.len(), c.len()],
            [g.a_len()?, g.b_len()?, g.c_len()?],
        )?;
        self.check_ctx(&[a.context(), b.context(), c.context()])?;
        if c.is_empty() {
            return Ok(());
        }
        if g.k == 0 {
            return c.fill_zero(self.stream());
        }
        self.run_f16(&g.cublas_call()?, b, a, c)
    }

    /// `c = aᵀ · b` in row-major layout, shapes per `g` (see [`RowMajorGemmAt`]): the weight
    /// gradient of a matmul. Errors as [`Blas::gemm`].
    pub fn gemm_at(
        &self,
        g: &RowMajorGemmAt,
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
                    "gemm_at {g:?}: `{what}` has {buf} elements, expected {want}"
                )));
            }
        }
        self.check_ctx(&[a.context(), b.context(), c.context()])?;
        if c.is_empty() {
            return Ok(());
        }
        if g.k == 0 {
            return c.fill_zero(self.stream());
        }
        self.run(&g.cublas_call()?, b, a, c)
    }

    fn check_ctx(&self, ctxs: &[&Rc<Context>]) -> Result<()> {
        for ctx in ctxs {
            if !Rc::ptr_eq(ctx, self.stream().context()) {
                return Err(CudaError::invalid("gemm: buffer from another context"));
            }
        }
        Ok(())
    }

    /// [`Blas::run`] through `cublasGemmEx` / `cublasGemmStridedBatchedEx`: fp16 operands, f32
    /// compute type and f32 result.
    fn run_f16(
        &self,
        call: &CublasGemm,
        first: &DeviceBuffer<F16>,
        second: &DeviceBuffer<F16>,
        c: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        // CUBLAS_COMPUTE_32F takes f32 alpha and beta
        let (alpha, beta) = (1.0f32, 0.0f32);
        let (pa, pb, pc) = (
            first.device_ptr() as *const c_void,
            second.device_ptr() as *const c_void,
            c.device_ptr() as *mut c_void,
        );
        let (pal, pbe) = (
            &alpha as *const f32 as *const c_void,
            &beta as *const f32 as *const c_void,
        );
        self.stream().context().bind()?;
        if call.batch == 1 {
            // SAFETY: live device allocations of the lengths the public wrappers checked against
            // `call` (fp16 operands, an f32 result), which is exactly what (m, n, k, ld*) address.
            blas_check(
                unsafe {
                    ffi::cublasGemmEx(
                        self.handle,
                        call.transa.raw(),
                        call.transb.raw(),
                        call.m,
                        call.n,
                        call.k,
                        pal,
                        pa,
                        ffi::CUDA_R_16F,
                        call.lda,
                        pb,
                        ffi::CUDA_R_16F,
                        call.ldb,
                        pbe,
                        pc,
                        ffi::CUDA_R_32F,
                        call.ldc,
                        ffi::CUBLAS_COMPUTE_32F,
                        ffi::CUBLAS_GEMM_DEFAULT,
                    )
                },
                "cublasGemmEx",
            )
        } else {
            // SAFETY: as above, with `batch` matrices at the given strides (in elements).
            blas_check(
                unsafe {
                    ffi::cublasGemmStridedBatchedEx(
                        self.handle,
                        call.transa.raw(),
                        call.transb.raw(),
                        call.m,
                        call.n,
                        call.k,
                        pal,
                        pa,
                        ffi::CUDA_R_16F,
                        call.lda,
                        call.stride_a,
                        pb,
                        ffi::CUDA_R_16F,
                        call.ldb,
                        call.stride_b,
                        pbe,
                        pc,
                        ffi::CUDA_R_32F,
                        call.ldc,
                        call.stride_c,
                        call.batch,
                        ffi::CUBLAS_COMPUTE_32F,
                        ffi::CUBLAS_GEMM_DEFAULT,
                    )
                },
                "cublasGemmStridedBatchedEx",
            )
        }
    }

    /// Run `call` with cuBLAS operands `first`, `second` into `c` (lengths already validated
    /// against the call by the public wrappers).
    fn run(
        &self,
        call: &CublasGemm,
        first: &DeviceBuffer<f32>,
        second: &DeviceBuffer<f32>,
        c: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        let (pa, pb, pc) = (
            first.device_ptr() as *const f32,
            second.device_ptr() as *const f32,
            c.device_ptr() as *mut f32,
        );
        self.stream().context().bind()?;
        if call.batch == 1 {
            // SAFETY: the pointers are live device allocations of the lengths the caller checked,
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

/// Error unless each buffer has the element count the GEMM shape needs (`a`, `b`, `c`).
fn check_lens(
    what: &str,
    g: &impl std::fmt::Debug,
    got: [usize; 3],
    want: [usize; 3],
) -> Result<()> {
    for ((buf, want), name) in got.into_iter().zip(want).zip(["a", "b", "c"]) {
        if buf != want {
            return Err(CudaError::invalid(format!(
                "{what} {g:?}: `{name}` has {buf} elements, expected {want}"
            )));
        }
    }
    Ok(())
}

impl Blas<'static> {
    /// [`Blas::new`] for a stream held by `Rc`: the handle owns a reference to the stream, so it
    /// has no borrow and can live in a long-lived runtime (ferrite-core's per-thread device state).
    pub fn shared(stream: Rc<Stream>) -> Result<Blas<'static>> {
        Blas::create(StreamRef::Shared(stream))
    }
}

impl Drop for Blas<'_> {
    fn drop(&mut self) {
        // SAFETY: we own the handle.
        unsafe {
            let _ = self.stream().context().bind();
            ffi::cublasDestroy_v2(self.handle);
        }
    }
}
