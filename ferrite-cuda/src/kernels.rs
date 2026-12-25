//! Launch wrappers for the NVRTC-compiled kernels in `kernels.cu` ([`crate::source::SOURCE`]).
//!
//! [`Kernels::new`] compiles the whole source once for the context's GPU and loads it; each method
//! validates lengths and contexts, then queues one launch on the given stream. Every method has a
//! CPU twin in ferrite-core, named in its docs, and a parity test in `tests/parity.rs`.

use std::ffi::c_void;
use std::rc::Rc;

use crate::device::{Context, DeviceBuffer, Stream, check};
use crate::error::{CudaError, Result};
use crate::ffi::{self, CUfunction};
use crate::nvrtc::{Module, compile_ptx};
use crate::source::{
    ELEMENTWISE_BLOCK, KERNEL_NAMES, OP_KERNEL_NAMES, SOURCE, elementwise_grid, row_block,
};

#[derive(Clone, Copy)]
enum K {
    Add = 0,
    Mul,
    Scale,
    Gelu,
    Silu,
    Softmax,
    LayerNorm,
    Embedding,
}

/// The compiled kernel module and its function handles.
#[derive(Debug)]
pub struct Kernels {
    functions: [CUfunction; KERNEL_NAMES.len()],
    /// The autograd kernels of `ops.cu`, launched by the wrappers in `ops.rs`.
    op_functions: [CUfunction; OP_KERNEL_NAMES.len()],
    arch: String,
    ptx_bytes: usize,
    // declared last: the function handles above are only valid while the module is loaded
    module: Module,
}

/// A kernel parameter slot: the driver reads each argument through a pointer to it.
fn arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

fn len_i64(n: usize) -> Result<i64> {
    i64::try_from(n).map_err(|_| CudaError::invalid(format!("length {n} exceeds i64")))
}

impl Kernels {
    /// Compile the kernels with NVRTC for `ctx`'s compute capability (`compute_75` on a T4) and
    /// load them. Takes on the order of a second (NVRTC plus the driver's PTX JIT); do it once.
    ///
    /// Compiled with `--fmad=false`: the compiler may not contract `a·b + c` into a fused
    /// multiply-add, so every kernel rounds each operation as the CPU reference does (Rust never
    /// contracts). That is what lets several backward kernels reproduce the CPU's sums exactly.
    pub fn new(ctx: &Rc<Context>) -> Result<Kernels> {
        let (major, minor) = ctx.compute_capability();
        let arch = format!("compute_{major}{minor}");
        let ptx = compile_ptx(
            SOURCE,
            "ferrite_kernels.cu",
            &[
                &format!("--gpu-architecture={arch}"),
                "--std=c++17",
                "--fmad=false",
            ],
        )?;
        let module = Module::from_ptx(ctx, &ptx)?;
        let mut functions = [std::ptr::null_mut(); KERNEL_NAMES.len()];
        for (f, name) in functions.iter_mut().zip(KERNEL_NAMES) {
            *f = module.function(name)?;
        }
        let mut op_functions = [std::ptr::null_mut(); OP_KERNEL_NAMES.len()];
        for (f, name) in op_functions.iter_mut().zip(OP_KERNEL_NAMES) {
            *f = module.function(name)?;
        }
        Ok(Kernels {
            functions,
            op_functions,
            arch,
            ptx_bytes: ptx.len(),
            module,
        })
    }

    /// The virtual architecture the PTX was generated for, e.g. `"compute_75"`.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Size of the generated PTX in bytes.
    pub fn ptx_bytes(&self) -> usize {
        self.ptx_bytes
    }

    fn same_ctx(&self, stream: &Stream, bufs: &[&Rc<Context>]) -> Result<()> {
        let ctx = self.module.context();
        if !Rc::ptr_eq(ctx, stream.context()) || bufs.iter().any(|b| !Rc::ptr_eq(ctx, b)) {
            return Err(CudaError::invalid(
                "kernel launch mixes objects from different contexts",
            ));
        }
        Ok(())
    }

    /// [`Kernels::same_ctx`] for the wrappers in `ops.rs`.
    pub(crate) fn same_context(&self, stream: &Stream, bufs: &[&Rc<Context>]) -> Result<()> {
        self.same_ctx(stream, bufs)
    }

    /// Queue op kernel number `k` (an index into [`OP_KERNEL_NAMES`]) on `stream`.
    ///
    /// # Safety
    /// As [`Kernels::launch`]: `params` must match the kernel's C signature and every device
    /// pointer must address enough memory for the sizes passed.
    pub(crate) unsafe fn launch_op(
        &self,
        k: usize,
        stream: &Stream,
        grid: u32,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        if !Rc::ptr_eq(self.module.context(), stream.context()) {
            return Err(CudaError::invalid(
                "kernel launch on a stream of another context",
            ));
        }
        let f = *self
            .op_functions
            .get(k)
            .ok_or_else(|| CudaError::invalid(format!("no op kernel {k}")))?;
        self.module.context().bind()?;
        // SAFETY: the caller upholds the parameter contract; `f` belongs to the loaded module
        // and the stream to the same context (checked above).
        check(
            unsafe {
                ffi::cuLaunchKernel(
                    f,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    stream.raw(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// Queue `k` with `grid × block` threads on `stream`.
    ///
    /// # Safety
    /// `params` must point to values whose types and order match the kernel's C signature, and
    /// every device pointer among them must address enough memory for the sizes passed.
    unsafe fn launch(
        &self,
        k: K,
        stream: &Stream,
        grid: u32,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        self.module.context().bind()?;
        // SAFETY: the caller upholds the parameter contract; the function belongs to the loaded
        // module and the stream to the same context (checked by `same_ctx`).
        check(
            unsafe {
                ffi::cuLaunchKernel(
                    self.functions[k as usize],
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    stream.raw(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    fn same_shape_binary(
        &self,
        k: K,
        stream: &Stream,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(stream, &[a.context(), b.context(), out.context()])?;
        if a.len() != b.len() || a.len() != out.len() {
            return Err(CudaError::invalid(format!(
                "elementwise op on lengths {}, {} -> {}",
                a.len(),
                b.len(),
                out.len()
            )));
        }
        if a.is_empty() {
            return Ok(());
        }
        let (mut pa, mut pb, mut po, mut n) = (
            a.device_ptr(),
            b.device_ptr(),
            out.device_ptr(),
            len_i64(a.len())?,
        );
        let mut params = [arg(&mut pa), arg(&mut pb), arg(&mut po), arg(&mut n)];
        // SAFETY: matches `(const float*, const float*, float*, long long)`; all buffers hold n.
        unsafe {
            self.launch(
                k,
                stream,
                elementwise_grid(a.len()),
                ELEMENTWISE_BLOCK,
                &mut params,
            )
        }
    }

    fn elementwise_unary(
        &self,
        k: K,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(stream, &[x.context(), out.context()])?;
        if x.len() != out.len() {
            return Err(CudaError::invalid(format!(
                "elementwise op on length {} -> {}",
                x.len(),
                out.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let (mut px, mut po, mut n) = (x.device_ptr(), out.device_ptr(), len_i64(x.len())?);
        let mut params = [arg(&mut px), arg(&mut po), arg(&mut n)];
        // SAFETY: matches `(const float*, float*, long long)`; both buffers hold n.
        unsafe {
            self.launch(
                k,
                stream,
                elementwise_grid(x.len()),
                ELEMENTWISE_BLOCK,
                &mut params,
            )
        }
    }

    /// `out = a + b` elementwise (equal lengths). CPU twin: `Tensor::add` without broadcasting.
    pub fn add(
        &self,
        stream: &Stream,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_shape_binary(K::Add, stream, a, b, out)
    }

    /// `out = a * b` elementwise (equal lengths). CPU twin: `Tensor::mul` without broadcasting.
    pub fn mul(
        &self,
        stream: &Stream,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_shape_binary(K::Mul, stream, a, b, out)
    }

    /// `out = x * s`. CPU twin: `Tensor::scale`.
    pub fn scale(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        s: f32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(stream, &[x.context(), out.context()])?;
        if x.len() != out.len() {
            return Err(CudaError::invalid(format!(
                "scale on length {} -> {}",
                x.len(),
                out.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let (mut px, mut s, mut po, mut n) =
            (x.device_ptr(), s, out.device_ptr(), len_i64(x.len())?);
        let mut params = [arg(&mut px), arg(&mut s), arg(&mut po), arg(&mut n)];
        // SAFETY: matches `(const float*, float, float*, long long)`; both buffers hold n.
        unsafe {
            self.launch(
                K::Scale,
                stream,
                elementwise_grid(x.len()),
                ELEMENTWISE_BLOCK,
                &mut params,
            )
        }
    }

    /// GPT-2 tanh GELU elementwise. CPU twin: `ferrite_core::kernels::gelu`.
    pub fn gelu(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.elementwise_unary(K::Gelu, stream, x, out)
    }

    /// SiLU `x · sigmoid(x)` elementwise. CPU twin: `ferrite_core::kernels::silu`.
    pub fn silu(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.elementwise_unary(K::Silu, stream, x, out)
    }

    /// Row softmax of `scale · x` over rows of `cols` floats (`x.len()` a multiple of `cols`).
    /// CPU twin: `ferrite_core::kernels::softmax_scaled` on each row.
    pub fn softmax_rows(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        cols: usize,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(stream, &[x.context(), out.context()])?;
        // is_multiple_of(0) holds only for 0, which rejects cols = 0 with a non-empty x
        if x.len() != out.len() || !x.len().is_multiple_of(cols) {
            return Err(CudaError::invalid(format!(
                "softmax_rows: {} -> {} elements in rows of {cols}",
                x.len(),
                out.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let rows = x.len() / cols;
        let grid = u32::try_from(rows)
            .ok()
            .filter(|&g| g <= i32::MAX as u32)
            .ok_or_else(|| CudaError::invalid(format!("softmax_rows: {rows} rows")))?;
        let (mut px, mut po, mut r, mut c, mut s) = (
            x.device_ptr(),
            out.device_ptr(),
            len_i64(rows)?,
            len_i64(cols)?,
            scale,
        );
        let mut params = [
            arg(&mut px),
            arg(&mut po),
            arg(&mut r),
            arg(&mut c),
            arg(&mut s),
        ];
        // SAFETY: matches `(const float*, float*, long long, long long, float)`; rows·cols floats.
        unsafe { self.launch(K::Softmax, stream, grid, row_block(cols), &mut params) }
    }

    /// LayerNorm forward over rows of `c = w.len()` floats: `out = (x − μ)/√(σ² + eps) · w + b`,
    /// biased variance; also writes each row's mean and 1/std (`mean`, `rstd`, one per row).
    /// CPU twin: `ferrite_core::kernels::layernorm_rows` (which returns the same statistics).
    #[allow(clippy::too_many_arguments)] // mirrors the CPU kernel's inputs and outputs
    pub fn layernorm_rows(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        eps: f32,
        out: &mut DeviceBuffer<f32>,
        mean: &mut DeviceBuffer<f32>,
        rstd: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(
            stream,
            &[
                x.context(),
                w.context(),
                b.context(),
                out.context(),
                mean.context(),
                rstd.context(),
            ],
        )?;
        let c = w.len();
        let rows = x.len().checked_div(c).unwrap_or(0);
        let bad = b.len() != c
            || out.len() != x.len()
            || !x.len().is_multiple_of(c)
            || mean.len() != rows
            || rstd.len() != rows;
        if bad {
            return Err(CudaError::invalid(format!(
                "layernorm_rows: x {}, w {}, b {}, out {}, mean {}, rstd {}",
                x.len(),
                c,
                b.len(),
                out.len(),
                mean.len(),
                rstd.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let grid = u32::try_from(rows)
            .ok()
            .filter(|&g| g <= i32::MAX as u32)
            .ok_or_else(|| CudaError::invalid(format!("layernorm_rows: {rows} rows")))?;
        let (mut px, mut pw, mut pb, mut po, mut pm, mut pr) = (
            x.device_ptr(),
            w.device_ptr(),
            b.device_ptr(),
            out.device_ptr(),
            mean.device_ptr(),
            rstd.device_ptr(),
        );
        let (mut r, mut cc, mut e) = (len_i64(rows)?, len_i64(c)?, eps);
        let mut params = [
            arg(&mut px),
            arg(&mut pw),
            arg(&mut pb),
            arg(&mut po),
            arg(&mut pm),
            arg(&mut pr),
            arg(&mut r),
            arg(&mut cc),
            arg(&mut e),
        ];
        // SAFETY: matches `(const float* x3, float* x3, long long, long long, float)`; lengths
        // checked above.
        unsafe { self.launch(K::LayerNorm, stream, grid, row_block(c), &mut params) }
    }

    /// Embedding gather: row `i` of `out` (`ids.len() × channels`) is row `ids[i]` of `table`
    /// (`vocab × channels`). An id `>= vocab` yields a row of NaN (a kernel cannot return an
    /// error without a sync); [`token_ids`] validates ids on the host before upload.
    /// CPU twin: `Tensor::embedding`.
    pub fn embedding(
        &self,
        stream: &Stream,
        table: &DeviceBuffer<f32>,
        vocab: usize,
        channels: usize,
        ids: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.same_ctx(stream, &[table.context(), ids.context(), out.context()])?;
        let want_table = vocab.checked_mul(channels);
        let want_out = ids.len().checked_mul(channels);
        if want_table != Some(table.len()) || want_out != Some(out.len()) {
            return Err(CudaError::invalid(format!(
                "embedding: table {} for [{vocab}, {channels}], out {} for {} ids",
                table.len(),
                out.len(),
                ids.len()
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        let (mut pt, mut pi, mut po) = (table.device_ptr(), ids.device_ptr(), out.device_ptr());
        let (mut n, mut v, mut c) = (len_i64(ids.len())?, len_i64(vocab)?, len_i64(channels)?);
        let mut params = [
            arg(&mut pt),
            arg(&mut pi),
            arg(&mut po),
            arg(&mut n),
            arg(&mut v),
            arg(&mut c),
        ];
        // SAFETY: matches `(const float*, const unsigned int*, float*, long long x3)`; lengths
        // checked above.
        unsafe {
            self.launch(
                K::Embedding,
                stream,
                elementwise_grid(out.len()),
                ELEMENTWISE_BLOCK,
                &mut params,
            )
        }
    }
}

/// Upload token ids for [`Kernels::embedding`], rejecting any id `>= vocab` (or beyond `u32`)
/// with an error instead of letting the kernel produce NaN rows.
pub fn token_ids(stream: &Stream, ids: &[usize], vocab: usize) -> Result<DeviceBuffer<u32>> {
    let mut v = Vec::with_capacity(ids.len());
    for (i, &id) in ids.iter().enumerate() {
        if id >= vocab {
            return Err(CudaError::invalid(format!(
                "token id {id} at position {i} out of range for vocab {vocab}"
            )));
        }
        v.push(u32::try_from(id).map_err(|_| CudaError::invalid(format!("token id {id} > u32")))?);
    }
    DeviceBuffer::from_host(stream, &v)
}
