//! Device tensors on CUDA GPUs (feature `cuda`): the per-thread runtime, device storage with a
//! caching allocator, transfers, and gradient accumulation. The GPU forward passes are in
//! [`ops`], the backward passes in [`backward`], the optimizer primitives in [`optim`].
//!
//! - **Runtime.** `Tensor` is `Rc`-based and single-threaded, so each thread lazily creates one
//!   `{ Context, Stream, Blas, Kernels }` per device, in a thread-local. All work for a device is
//!   queued on that one stream, in order; only copies to the host (`to_vec`, `item`, `grad`,
//!   moving to the CPU) wait for it.
//! - **Storage.** A [`CudaBuf`] is a device allocation plus a handle to its runtime. Dropping it
//!   returns the allocation to a per-size free list instead of calling `cuMemFree` (which is
//!   slow and synchronising). Reuse is safe because all work is on one stream: a later kernel
//!   that writes a recycled buffer runs after every earlier kernel that read it. On an
//!   out-of-memory error the free lists are released (after a sync) and the allocation retried.
//! - **fp16 operands** of the mixed-precision GEMMs ([`HalfBuf`], `crate::precision`) are
//!   short-lived conversions with their own free lists, recycled the same way.
//! - **Index buffers** (token ids, cross-entropy targets, embedding groups) are `u32` buffers
//!   outside the free lists. They are kept alive until the next synchronisation instead of being
//!   freed while a queued kernel may still read them.
//! - **Errors.** Ops have no error channel (shape errors are panics throughout ferrite-core), so a
//!   failing CUDA call inside an op — out of memory, a driver error — panics with the call's
//!   error text ([`ok`]). Transfers have `try_*` variants that return [`DeviceError`].

pub(crate) mod backward;
pub(crate) mod ddp;
pub(crate) mod ops;
pub(crate) mod optim;

use std::any::Any;
use std::cell::{Ref, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use ferrite_cuda::{Blas, Context, CudaError, DeviceBuffer, F16, Kernels, Stream};

use crate::device::{Device, Storage};
use crate::error::DeviceError;
use crate::tensor::Tensor;

/// Index buffers retired since the last synchronisation; above this many, retiring one more
/// synchronises the stream and frees them all.
const MAX_RETIRED: usize = 4096;

/// One device's CUDA state for this thread.
pub(crate) struct Runtime {
    ordinal: usize,
    pub(crate) stream: Rc<Stream>,
    pub(crate) blas: Blas<'static>,
    pub(crate) kernels: Kernels,
    /// Free device allocations by element count.
    pool: RefCell<HashMap<usize, Vec<DeviceBuffer<f32>>>>,
    /// Free fp16 allocations by element count (GEMM operand conversions).
    half_pool: RefCell<HashMap<usize, Vec<DeviceBuffer<F16>>>>,
    /// Objects owning device memory that queued kernels may still read (see the module docs).
    retired: RefCell<Vec<Box<dyn Any>>>,
    ctx: Rc<Context>,
}

thread_local! {
    static RUNTIMES: RefCell<Vec<Option<Rc<Runtime>>>> = const { RefCell::new(Vec::new()) };
}

/// This thread's runtime for CUDA device `ordinal`, created on first use (NVRTC compiles the
/// kernels then: on the order of a second).
pub(crate) fn runtime(ordinal: usize) -> Result<Rc<Runtime>, CudaError> {
    RUNTIMES.with(|cell| {
        let mut all = cell.borrow_mut();
        if let Some(Some(rt)) = all.get(ordinal) {
            return Ok(Rc::clone(rt));
        }
        let ctx = Context::new(ordinal)?;
        let stream = Rc::new(Stream::new(&ctx)?);
        let blas = Blas::shared(Rc::clone(&stream))?;
        let kernels = Kernels::new(&ctx)?;
        let rt = Rc::new(Runtime {
            ordinal,
            stream,
            blas,
            kernels,
            pool: RefCell::new(HashMap::new()),
            half_pool: RefCell::new(HashMap::new()),
            retired: RefCell::new(Vec::new()),
            ctx,
        });
        if all.len() <= ordinal {
            all.resize(ordinal + 1, None);
        }
        all[ordinal] = Some(Rc::clone(&rt));
        Ok(rt)
    })
}

fn is_out_of_memory(e: &CudaError) -> bool {
    matches!(e, CudaError::Driver { name, .. } if name == "CUDA_ERROR_OUT_OF_MEMORY")
}

impl Runtime {
    pub(crate) fn device(&self) -> Device {
        Device::Cuda(self.ordinal)
    }

    /// `n` floats of uninitialised device memory (a recycled allocation when one fits).
    pub(crate) fn alloc(self: &Rc<Self>, n: usize) -> Result<CudaBuf, CudaError> {
        let reused = self.pool.borrow_mut().get_mut(&n).and_then(Vec::pop);
        let buf = match reused {
            Some(b) => b,
            None => match DeviceBuffer::uninit(&self.ctx, n) {
                Ok(b) => b,
                Err(e) if is_out_of_memory(&e) => {
                    self.release_cached()?;
                    DeviceBuffer::uninit(&self.ctx, n)
                        .map_err(|e| self.describe_out_of_memory(e, n))?
                }
                Err(e) => return Err(e),
            },
        };
        Ok(CudaBuf {
            buf,
            rt: Rc::clone(self),
        })
    }

    /// `n` fp16 values of uninitialised device memory (a recycled allocation when one fits),
    /// with the same out-of-memory retry as [`Runtime::alloc`].
    pub(crate) fn alloc_half(self: &Rc<Self>, n: usize) -> Result<HalfBuf, CudaError> {
        let reused = self.half_pool.borrow_mut().get_mut(&n).and_then(Vec::pop);
        let buf = match reused {
            Some(b) => b,
            None => match DeviceBuffer::uninit(&self.ctx, n) {
                Ok(b) => b,
                Err(e) if is_out_of_memory(&e) => {
                    self.release_cached()?;
                    // the request in f32 words, for the message
                    DeviceBuffer::uninit(&self.ctx, n)
                        .map_err(|e| self.describe_out_of_memory(e, n.div_ceil(2)))?
                }
                Err(e) => return Err(e),
            },
        };
        Ok(HalfBuf {
            buf,
            rt: Rc::clone(self),
        })
    }

    /// An out-of-memory error from a retried allocation, with what was asked for and what the
    /// driver had left once Ferrite's cache was freed (so a log line says how far over it was).
    fn describe_out_of_memory(&self, e: CudaError, n: usize) -> CudaError {
        let CudaError::Driver {
            call,
            code,
            name,
            message,
        } = e
        else {
            return e;
        };
        if name != "CUDA_ERROR_OUT_OF_MEMORY" {
            return CudaError::Driver {
                call,
                code,
                name,
                message,
            };
        }
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        let need = n.saturating_mul(std::mem::size_of::<f32>());
        let left = match self.ctx.memory_info() {
            Ok((free, total)) => format!(
                "{:.1} MiB free of {:.1} MiB after freeing Ferrite's cache",
                mib(free),
                mib(total)
            ),
            Err(_) => "free memory unknown".into(),
        };
        CudaError::Driver {
            call,
            code,
            name,
            message: format!(
                "{message}; requested {n} f32 ({:.1} MiB) on cuda:{}, {left}",
                mib(need),
                self.ordinal
            ),
        }
    }

    /// `n` zeros.
    pub(crate) fn zeros(self: &Rc<Self>, n: usize) -> Result<CudaBuf, CudaError> {
        let mut b = self.alloc(n)?;
        b.buf.fill_zero(&self.stream)?;
        Ok(b)
    }

    /// A device copy of host values.
    pub(crate) fn upload(self: &Rc<Self>, v: &[f32]) -> Result<CudaBuf, CudaError> {
        let mut b = self.alloc(v.len())?;
        b.buf.copy_from_host(&self.stream, v)?;
        Ok(b)
    }

    /// Keep `x` (which owns device memory queued kernels may read) alive until the next sync.
    pub(crate) fn defer_drop(&self, x: Box<dyn Any>) {
        let full = {
            let mut r = self.retired.borrow_mut();
            r.push(x);
            r.len() > MAX_RETIRED
        };
        if full {
            // the stream must drain before the memory can go; if it reports an error, keep the
            // objects (freeing them is the unsafe outcome) and let the next sync surface it
            if self.stream.synchronize().is_ok() {
                self.retired.borrow_mut().clear();
            }
        }
    }

    /// Called after every synchronisation of the stream: nothing queued can still read the
    /// retired buffers.
    fn synchronized(&self) {
        if let Ok(mut r) = self.retired.try_borrow_mut() {
            r.clear();
        }
    }

    /// Wait for the stream, then free every cached allocation (and the retired buffers).
    pub(crate) fn release_cached(&self) -> Result<(), CudaError> {
        self.stream.synchronize()?;
        self.synchronized();
        self.pool.borrow_mut().clear();
        self.half_pool.borrow_mut().clear();
        Ok(())
    }

    fn recycle(&self, b: DeviceBuffer<f32>) {
        if b.is_empty() {
            return;
        }
        match self.pool.try_borrow_mut() {
            Ok(mut pool) => pool.entry(b.len()).or_default().push(b),
            // only possible while `alloc` holds the pool, which never drops a CudaBuf; freeing
            // directly is the fallback (cuMemFree), after draining the stream
            Err(_) => {
                let _ = self.stream.synchronize();
                drop(b);
            }
        }
    }

    fn recycle_half(&self, b: DeviceBuffer<F16>) {
        if b.is_empty() {
            return;
        }
        match self.half_pool.try_borrow_mut() {
            Ok(mut pool) => pool.entry(b.len()).or_default().push(b),
            Err(_) => {
                let _ = self.stream.synchronize();
                drop(b);
            }
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // thread exit: let queued work finish before the pooled memory is freed
        let _ = self.stream.synchronize();
    }
}

/// A tensor's (or a saved value's) device memory: `len` floats on one GPU.
pub(crate) struct CudaBuf {
    buf: DeviceBuffer<f32>,
    rt: Rc<Runtime>,
}

impl CudaBuf {
    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn device(&self) -> Device {
        self.rt.device()
    }

    pub(crate) fn rt(&self) -> &Rc<Runtime> {
        &self.rt
    }

    pub(crate) fn buf(&self) -> &DeviceBuffer<f32> {
        &self.buf
    }

    pub(crate) fn buf_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.buf
    }

    /// Copy to the host (waits for the stream).
    pub(crate) fn to_host(&self) -> Result<Vec<f32>, CudaError> {
        let v = self.buf.to_host(&self.rt.stream)?;
        self.rt.synchronized();
        Ok(v)
    }

    /// A device copy on the same device.
    pub(crate) fn duplicate(&self) -> Result<CudaBuf, CudaError> {
        let mut b = self.rt.alloc(self.len())?;
        b.buf.copy_from_device(&self.rt.stream, &self.buf)?;
        Ok(b)
    }

    /// Download, run `f` on the host values, upload the result into the same allocation.
    pub(crate) fn update_via_host(&mut self, f: impl FnOnce(&mut [f32])) -> Result<(), CudaError> {
        let mut v = self.to_host()?;
        f(&mut v);
        self.buf.copy_from_host(&self.rt.stream, &v)
    }
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        // swap in an empty buffer (no allocation, no driver call) and recycle the real one
        if let Ok(empty) = DeviceBuffer::uninit(self.buf.context(), 0) {
            let b = std::mem::replace(&mut self.buf, empty);
            self.rt.recycle(b);
        }
    }
}

/// fp16 device memory: one operand of a mixed-precision GEMM, converted from an f32 tensor.
/// Dropping it returns the allocation to the runtime's fp16 free list (see the module docs).
pub(crate) struct HalfBuf {
    buf: DeviceBuffer<F16>,
    rt: Rc<Runtime>,
}

impl HalfBuf {
    pub(crate) fn buf(&self) -> &DeviceBuffer<F16> {
        &self.buf
    }

    pub(crate) fn buf_mut(&mut self) -> &mut DeviceBuffer<F16> {
        &mut self.buf
    }
}

impl Drop for HalfBuf {
    fn drop(&mut self) {
        if let Ok(empty) = DeviceBuffer::uninit(self.buf.context(), 0) {
            let b = std::mem::replace(&mut self.buf, empty);
            self.rt.recycle_half(b);
        }
    }
}

/// The result of a CUDA call made inside an op, or a panic naming the op and the failing call.
///
/// # Panics
/// On `Err`. Ops return tensors, not results (see the module docs), so this is how a CUDA
/// failure inside one (out of memory, a driver error) surfaces.
pub(crate) fn ok<T>(r: Result<T, CudaError>, what: &str) -> T {
    r.unwrap_or_else(|e| panic!("{what} on the GPU failed: {e}"))
}

pub(crate) fn device_error(e: CudaError) -> DeviceError {
    DeviceError::Cuda {
        message: e.to_string(),
    }
}

/// Wait for this thread's stream on device `ordinal` (see `crate::cuda_synchronize`).
pub(crate) fn synchronize(ordinal: usize) -> Result<(), DeviceError> {
    let rt = runtime(ordinal).map_err(device_error)?;
    rt.stream.synchronize().map_err(device_error)?;
    rt.synchronized();
    Ok(())
}

/// The driver's `(free, total)` for device `ordinal` (see `crate::cuda_memory_info`).
pub(crate) fn memory_info(ordinal: usize) -> Result<(usize, usize), DeviceError> {
    runtime(ordinal)
        .map_err(device_error)?
        .ctx
        .memory_info()
        .map_err(device_error)
}

/// Upload host values to CUDA device `ordinal`.
pub(crate) fn upload(ordinal: usize, v: &[f32]) -> Result<CudaBuf, CudaError> {
    runtime(ordinal)?.upload(v)
}

/// A copy of `s` on `device`.
pub(crate) fn transfer(s: &Storage, device: Device) -> Result<Storage, DeviceError> {
    match (s, device) {
        (Storage::Cpu(v), Device::Cpu) => Ok(Storage::Cpu(v.clone())),
        (Storage::Cpu(v), Device::Cuda(i)) => upload(i, v).map(Storage::Cuda).map_err(device_error),
        (Storage::Cuda(b), Device::Cpu) => b.to_host().map(Storage::Cpu).map_err(device_error),
        (Storage::Cuda(b), Device::Cuda(_)) if b.device() == device => {
            b.duplicate().map(Storage::Cuda).map_err(device_error)
        }
        (Storage::Cuda(b), Device::Cuda(i)) => {
            // between GPUs through the host: simple and rare (no peer-to-peer copies yet)
            let v = b.to_host().map_err(device_error)?;
            upload(i, &v).map(Storage::Cuda).map_err(device_error)
        }
    }
}

/// The runtime of the device all of `ts` are on, or `None` if they are all on the CPU.
///
/// # Panics
/// If they are on different devices: ops never copy between devices implicitly.
pub(crate) fn gpu(ts: &[&Tensor], op: &str) -> Option<Rc<Runtime>> {
    let mut found: Option<Rc<Runtime>> = None;
    let mut cpu = false;
    for t in ts {
        match &*t.0.data.borrow() {
            Storage::Cpu(_) => cpu = true,
            Storage::Cuda(b) => match &found {
                None => found = Some(Rc::clone(b.rt())),
                Some(rt) if !Rc::ptr_eq(rt, b.rt()) => panic!(
                    "{op}: operands on different devices ({} and {}); move them to one device \
                     with Tensor::to",
                    rt.device(),
                    b.device()
                ),
                Some(_) => {}
            },
        }
    }
    let rt = found?;
    if cpu {
        panic!(
            "{op}: operands on different devices (cpu and {}); move them to one device with \
             Tensor::to",
            rt.device()
        );
    }
    Some(rt)
}

/// The device buffer of a GPU tensor.
///
/// # Panics
/// If the tensor is on the CPU: only called after [`gpu`] established the device.
pub(crate) fn dbuf(t: &Tensor) -> Ref<'_, CudaBuf> {
    Ref::map(t.0.data.borrow(), |s| match s {
        Storage::Cuda(b) => b,
        Storage::Cpu(_) => panic!("internal: GPU code path on a CPU tensor"),
    })
}

/// The device buffer of a value an op saved on the GPU.
///
/// # Panics
/// If it is on the CPU: a GPU op saves device values, so this is an internal bug.
pub(crate) fn saved(s: &Storage) -> &CudaBuf {
    match s {
        Storage::Cuda(b) => b,
        Storage::Cpu(_) => panic!("internal: GPU backward with a value saved on the CPU"),
    }
}

/// Add an owned device gradient into `t.grad` (moved in when `t` has none yet).
///
/// # Panics
/// If `t`'s gradient is on the CPU (an internal bug: gradients live on their tensor's device), or
/// the accumulation kernel fails.
pub(crate) fn accumulate(t: &Tensor, g: CudaBuf) {
    let mut slot = t.0.grad.borrow_mut();
    match slot.as_mut() {
        None => *slot = Some(Storage::Cuda(g)),
        Some(Storage::Cuda(acc)) => {
            let rt = Rc::clone(acc.rt());
            ok(
                rt.kernels.add_inplace(&rt.stream, acc.buf_mut(), g.buf()),
                "gradient accumulation",
            );
        }
        Some(Storage::Cpu(_)) => panic!("internal: GPU gradient for a CPU gradient slot"),
    }
}

/// [`accumulate`] for a borrowed gradient (copied when `t` has none yet).
pub(crate) fn accumulate_ref(t: &Tensor, g: &CudaBuf) {
    let has = t.0.grad.borrow().is_some();
    if has {
        let mut slot = t.0.grad.borrow_mut();
        if let Some(Storage::Cuda(acc)) = slot.as_mut() {
            let rt = Rc::clone(acc.rt());
            ok(
                rt.kernels.add_inplace(&rt.stream, acc.buf_mut(), g.buf()),
                "gradient accumulation",
            );
            return;
        }
        panic!("internal: GPU gradient for a CPU gradient slot");
    }
    accumulate(t, ok(g.duplicate(), "gradient copy"));
}

/// The backward of `Tensor::to`: copy the gradient to `a`'s device and accumulate it there.
pub(crate) fn grad_to_device(a: &Tensor, g: &Storage) {
    if !a.is_tracked() {
        return;
    }
    let moved = transfer(g, a.device()).unwrap_or_else(|e| panic!("backward of to(): {e}"));
    match moved {
        Storage::Cpu(v) => a.accumulate_grad_owned(v),
        Storage::Cuda(b) => accumulate(a, b),
    }
}

/// `(outer, size, inner)` of `shape` around `dim`.
pub(crate) fn split_dims(shape: &[usize], dim: usize) -> (usize, usize, usize) {
    let outer: usize = shape[..dim].iter().product();
    let inner: usize = shape[dim + 1..].iter().product();
    (outer, shape[dim], inner)
}

/// The size of the last dimension (1 for a 0-d tensor).
pub(crate) fn last_dim(shape: &[usize]) -> usize {
    shape.last().copied().unwrap_or(1)
}
