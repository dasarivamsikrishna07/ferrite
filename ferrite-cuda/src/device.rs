//! Device, context, stream, memory and event wrappers over the CUDA driver API.
//!
//! Ownership model (all RAII; nothing needs an explicit `free`):
//!
//! - [`Context`] retains the device's *primary* context, the one the CUDA runtime and cuBLAS use
//!   too, so handles created here and by cuBLAS refer to the same address space. It is shared via
//!   `Rc`: every [`Stream`], [`DeviceBuffer`], [`Event`] and loaded module keeps its context alive,
//!   so the context is released only after the last object that needs it is dropped.
//! - The driver tracks a *current* context per host thread. Every wrapper makes its own context
//!   current before calling the driver ([`Context::bind`]; a cheap call), so objects from two
//!   devices can be mixed on one thread without the caller managing it.
//! - The types hold raw driver handles and are therefore neither `Send` nor `Sync`. Multi-GPU data
//!   parallelism (ferrite-core's `ddp`) uses one thread per device; the only thing that crosses
//!   threads is a [`PeerView`], a plain description (address, length, device) of an allocation
//!   that another thread owns, read with the `unsafe` [`DeviceBuffer::copy_from_peer`].

use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::rc::Rc;

use crate::error::{CudaError, Result};
use crate::ffi::{self, CUcontext, CUdevice, CUdeviceptr, CUevent, CUresult, CUstream};
use crate::half::F16;

/// Turn a `CUresult` into `Ok(())` or a [`CudaError::Driver`] with the driver's name and
/// description of the code.
pub(crate) fn check(code: CUresult, call: &'static str) -> Result<()> {
    if code == ffi::CUDA_SUCCESS {
        return Ok(());
    }
    let text = |f: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult| {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: the driver writes a pointer to a static NUL-terminated string, or fails.
        let ok = unsafe { f(code, &mut p) } == ffi::CUDA_SUCCESS && !p.is_null();
        if ok {
            // SAFETY: non-null and NUL-terminated per the driver's contract.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            "unknown CUresult".to_string()
        }
    };
    Err(CudaError::Driver {
        call,
        code,
        name: text(ffi::cuGetErrorName),
        message: text(ffi::cuGetErrorString),
    })
}

fn init() -> Result<()> {
    // SAFETY: cuInit may be called any number of times from any thread.
    check(unsafe { ffi::cuInit(0) }, "cuInit")
}

/// The driver's CUDA version as `(major, minor)`, e.g. `(13, 0)`.
pub fn driver_version() -> Result<(i32, i32)> {
    init()?;
    let mut v: c_int = 0;
    // SAFETY: writes one int.
    check(
        unsafe { ffi::cuDriverGetVersion(&mut v) },
        "cuDriverGetVersion",
    )?;
    Ok((v / 1000, (v % 1000) / 10))
}

/// Number of CUDA devices the driver can see.
pub fn device_count() -> Result<usize> {
    init()?;
    let mut n: c_int = 0;
    // SAFETY: writes one int.
    check(unsafe { ffi::cuDeviceGetCount(&mut n) }, "cuDeviceGetCount")?;
    Ok(n.max(0) as usize)
}

/// One GPU's primary context. See the module docs for the ownership model.
#[derive(Debug)]
pub struct Context {
    device: CUdevice,
    raw: CUcontext,
    ordinal: usize,
    name: String,
    compute_capability: (i32, i32),
    multiprocessors: i32,
    total_memory: usize,
}

impl Context {
    /// Initialise the driver and retain the primary context of device `ordinal`.
    pub fn new(ordinal: usize) -> Result<Rc<Context>> {
        let available = device_count()?;
        if ordinal >= available {
            return Err(CudaError::NoDevice {
                requested: ordinal,
                available,
            });
        }
        let mut device: CUdevice = 0;
        // SAFETY: ordinal < device count; writes one CUdevice.
        check(
            unsafe { ffi::cuDeviceGet(&mut device, ordinal as c_int) },
            "cuDeviceGet",
        )?;
        let mut name_buf = [0 as c_char; 256];
        // SAFETY: the buffer is 256 bytes and the driver NUL-terminates within `len`.
        check(
            unsafe { ffi::cuDeviceGetName(name_buf.as_mut_ptr(), 256, device) },
            "cuDeviceGetName",
        )?;
        // SAFETY: NUL-terminated by the call above.
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let attr = |a: c_int| -> Result<i32> {
            let mut v: c_int = 0;
            // SAFETY: valid device and attribute; writes one int.
            check(
                unsafe { ffi::cuDeviceGetAttribute(&mut v, a, device) },
                "cuDeviceGetAttribute",
            )?;
            Ok(v)
        };
        let compute_capability = (
            attr(ffi::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            attr(ffi::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        );
        let multiprocessors = attr(ffi::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let mut total_memory = 0usize;
        // SAFETY: writes one size_t.
        check(
            unsafe { ffi::cuDeviceTotalMem_v2(&mut total_memory, device) },
            "cuDeviceTotalMem_v2",
        )?;
        let mut raw: CUcontext = std::ptr::null_mut();
        // SAFETY: valid device; on success we own one reference, released in Drop.
        check(
            unsafe { ffi::cuDevicePrimaryCtxRetain(&mut raw, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        let ctx = Context {
            device,
            raw,
            ordinal,
            name,
            compute_capability,
            multiprocessors,
            total_memory,
        };
        ctx.bind()?;
        Ok(Rc::new(ctx))
    }

    /// Make this context current on the calling thread (every wrapper does this itself).
    pub fn bind(&self) -> Result<()> {
        // SAFETY: `raw` is a retained primary context, alive while `self` is.
        check(unsafe { ffi::cuCtxSetCurrent(self.raw) }, "cuCtxSetCurrent")
    }

    /// The device ordinal this context belongs to.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// The device name, e.g. `"Tesla T4"`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Compute capability `(major, minor)`, e.g. `(7, 5)` for a T4.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Number of streaming multiprocessors.
    pub fn multiprocessors(&self) -> i32 {
        self.multiprocessors
    }

    /// Total device memory in bytes.
    pub fn total_memory(&self) -> usize {
        self.total_memory
    }

    /// `(free, total)` device memory in bytes, as the driver reports it now.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: a current context; writes two size_t.
        check(
            unsafe { ffi::cuMemGetInfo_v2(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free, total))
    }
}

impl Context {
    /// Whether this device can read and write `peer`'s memory directly over PCIe / NVLink
    /// (`cuDeviceCanAccessPeer`). `false` for the device itself.
    pub fn can_access_peer(&self, peer: &Context) -> Result<bool> {
        if self.ordinal == peer.ordinal {
            return Ok(false);
        }
        let mut can: c_int = 0;
        // SAFETY: two valid devices; writes one int.
        check(
            unsafe { ffi::cuDeviceCanAccessPeer(&mut can, self.device, peer.device) },
            "cuDeviceCanAccessPeer",
        )?;
        Ok(can != 0)
    }

    /// Let this context access `peer`'s allocations directly (`cuCtxEnablePeerAccess`), which
    /// makes [`DeviceBuffer::copy_from_peer`] a direct device-to-device copy instead of one
    /// staged through host memory by the driver. Enabling it twice is not an error. Fails if
    /// [`Context::can_access_peer`] is `false`.
    pub fn enable_peer_access(&self, peer: &Context) -> Result<()> {
        self.bind()?;
        // SAFETY: a current context and a retained peer context; flags must be 0.
        let code = unsafe { ffi::cuCtxEnablePeerAccess(peer.raw, 0) };
        if code == ffi::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        check(code, "cuCtxEnablePeerAccess")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: releases the one reference retained in `new`. Errors cannot be reported from
        // Drop; a failure here would only leak the context until process exit.
        unsafe {
            ffi::cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}

/// An in-order queue of GPU work. Kernel launches and copies return immediately; the host waits
/// only in [`Stream::synchronize`] and in device-to-host copies.
#[derive(Debug)]
pub struct Stream {
    raw: CUstream,
    ctx: Rc<Context>,
}

impl Stream {
    /// Create a stream on `ctx`'s device.
    pub fn new(ctx: &Rc<Context>) -> Result<Stream> {
        ctx.bind()?;
        let mut raw: CUstream = std::ptr::null_mut();
        // SAFETY: a current context; on success we own the stream, destroyed in Drop.
        check(
            unsafe { ffi::cuStreamCreate(&mut raw, ffi::CU_STREAM_DEFAULT) },
            "cuStreamCreate",
        )?;
        Ok(Stream {
            raw,
            ctx: Rc::clone(ctx),
        })
    }

    /// Block the host until all work queued so far has finished. Errors from earlier
    /// asynchronous work (e.g. an illegal address in a kernel) surface here.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: a live stream.
        check(
            unsafe { ffi::cuStreamSynchronize(self.raw) },
            "cuStreamSynchronize",
        )
    }

    /// The context this stream belongs to.
    pub fn context(&self) -> &Rc<Context> {
        &self.ctx
    }

    pub(crate) fn raw(&self) -> CUstream {
        self.raw
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: we own the stream. Work still queued on it completes after destruction
        // (driver semantics), and the context outlives it through the `Rc`.
        unsafe {
            let _ = self.ctx.bind();
            ffi::cuStreamDestroy_v2(self.raw);
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for crate::half::F16 {}
}

/// Element types a [`DeviceBuffer`] can hold: plain 4-byte values (`f32`, `u32`, `i32`) or
/// 2-byte fp16 values ([`F16`]), for which every bit pattern is valid, so copying raw device
/// memory into them is always sound. Sealed.
pub trait DeviceCopy: sealed::Sealed + Copy + Default + 'static {}
const _: () = assert!(size_of::<f32>() == 4 && size_of::<u32>() == 4 && size_of::<i32>() == 4);
const _: () = assert!(size_of::<F16>() == 2);
impl DeviceCopy for f32 {}
impl DeviceCopy for u32 {}
impl DeviceCopy for i32 {}
impl DeviceCopy for F16 {}

/// An owned, typed allocation in device memory (`len` elements of `T`), freed on drop.
///
/// A zero-length buffer allocates nothing (the driver rejects 0-byte allocations), and every
/// operation on it is a no-op.
#[derive(Debug)]
pub struct DeviceBuffer<T: DeviceCopy> {
    ptr: CUdeviceptr,
    len: usize,
    ctx: Rc<Context>,
    _t: PhantomData<T>,
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    fn bytes(len: usize) -> Result<usize> {
        len.checked_mul(size_of::<T>())
            .ok_or_else(|| CudaError::invalid(format!("buffer of {len} elements overflows")))
    }

    /// Allocate `len` elements with unspecified contents.
    ///
    /// Not `unsafe`: the contents are some bit pattern, every bit pattern is a valid `T`
    /// ([`DeviceCopy`]), and device memory is never read as Rust memory.
    pub fn uninit(ctx: &Rc<Context>, len: usize) -> Result<DeviceBuffer<T>> {
        let bytes = Self::bytes(len)?;
        let mut ptr: CUdeviceptr = 0;
        if bytes > 0 {
            ctx.bind()?;
            // SAFETY: a current context, bytes > 0; on success we own the allocation.
            check(
                unsafe { ffi::cuMemAlloc_v2(&mut ptr, bytes) },
                "cuMemAlloc_v2",
            )?;
        }
        Ok(DeviceBuffer {
            ptr,
            len,
            ctx: Rc::clone(ctx),
            _t: PhantomData,
        })
    }

    /// Allocate `len` zeroed elements (the fill is queued on `stream`).
    pub fn zeros(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
        let mut buf = Self::uninit(stream.context(), len)?;
        buf.fill_zero(stream)?;
        Ok(buf)
    }

    /// Set every element to all-zero bits (0.0 / 0), queued on `stream`.
    pub fn fill_zero(&mut self, stream: &Stream) -> Result<()> {
        self.check_stream(stream)?;
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        if size_of::<T>() == 2 {
            // SAFETY: `len` 2-byte words inside the allocation (an F16 buffer).
            return check(
                unsafe { ffi::cuMemsetD16Async(self.ptr, 0, self.len, stream.raw()) },
                "cuMemsetD16Async",
            );
        }
        // SAFETY: `len` 4-byte words inside the allocation (every other DeviceCopy type is 4
        // bytes).
        check(
            unsafe { ffi::cuMemsetD32Async(self.ptr, 0, self.len, stream.raw()) },
            "cuMemsetD32Async",
        )
    }

    /// Allocate a buffer and copy `src` into it (host → device).
    pub fn from_host(stream: &Stream, src: &[T]) -> Result<DeviceBuffer<T>> {
        let mut buf = Self::uninit(stream.context(), src.len())?;
        buf.copy_from_host(stream, src)?;
        Ok(buf)
    }

    /// Copy `src` into this buffer (lengths must match). Returns once `src` may be reused: for
    /// pageable host memory the driver stages the data before returning.
    pub fn copy_from_host(&mut self, stream: &Stream, src: &[T]) -> Result<()> {
        self.check_stream(stream)?;
        if src.len() != self.len {
            return Err(CudaError::invalid(format!(
                "copy_from_host: {} host elements into a buffer of {}",
                src.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both ranges are `len` elements; pageable-memory semantics make it safe to
        // return before the DMA finishes (see above).
        check(
            unsafe {
                ffi::cuMemcpyHtoDAsync_v2(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    Self::bytes(self.len)?,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    /// Copy the buffer into `dst` (device → host), waiting for all earlier work on `stream`.
    pub fn copy_to_host(&self, stream: &Stream, dst: &mut [T]) -> Result<()> {
        self.check_stream(stream)?;
        if dst.len() != self.len {
            return Err(CudaError::invalid(format!(
                "copy_to_host: buffer of {} into {} host elements",
                self.len,
                dst.len()
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both ranges are `len` elements; `dst` stays borrowed until the synchronize
        // below has completed the copy.
        check(
            unsafe {
                ffi::cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    Self::bytes(self.len)?,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )?;
        stream.synchronize()
    }

    /// Copy `src` into this buffer (device → device, lengths must match), queued on `stream`.
    pub fn copy_from_device(&mut self, stream: &Stream, src: &DeviceBuffer<T>) -> Result<()> {
        self.check_stream(stream)?;
        src.check_stream(stream)?;
        if src.len != self.len {
            return Err(CudaError::invalid(format!(
                "copy_from_device: {} elements into a buffer of {}",
                src.len, self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both allocations hold `len` elements; distinct buffers never overlap (a
        // `&mut` and a `&` to the same buffer cannot coexist).
        check(
            unsafe {
                ffi::cuMemcpyDtoDAsync_v2(self.ptr, src.ptr, Self::bytes(self.len)?, stream.raw())
            },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    /// Copy `n` elements of `src` starting at `src_off` into this buffer starting at `dst_off`
    /// (device → device on one GPU), queued on `stream`. Both ranges must be in bounds.
    pub fn copy_range_from_device(
        &mut self,
        dst_off: usize,
        src: &DeviceBuffer<T>,
        src_off: usize,
        n: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.check_stream(stream)?;
        src.check_stream(stream)?;
        Self::check_range("copy_range_from_device (destination)", dst_off, n, self.len)?;
        Self::check_range("copy_range_from_device (source)", src_off, n, src.len)?;
        if n == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both ranges are in bounds (checked above); distinct buffers never overlap.
        check(
            unsafe {
                ffi::cuMemcpyDtoDAsync_v2(
                    self.ptr + Self::bytes(dst_off)? as u64,
                    src.ptr + Self::bytes(src_off)? as u64,
                    Self::bytes(n)?,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    /// Set elements `off .. off + n` to all-zero bits, queued on `stream`.
    pub fn fill_zero_range(&mut self, off: usize, n: usize, stream: &Stream) -> Result<()> {
        self.check_stream(stream)?;
        Self::check_range("fill_zero_range", off, n, self.len)?;
        if n == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        let ptr = self.ptr + Self::bytes(off)? as u64;
        if size_of::<T>() == 2 {
            // SAFETY: `n` 2-byte words inside the allocation (checked above).
            return check(
                unsafe { ffi::cuMemsetD16Async(ptr, 0, n, stream.raw()) },
                "cuMemsetD16Async",
            );
        }
        // SAFETY: `n` 4-byte words inside the allocation (checked above).
        check(
            unsafe { ffi::cuMemsetD32Async(ptr, 0, n, stream.raw()) },
            "cuMemsetD32Async",
        )
    }

    /// A description of this allocation that can be sent to another thread, which may then copy
    /// from it with [`DeviceBuffer::copy_from_peer`]. The view does not keep the memory alive.
    pub fn peer_view(&self) -> PeerView<T> {
        PeerView {
            ptr: self.ptr,
            len: self.len,
            ordinal: self.ctx.ordinal,
            _t: PhantomData,
        }
    }

    /// Copy `n` elements of the allocation behind `src` (owned by any thread, on any device),
    /// starting at `src_off`, into this buffer at `dst_off`, queued on `stream`
    /// (`cuMemcpyPeerAsync`). `src_ctx` is the primary context of `src`'s device, retained by
    /// this thread. With [`Context::enable_peer_access`] the copy goes directly between the
    /// devices; without it the driver stages it through host memory.
    ///
    /// # Safety
    /// The allocation behind `src` must stay allocated, and must not be written, until this copy
    /// has completed (until `stream` is synchronised), and every write to it that the copy should
    /// see must have completed before this call (its owner synchronised its stream). The
    /// data-parallel all-reduce guarantees both with a barrier between the ranks' streams.
    pub unsafe fn copy_from_peer(
        &mut self,
        dst_off: usize,
        src: &PeerView<T>,
        src_off: usize,
        n: usize,
        src_ctx: &Context,
        stream: &Stream,
    ) -> Result<()> {
        self.check_stream(stream)?;
        if src_ctx.ordinal != src.ordinal {
            return Err(CudaError::invalid(format!(
                "copy_from_peer: the source is on cuda:{}, the context given is cuda:{}",
                src.ordinal, src_ctx.ordinal
            )));
        }
        Self::check_range("copy_from_peer (destination)", dst_off, n, self.len)?;
        Self::check_range("copy_from_peer (source)", src_off, n, src.len)?;
        if n == 0 {
            return Ok(());
        }
        self.ctx.bind()?;
        // SAFETY: both ranges are in bounds; the source's liveness and quiescence are the
        // caller's contract above.
        check(
            unsafe {
                ffi::cuMemcpyPeerAsync(
                    self.ptr + Self::bytes(dst_off)? as u64,
                    self.ctx.raw,
                    src.ptr + Self::bytes(src_off)? as u64,
                    src_ctx.raw,
                    Self::bytes(n)?,
                    stream.raw(),
                )
            },
            "cuMemcpyPeerAsync",
        )
    }

    fn check_range(what: &str, off: usize, n: usize, len: usize) -> Result<()> {
        match off.checked_add(n) {
            Some(end) if end <= len => Ok(()),
            _ => Err(CudaError::invalid(format!(
                "{what}: elements {off}..{off}+{n} are outside a buffer of {len}"
            ))),
        }
    }

    /// Copy the buffer into a new `Vec` (device → host), waiting for earlier work on `stream`.
    pub fn to_host(&self, stream: &Stream) -> Result<Vec<T>> {
        let mut v = vec![T::default(); self.len];
        self.copy_to_host(stream, &mut v)?;
        Ok(v)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer has no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The context the memory belongs to.
    pub fn context(&self) -> &Rc<Context> {
        &self.ctx
    }

    pub(crate) fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Error unless `stream` belongs to this buffer's context.
    pub(crate) fn check_stream(&self, stream: &Stream) -> Result<()> {
        if Rc::ptr_eq(&self.ctx, stream.context()) {
            Ok(())
        } else {
            Err(CudaError::invalid(
                "buffer and stream belong to different contexts",
            ))
        }
    }
}

impl<T: DeviceCopy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: we own the allocation. Freeing memory a queued kernel still uses cannot
            // corrupt host memory; at worst the kernel faults and the next synchronize reports a
            // CUDA error. (cuMemFree synchronizes with the device in practice; callers that
            // queue work and drop its buffers should still synchronize first.)
            unsafe {
                let _ = self.ctx.bind();
                ffi::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// Where another thread's [`DeviceBuffer`] lives: its device address, element count and device
/// ordinal. Plain data (so `Send` and `Sync`), it neither owns nor borrows the memory; reading
/// through it is [`DeviceBuffer::copy_from_peer`], which is `unsafe` for that reason.
#[derive(Debug)]
pub struct PeerView<T: DeviceCopy> {
    ptr: CUdeviceptr,
    len: usize,
    ordinal: usize,
    _t: PhantomData<T>,
}

impl<T: DeviceCopy> Clone for PeerView<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: DeviceCopy> Copy for PeerView<T> {}

impl<T: DeviceCopy> PeerView<T> {
    /// Number of elements of the allocation.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the allocation has no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device the allocation is on.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
}

/// A point in a stream's timeline, for GPU-side timing ([`Event::elapsed_ms`]).
#[derive(Debug)]
pub struct Event {
    raw: CUevent,
    ctx: Rc<Context>,
}

impl Event {
    /// Create an event (with timing enabled).
    pub fn new(ctx: &Rc<Context>) -> Result<Event> {
        ctx.bind()?;
        let mut raw: CUevent = std::ptr::null_mut();
        // SAFETY: a current context; we own the event, destroyed in Drop.
        check(
            unsafe { ffi::cuEventCreate(&mut raw, ffi::CU_EVENT_DEFAULT) },
            "cuEventCreate",
        )?;
        Ok(Event {
            raw,
            ctx: Rc::clone(ctx),
        })
    }

    /// Enqueue the event on `stream`: it completes when all earlier work on the stream has.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: live event and stream.
        check(
            unsafe { ffi::cuEventRecord(self.raw, stream.raw()) },
            "cuEventRecord",
        )
    }

    /// Block until the event has completed.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: live event.
        check(
            unsafe { ffi::cuEventSynchronize(self.raw) },
            "cuEventSynchronize",
        )
    }

    /// Milliseconds of GPU time between two recorded events (waits for `end`). Resolution is
    /// about half a microsecond.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        end.synchronize()?;
        let mut ms = 0.0f32;
        // SAFETY: both events are live and recorded; writes one float.
        check(
            unsafe { ffi::cuEventElapsedTime(&mut ms, start.raw, end.raw) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: we own the event.
        unsafe {
            let _ = self.ctx.bind();
            ffi::cuEventDestroy_v2(self.raw);
        }
    }
}
