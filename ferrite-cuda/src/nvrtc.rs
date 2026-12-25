//! Run-time compilation of CUDA C++ with NVRTC, and loading the result as a driver module.
//!
//! NVRTC turns source text into PTX (virtual GPU assembly) for a virtual architecture
//! (`compute_75` on a T4); the driver then JIT-compiles the PTX to the real GPU's machine code
//! when the module is loaded. So the binary carries kernel *source*, and the same binary runs on
//! any GPU whose driver is new enough, with no `nvcc` at build time.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::rc::Rc;

use crate::device::{Context, check};
use crate::error::{CudaError, Result};
use crate::ffi::{self, CUfunction, CUmodule, nvrtcProgram, nvrtcResult};

fn nvrtc_check(code: nvrtcResult, call: &'static str, log: String) -> Result<()> {
    if code == ffi::NVRTC_SUCCESS {
        return Ok(());
    }
    // SAFETY: returns a pointer to a static NUL-terminated string (or null for unknown codes).
    let p = unsafe { ffi::nvrtcGetErrorString(code) };
    let name = if p.is_null() {
        "unknown nvrtcResult".to_string()
    } else {
        // SAFETY: non-null, static, NUL-terminated.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };
    Err(CudaError::Nvrtc {
        call,
        code,
        name,
        log,
    })
}

/// NVRTC's version as `(major, minor)`.
pub fn nvrtc_version() -> Result<(i32, i32)> {
    let (mut major, mut minor): (c_int, c_int) = (0, 0);
    // SAFETY: writes two ints.
    nvrtc_check(
        unsafe { ffi::nvrtcVersion(&mut major, &mut minor) },
        "nvrtcVersion",
        String::new(),
    )?;
    Ok((major, minor))
}

/// Destroys the program on every exit path.
struct Program(nvrtcProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: a program created by nvrtcCreateProgram and not yet destroyed.
        unsafe {
            ffi::nvrtcDestroyProgram(&mut self.0);
        }
    }
}

fn cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| CudaError::invalid("string contains a NUL byte"))
}

fn program_log(p: &Program) -> String {
    let mut size = 0usize;
    // SAFETY: a live program; writes one size_t.
    if unsafe { ffi::nvrtcGetProgramLogSize(p.0, &mut size) } != ffi::NVRTC_SUCCESS || size == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; size];
    // SAFETY: the buffer holds `size` bytes, as NVRTC asked for (including the NUL).
    if unsafe { ffi::nvrtcGetProgramLog(p.0, buf.as_mut_ptr() as *mut c_char) }
        != ffi::NVRTC_SUCCESS
    {
        return String::new();
    }
    String::from_utf8_lossy(&buf)
        .trim_end_matches('\0')
        .trim()
        .to_string()
}

/// Compile `source` (named `name` in diagnostics) to PTX with the given NVRTC options, e.g.
/// `["--gpu-architecture=compute_75"]`. On a compilation error the returned
/// [`CudaError::Nvrtc`] carries the compiler log.
pub fn compile_ptx(source: &str, name: &str, options: &[&str]) -> Result<String> {
    let (src, cname) = (cstring(source)?, cstring(name)?);
    let opts: Vec<CString> = options.iter().map(|o| cstring(o)).collect::<Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
    let mut raw: nvrtcProgram = std::ptr::null_mut();
    // SAFETY: valid NUL-terminated strings; no headers.
    nvrtc_check(
        unsafe {
            ffi::nvrtcCreateProgram(
                &mut raw,
                src.as_ptr(),
                cname.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        },
        "nvrtcCreateProgram",
        String::new(),
    )?;
    let prog = Program(raw);
    let n_opts =
        c_int::try_from(opt_ptrs.len()).map_err(|_| CudaError::invalid("too many options"))?;
    // SAFETY: a live program and `n_opts` valid option strings (kept alive by `opts`).
    let code = unsafe { ffi::nvrtcCompileProgram(prog.0, n_opts, opt_ptrs.as_ptr()) };
    if code != ffi::NVRTC_SUCCESS {
        nvrtc_check(code, "nvrtcCompileProgram", program_log(&prog))?;
    }
    let mut size = 0usize;
    // SAFETY: a compiled program; writes one size_t.
    nvrtc_check(
        unsafe { ffi::nvrtcGetPTXSize(prog.0, &mut size) },
        "nvrtcGetPTXSize",
        String::new(),
    )?;
    let mut ptx = vec![0u8; size];
    // SAFETY: the buffer holds the `size` bytes NVRTC reported (including the NUL).
    nvrtc_check(
        unsafe { ffi::nvrtcGetPTX(prog.0, ptx.as_mut_ptr() as *mut c_char) },
        "nvrtcGetPTX",
        String::new(),
    )?;
    while ptx.last() == Some(&0) {
        ptx.pop();
    }
    String::from_utf8(ptx).map_err(|_| CudaError::invalid("NVRTC produced non-UTF-8 PTX"))
}

/// A loaded driver module (compiled kernels), unloaded on drop.
#[derive(Debug)]
pub struct Module {
    raw: CUmodule,
    ctx: Rc<Context>,
}

impl Module {
    /// Load PTX text into `ctx` (the driver JIT-compiles it for the device).
    pub fn from_ptx(ctx: &Rc<Context>, ptx: &str) -> Result<Module> {
        let image = cstring(ptx)?;
        ctx.bind()?;
        let mut raw: CUmodule = std::ptr::null_mut();
        // SAFETY: a current context and NUL-terminated PTX; we own the module.
        check(
            unsafe { ffi::cuModuleLoadData(&mut raw, image.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(Module {
            raw,
            ctx: Rc::clone(ctx),
        })
    }

    /// Look up an `extern "C"` kernel by name. The handle is valid while the module lives, which
    /// callers guarantee by keeping the two together (see `kernels::Kernels`).
    pub(crate) fn function(&self, name: &str) -> Result<CUfunction> {
        let cname = cstring(name)?;
        self.ctx.bind()?;
        let mut f: CUfunction = std::ptr::null_mut();
        // SAFETY: a live module and a NUL-terminated name.
        check(
            unsafe { ffi::cuModuleGetFunction(&mut f, self.raw, cname.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(f)
    }

    /// The context the module is loaded in.
    pub fn context(&self) -> &Rc<Context> {
        &self.ctx
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: we own the module.
        unsafe {
            let _ = self.ctx.bind();
            ffi::cuModuleUnload(self.raw);
        }
    }
}
