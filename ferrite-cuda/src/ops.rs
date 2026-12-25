//! Launch wrappers for the autograd kernels in `ops.cu` (M7 step 2): everything ferrite-core's
//! device tensors need beyond the step-1 kernels, forward and backward.
//!
//! Each method validates every length and geometry against the buffers it receives, so that no
//! launch can read or write outside an allocation whatever the arguments; then it queues one or
//! two launches on the stream. Index data that the kernels dereference (embedding groups,
//! cross-entropy targets) is validated on the host and uploaded by constructors that only exist
//! for that purpose ([`Targets`], [`EmbeddingGroups`]).

use std::ffi::c_void;
use std::rc::Rc;

use crate::device::{Context, DeviceBuffer, Stream};
use crate::error::{CudaError, Result};
use crate::geom::{Geom, ReduceGeom};
use crate::half::F16;
use crate::kernels::Kernels;
use crate::source::{ELEMENTWISE_BLOCK, OP_KERNEL_NAMES, elementwise_grid, row_block};

/// The op kernels, in [`OP_KERNEL_NAMES`] order.
#[derive(Clone, Copy)]
pub(crate) enum OpK {
    Binary = 0,
    ReduceBcast,
    Unary,
    UnaryBwd,
    AddInplace,
    FillDiv,
    SumPartial,
    SumFinish,
    SumDim,
    SumDimBwd,
    Permute,
    SliceCopy,
    RepeatInterleave,
    RepeatInterleaveBwd,
    SoftmaxFwd,
    SoftmaxBwd,
    LayerNormBwdDx,
    LayerNormBwdDwDb,
    RmsNormFwd,
    RmsNormBwdDx,
    RmsNormBwdDw,
    Rope,
    EmbeddingBwd,
    CeFwd,
    CeBwd,
    AdamW,
    SumSqPartial,
    SumFinishF64,
    ScaleInplace,
    MaxDim,
    ToF16,
    F16ToF32,
}

const _: () = assert!(OpK::F16ToF32 as usize + 1 == OP_KERNEL_NAMES.len());

/// One kernel parameter. The driver reads each parameter through a pointer, as many bytes as the
/// C type has, from offset 0 of the slot: every field of the union starts there.
#[derive(Clone, Copy)]
#[repr(C)]
#[allow(dead_code)] // fields are written and then read by the driver, never by Rust
pub(crate) union Slot {
    ptr: u64,
    i64: i64,
    i32: i32,
    f32: f32,
    f64: f64,
}

fn p<T: crate::device::DeviceCopy>(b: &DeviceBuffer<T>) -> Slot {
    Slot {
        ptr: b.device_ptr(),
    }
}
fn pm<T: crate::device::DeviceCopy>(b: &mut DeviceBuffer<T>) -> Slot {
    Slot {
        ptr: b.device_ptr(),
    }
}
fn i(v: usize) -> Result<Slot> {
    Ok(Slot {
        i64: i64::try_from(v).map_err(|_| CudaError::invalid(format!("{v} exceeds i64")))?,
    })
}
fn int(v: i32) -> Slot {
    Slot { i32: v }
}
fn f(v: f32) -> Slot {
    Slot { f32: v }
}
fn d(v: f64) -> Slot {
    Slot { f64: v }
}

fn bad(msg: String) -> CudaError {
    CudaError::invalid(msg)
}

fn rows_grid(rows: usize, what: &str) -> Result<u32> {
    u32::try_from(rows)
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| bad(format!("{what}: {rows} rows")))
}

/// Blocks for the two-stage f64 sums: enough to fill a GPU, few enough that stage 2 is trivial.
const SUM_BLOCKS: usize = 256;

fn sum_blocks(n: usize) -> usize {
    n.div_ceil(ELEMENTWISE_BLOCK as usize).clamp(1, SUM_BLOCKS)
}

/// Floats of scratch [`Kernels::sum_all`] and [`Kernels::sum_squares`] need for `n` inputs (two
/// per f64 partial sum).
pub fn sum_scratch_len(n: usize) -> usize {
    2 * sum_blocks(n)
}

/// Elementwise binary operation codes of `ferrite_binary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// `a + b`
    Add = 0,
    /// `a − b`
    Sub = 1,
    /// `a · b`
    Mul = 2,
    /// `a / b`
    Div = 3,
}

/// Elementwise unary functions of `ferrite_unary` / `ferrite_unary_bwd`, matching ferrite-core's
/// `exp`, `log`, `relu`, `sigmoid`, `tanh`, `neg`, `sqrt`, `gelu` and `silu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum UnaryOp {
    Exp = 0,
    Log = 1,
    Relu = 2,
    Sigmoid = 3,
    Tanh = 4,
    Neg = 5,
    Sqrt = 6,
    Gelu = 7,
    Silu = 8,
}

/// A block copy between two tensors split around one dim (`ferrite_slice_copy`): the
/// `[outer, len, inner]` block of `src` starting at `src_start` along a dim of size `src_dim`
/// goes to `dst` at `dst_start` along a dim of size `dst_dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct SliceCopy {
    pub outer: usize,
    pub src_dim: usize,
    pub src_start: usize,
    pub dst_dim: usize,
    pub dst_start: usize,
    pub len: usize,
    pub inner: usize,
}

/// The constants of one AdamW update (`ferrite_adamw`, ferrite-nn's `AdamW::step`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct AdamWStep {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// `1 − β1ᵗ`
    pub bc1: f32,
    /// `1 − β2ᵗ`
    pub bc2: f32,
}

/// Cross-entropy targets on the device, validated on upload: one per row, each `< vocab` or
/// ignored. Ignored rows are stored as `u32::MAX` (`FERRITE_IGNORE` in `ops.cu`).
#[derive(Debug)]
pub struct Targets {
    buf: DeviceBuffer<u32>,
    vocab: usize,
    n_valid: usize,
}

impl Targets {
    /// Upload `targets`, treating any target equal to `ignore` as ignored (pass `None` for none).
    /// Errors on a counted target `>= vocab`, or a vocab that does not fit `u32`.
    pub fn upload(
        stream: &Stream,
        targets: &[usize],
        vocab: usize,
        ignore: Option<usize>,
    ) -> Result<Targets> {
        if u32::try_from(vocab).is_err() || vocab == u32::MAX as usize {
            return Err(bad(format!("cross-entropy vocab {vocab} exceeds u32")));
        }
        let mut v = Vec::with_capacity(targets.len());
        let mut n_valid = 0;
        for (r, &t) in targets.iter().enumerate() {
            if Some(t) == ignore {
                v.push(u32::MAX);
                continue;
            }
            if t >= vocab {
                return Err(bad(format!(
                    "target {t} at row {r} out of range for vocab {vocab}"
                )));
            }
            v.push(t as u32);
            n_valid += 1;
        }
        Ok(Targets {
            buf: DeviceBuffer::from_host(stream, &v)?,
            vocab,
            n_valid,
        })
    }

    /// Rows (targets), ignored ones included.
    pub fn rows(&self) -> usize {
        self.buf.len()
    }

    /// Rows that are counted (not ignored).
    pub fn n_valid(&self) -> usize {
        self.n_valid
    }

    /// The vocabulary size the targets were checked against.
    pub fn vocab(&self) -> usize {
        self.vocab
    }
}

/// The ids of an embedding lookup grouped by id, for the deterministic backward: the distinct
/// ids, and for each the positions (rows of the gradient) where it occurs, in order.
#[derive(Debug)]
pub struct EmbeddingGroups {
    uniq: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    vocab: usize,
    n_ids: usize,
}

impl EmbeddingGroups {
    /// Group and upload `ids` (each `< vocab`). Errors on an out-of-range id or counts beyond
    /// `u32`.
    pub fn upload(stream: &Stream, ids: &[usize], vocab: usize) -> Result<EmbeddingGroups> {
        if u32::try_from(ids.len()).is_err() || u32::try_from(vocab).is_err() {
            return Err(bad(format!(
                "embedding backward: {} ids / vocab {vocab} exceed u32",
                ids.len()
            )));
        }
        if let Some((r, &id)) = ids.iter().enumerate().find(|(_, id)| **id >= vocab) {
            return Err(bad(format!(
                "token id {id} at position {r} out of range for vocab {vocab}"
            )));
        }
        // stable sort of positions by id: each group keeps the order of appearance
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&q| ids[q as usize]);
        let mut uniq = Vec::new();
        let mut offsets = Vec::new();
        for (q, &pos) in order.iter().enumerate() {
            let id = ids[pos as usize] as u32;
            if uniq.last() != Some(&id) {
                uniq.push(id);
                offsets.push(q as u32);
            }
        }
        offsets.push(order.len() as u32);
        Ok(EmbeddingGroups {
            uniq: DeviceBuffer::from_host(stream, &uniq)?,
            offsets: DeviceBuffer::from_host(stream, &offsets)?,
            positions: DeviceBuffer::from_host(stream, &order)?,
            vocab,
            n_ids: ids.len(),
        })
    }
}

impl Kernels {
    /// Queue op kernel `k` with the given parameters, plus `geom` (passed by value) as the last
    /// parameter if present.
    ///
    /// # Safety
    /// `slots` (and `geom`) must match the kernel's C signature in type and order, and every
    /// device pointer must address enough memory for every index the kernel computes from them.
    unsafe fn go(
        &self,
        k: OpK,
        stream: &Stream,
        grid: u32,
        block: u32,
        slots: &mut [Slot],
        geom: Option<&mut Geom>,
    ) -> Result<()> {
        let mut params: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|s| s as *mut Slot as *mut c_void)
            .collect();
        if let Some(g) = geom {
            params.push(g as *mut Geom as *mut c_void);
        }
        // SAFETY: forwarded from the caller.
        unsafe { self.launch_op(k as usize, stream, grid, block, &mut params) }
    }

    fn ctx_check(&self, stream: &Stream, ctxs: &[&Rc<Context>]) -> Result<()> {
        self.same_context(stream, ctxs)
    }

    /// `out = a ∘ b` through a broadcasting geometry from [`Geom::binary`] (or `Geom::default()`
    /// for equal lengths). CPU twin: `Tensor::add` / `sub` / `mul` / `div`.
    pub fn binary(
        &self,
        stream: &Stream,
        op: BinaryOp,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        geom: &Geom,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[a.context(), b.context(), out.context()])?;
        geom.validate()?;
        let n = out.len();
        let ok = match geom.numel() {
            None => a.len() == n && b.len() == n,
            Some(m) => {
                m == n
                    && (n == 0
                        || (geom.max_offset(&geom.sa) < a.len()
                            && geom.max_offset(&geom.sb) < b.len()))
            }
        };
        if !ok {
            return Err(bad(format!(
                "binary {op:?}: a {}, b {}, out {n} do not fit {geom:?}",
                a.len(),
                b.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let mut g = *geom;
        let mut s = [p(a), p(b), pm(out), i(n)?, int(op as i32)];
        // SAFETY: (const float*, const float*, float*, long long, int, FerriteGeom); every offset
        // the geometry produces was bounded above.
        unsafe {
            self.go(
                OpK::Binary,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                Some(&mut g),
            )
        }
    }

    /// Sum gradient `g` (the broadcast output's shape) down to an operand: `out[e]` is the sum of
    /// the gradient elements operand element `e` was broadcast to. CPU twin:
    /// `broadcast::reduce_to`.
    pub fn reduce_bcast(
        &self,
        stream: &Stream,
        g: &DeviceBuffer<f32>,
        r: &ReduceGeom,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[g.context(), out.context()])?;
        r.geom.validate()?;
        let gn = r.geom.numel().unwrap_or(0);
        let sb_n: usize = r.geom.sb[..r.geom.ndim as usize]
            .iter()
            .map(|&x| x as usize)
            .product();
        let fits = gn == g.len()
            && r.n_out == out.len()
            && sb_n == r.n_out
            && r.n_out > 0
            && r.n_red.checked_mul(r.n_out) == Some(gn)
            && (0..r.geom.ndim as usize)
                .all(|d| r.geom.sb[d] == 1 || r.geom.sb[d] == r.geom.dims[d])
            && r.geom.max_offset(&r.geom.sa) < g.len()
            && (r.lead == 0 || {
                // lead path: offsets are base + k·lead, base over the kept dims only
                let nd = r.geom.ndim as usize;
                let base_max: usize = (0..nd)
                    .map(|d| (r.geom.sb[d] as usize - 1) * r.geom.sa[d] as usize)
                    .sum();
                (r.n_red - 1)
                    .checked_mul(r.lead)
                    .and_then(|v| v.checked_add(base_max))
                    .is_some_and(|m| m < g.len())
            });
        if !fits {
            return Err(bad(format!(
                "reduce_bcast: g {}, out {} do not fit {r:?}",
                g.len(),
                out.len()
            )));
        }
        let mut geom = r.geom;
        let mut s = [p(g), pm(out), i(r.n_out)?, i(r.n_red)?, i(r.lead)?];
        // SAFETY: (const float*, float*, long long x3, FerriteGeom); offsets bounded above (with
        // lead == n_out, base + r·lead < n_red·n_out = g.len()).
        unsafe {
            self.go(
                OpK::ReduceBcast,
                stream,
                elementwise_grid(r.n_out),
                ELEMENTWISE_BLOCK,
                &mut s,
                Some(&mut geom),
            )
        }
    }

    fn same_len(what: &str, lens: &[usize]) -> Result<usize> {
        match lens.split_first() {
            Some((&n, rest)) if rest.iter().all(|&l| l == n) => Ok(n),
            _ => Err(bad(format!("{what}: lengths {lens:?} differ"))),
        }
    }

    /// `out = f(x)` elementwise. CPU twin: the unary ops of ferrite-core.
    pub fn unary(
        &self,
        stream: &Stream,
        op: UnaryOp,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), out.context()])?;
        let n = Self::same_len("unary", &[x.len(), out.len()])?;
        if n == 0 {
            return Ok(());
        }
        let mut s = [p(x), pm(out), i(n)?, int(op as i32)];
        // SAFETY: (const float*, float*, long long, int); both buffers hold n.
        unsafe {
            self.go(
                OpK::Unary,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// `out = f'(x) · g` elementwise (the backward of [`Kernels::unary`]).
    pub fn unary_backward(
        &self,
        stream: &Stream,
        op: UnaryOp,
        x: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), g.context(), out.context()])?;
        let n = Self::same_len("unary_backward", &[x.len(), g.len(), out.len()])?;
        if n == 0 {
            return Ok(());
        }
        let mut s = [p(x), p(g), pm(out), i(n)?, int(op as i32)];
        // SAFETY: (const float*, const float*, float*, long long, int); all hold n.
        unsafe {
            self.go(
                OpK::UnaryBwd,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// `acc += g` elementwise (gradient accumulation).
    pub fn add_inplace(
        &self,
        stream: &Stream,
        acc: &mut DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[acc.context(), g.context()])?;
        let n = Self::same_len("add_inplace", &[acc.len(), g.len()])?;
        if n == 0 {
            return Ok(());
        }
        let mut s = [pm(acc), p(g), i(n)?];
        // SAFETY: (float*, const float*, long long); both hold n.
        unsafe {
            self.go(
                OpK::AddInplace,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// Every element of `out` set to `scalar[0] / div` (the backward of sum and mean).
    pub fn fill_div(
        &self,
        stream: &Stream,
        scalar: &DeviceBuffer<f32>,
        div: f32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[scalar.context(), out.context()])?;
        if scalar.len() != 1 {
            return Err(bad(format!(
                "fill_div: scalar has {} elements",
                scalar.len()
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        let mut s = [p(scalar), f(div), pm(out), i(out.len())?];
        // SAFETY: (const float*, float, float*, long long); scalar holds 1, out holds n.
        unsafe {
            self.go(
                OpK::FillDiv,
                stream,
                elementwise_grid(out.len()),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn two_stage_sum(
        &self,
        stream: &Stream,
        stage1: OpK,
        x: &DeviceBuffer<f32>,
        div: f64,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), scratch.context(), out.context()])?;
        if out.len() != 1 {
            return Err(bad(format!("sum: output has {} elements", out.len())));
        }
        let blocks = sum_blocks(x.len());
        if scratch.len() < 2 * blocks {
            return Err(bad(format!(
                "sum: scratch of {} floats, need {} (sum_scratch_len)",
                scratch.len(),
                2 * blocks
            )));
        }
        let mut s1 = [p(x), i(x.len())?, pm(scratch)];
        // SAFETY: (const float*, long long, double*); `blocks` blocks each write one double
        // part[blockIdx], inside the 2·blocks floats checked above (cuMemAlloc aligns to 256 B).
        unsafe {
            self.go(
                stage1,
                stream,
                blocks as u32,
                ELEMENTWISE_BLOCK,
                &mut s1,
                None,
            )?;
        }
        let mut s2 = [p(scratch), i(blocks)?, d(div), pm(out)];
        // SAFETY: (const double*, long long, double, float*); scratch holds `blocks` doubles.
        unsafe { self.go(OpK::SumFinish, stream, 1, ELEMENTWISE_BLOCK, &mut s2, None) }
    }

    /// `out[0] = (Σ x) / div`, accumulated in f64 (ferrite-core's `sum` uses `div = 1`, `mean`
    /// the element count). `scratch` holds the per-block partial sums: at least
    /// [`sum_scratch_len`]`(x.len())` floats, and it must stay alive until the launches finish
    /// (stream order: reuse it only for later work on the same stream).
    pub fn sum_all(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        div: f64,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.two_stage_sum(stream, OpK::SumPartial, x, div, scratch, out)
    }

    /// `out[0] = Σ x²`, accumulated in f64 (a gradient's squared L2 norm); `scratch` as in
    /// [`Kernels::sum_all`].
    pub fn sum_squares(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.two_stage_sum(stream, OpK::SumSqPartial, x, 1.0, scratch, out)
    }

    fn dim_check(what: &str, outer: usize, n: usize, inner: usize) -> Result<(usize, usize)> {
        let full = outer
            .checked_mul(n)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| bad(format!("{what}: size overflow")))?;
        Ok((full, outer * inner))
    }

    /// Sum (or mean) over the middle dim of `x` viewed as `[outer, n, inner]`, in f64. CPU twin:
    /// `Tensor::sum_dim` / `mean_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn sum_dim(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        inner: usize,
        mean: bool,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), out.context()])?;
        let (full, red) = Self::dim_check("sum_dim", outer, n, inner)?;
        if x.len() != full || out.len() != red {
            return Err(bad(format!(
                "sum_dim: x {}, out {} for [{outer}, {n}, {inner}]",
                x.len(),
                out.len()
            )));
        }
        if red == 0 {
            return Ok(());
        }
        let mut s = [p(x), pm(out), i(outer)?, i(n)?, i(inner)?, int(mean as i32)];
        // SAFETY: (const float*, float*, long long x3, int); sizes checked above.
        unsafe {
            self.go(
                OpK::SumDim,
                stream,
                elementwise_grid(red),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// The backward of [`Kernels::sum_dim`]: `g` `[outer, inner]` broadcast to
    /// `[outer, n, inner]` (divided by `n` for a mean).
    #[allow(clippy::too_many_arguments)]
    pub fn sum_dim_backward(
        &self,
        stream: &Stream,
        g: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        inner: usize,
        mean: bool,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[g.context(), out.context()])?;
        let (full, red) = Self::dim_check("sum_dim_backward", outer, n, inner)?;
        if g.len() != red || out.len() != full {
            return Err(bad(format!(
                "sum_dim_backward: g {}, out {} for [{outer}, {n}, {inner}]",
                g.len(),
                out.len()
            )));
        }
        if full == 0 {
            return Ok(());
        }
        let mut s = [p(g), pm(out), i(outer)?, i(n)?, i(inner)?, int(mean as i32)];
        // SAFETY: (const float*, float*, long long x3, int); sizes checked above.
        unsafe {
            self.go(
                OpK::SumDimBwd,
                stream,
                elementwise_grid(full),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// `out` = `x` permuted through a geometry from [`Geom::permute`]. CPU twin:
    /// `ferrite_core::kernels::permute`.
    pub fn permute(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        geom: &Geom,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), out.context()])?;
        geom.validate()?;
        let n = out.len();
        let ok = x.len() == n
            && match geom.numel() {
                None => true,
                Some(m) => m == n && (n == 0 || geom.max_offset(&geom.sa) < x.len()),
            };
        if !ok {
            return Err(bad(format!(
                "permute: x {}, out {n} do not fit {geom:?}",
                x.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        if geom.ndim == 0 {
            return out.copy_from_device(stream, x);
        }
        let mut g = *geom;
        let mut s = [p(x), pm(out), i(n)?];
        // SAFETY: (const float*, float*, long long, FerriteGeom); offsets bounded above.
        unsafe {
            self.go(
                OpK::Permute,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                Some(&mut g),
            )
        }
    }

    /// Copy one `[outer, len, inner]` block from `src` into `dst` per `c` (narrow and concat,
    /// forward and backward). Elements of `dst` outside the block are left as they are.
    pub fn slice_copy(
        &self,
        stream: &Stream,
        src: &DeviceBuffer<f32>,
        dst: &mut DeviceBuffer<f32>,
        c: &SliceCopy,
    ) -> Result<()> {
        self.ctx_check(stream, &[src.context(), dst.context()])?;
        let size = |dim: usize| {
            c.outer
                .checked_mul(dim)
                .and_then(|v| v.checked_mul(c.inner))
        };
        let fits = c
            .src_start
            .checked_add(c.len)
            .is_some_and(|e| e <= c.src_dim)
            && c.dst_start
                .checked_add(c.len)
                .is_some_and(|e| e <= c.dst_dim)
            && size(c.src_dim) == Some(src.len())
            && size(c.dst_dim) == Some(dst.len());
        if !fits {
            return Err(bad(format!(
                "slice_copy: src {}, dst {} do not fit {c:?}",
                src.len(),
                dst.len()
            )));
        }
        let n = c.outer * c.len * c.inner;
        if n == 0 {
            return Ok(());
        }
        let mut s = [
            p(src),
            pm(dst),
            i(c.outer)?,
            i(c.src_dim)?,
            i(c.src_start)?,
            i(c.dst_dim)?,
            i(c.dst_start)?,
            i(c.len)?,
            i(c.inner)?,
        ];
        // SAFETY: (const float*, float*, long long x7); both blocks lie inside their buffers.
        unsafe {
            self.go(
                OpK::SliceCopy,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// `[outer, n, inner]` → `[outer, n·reps, inner]`, each slice repeated `reps` times in place.
    /// CPU twin: `Tensor::repeat_interleave`.
    #[allow(clippy::too_many_arguments)]
    pub fn repeat_interleave(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        reps: usize,
        inner: usize,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.repeat_common(
            OpK::RepeatInterleave,
            stream,
            x,
            outer,
            n,
            reps,
            inner,
            out,
            false,
        )
    }

    /// The backward of [`Kernels::repeat_interleave`]: `g` `[outer, n·reps, inner]` summed back
    /// to `[outer, n, inner]`.
    #[allow(clippy::too_many_arguments)]
    pub fn repeat_interleave_backward(
        &self,
        stream: &Stream,
        g: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        reps: usize,
        inner: usize,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.repeat_common(
            OpK::RepeatInterleaveBwd,
            stream,
            g,
            outer,
            n,
            reps,
            inner,
            out,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn repeat_common(
        &self,
        k: OpK,
        stream: &Stream,
        src: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        reps: usize,
        inner: usize,
        out: &mut DeviceBuffer<f32>,
        backward: bool,
    ) -> Result<()> {
        self.ctx_check(stream, &[src.context(), out.context()])?;
        let small = Self::dim_check("repeat_interleave", outer, n, inner)?.0;
        let big = small
            .checked_mul(reps)
            .ok_or_else(|| bad("repeat_interleave: size overflow".into()))?;
        let (want_src, want_out) = if backward { (big, small) } else { (small, big) };
        if src.len() != want_src || out.len() != want_out {
            return Err(bad(format!(
                "repeat_interleave: src {}, out {} for [{outer}, {n}, {inner}] x {reps}",
                src.len(),
                out.len()
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        let mut s = [p(src), pm(out), i(outer)?, i(n)?, i(reps)?, i(inner)?];
        // SAFETY: (const float*, float*, long long x4); sizes checked above.
        unsafe {
            self.go(
                k,
                stream,
                elementwise_grid(out.len()),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// Row softmax of `scale · x` over rows of `cols`; with `causal_t > 0`, row `r` keeps only
    /// its first `r % causal_t + 1` entries (the rest are exactly 0). CPU twin:
    /// `Tensor::softmax` / `causal_softmax`.
    pub fn softmax_forward(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        cols: usize,
        scale: f32,
        causal_t: usize,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), out.context()])?;
        if x.len() != out.len() || !x.len().is_multiple_of(cols) || causal_t > cols {
            return Err(bad(format!(
                "softmax_forward: {} -> {} in rows of {cols} (causal {causal_t})",
                x.len(),
                out.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let rows = x.len() / cols;
        let grid = rows_grid(rows, "softmax_forward")?;
        let mut s = [p(x), pm(out), i(rows)?, i(cols)?, f(scale), i(causal_t)?];
        // SAFETY: (const float*, float*, long long, long long, float, long long); rows·cols each.
        unsafe { self.go(OpK::SoftmaxFwd, stream, grid, row_block(cols), &mut s, None) }
    }

    /// `out = scale · s ⊙ (g − rowsum(g ⊙ s))`: the softmax backward from its output `s`.
    pub fn softmax_backward(
        &self,
        stream: &Stream,
        sm: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        cols: usize,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[sm.context(), g.context(), out.context()])?;
        let n = Self::same_len("softmax_backward", &[sm.len(), g.len(), out.len()])?;
        if !n.is_multiple_of(cols) {
            return Err(bad(format!("softmax_backward: {n} not in rows of {cols}")));
        }
        if n == 0 {
            return Ok(());
        }
        let rows = n / cols;
        let grid = rows_grid(rows, "softmax_backward")?;
        let mut s = [p(sm), p(g), pm(out), i(rows)?, i(cols)?, f(scale)];
        // SAFETY: (const float*, const float*, float*, long long, long long, float).
        unsafe { self.go(OpK::SoftmaxBwd, stream, grid, row_block(cols), &mut s, None) }
    }

    /// LayerNorm backward from the forward's saved `mean` / `rstd`: `dx` per row, `dw` and `db`
    /// summed over rows. CPU twin: ferrite-core's `layernorm_backward`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_backward(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        mean: &DeviceBuffer<f32>,
        rstd: &DeviceBuffer<f32>,
        dx: &mut DeviceBuffer<f32>,
        dw: &mut DeviceBuffer<f32>,
        db: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[
                x.context(),
                w.context(),
                g.context(),
                mean.context(),
                rstd.context(),
                dx.context(),
                dw.context(),
                db.context(),
            ],
        )?;
        let c = w.len();
        let n = Self::same_len("layernorm_backward", &[x.len(), g.len(), dx.len()])?;
        let rows = n.checked_div(c).unwrap_or(0);
        let ok = c > 0
            && n.is_multiple_of(c)
            && mean.len() == rows
            && rstd.len() == rows
            && dw.len() == c
            && db.len() == c;
        if !ok {
            return Err(bad(format!(
                "layernorm_backward: x {n}, w {c}, mean {}, rstd {}, dw {}, db {}",
                mean.len(),
                rstd.len(),
                dw.len(),
                db.len()
            )));
        }
        let mut s = [
            p(x),
            p(g),
            p(mean),
            p(rstd),
            pm(dw),
            pm(db),
            i(rows)?,
            i(c)?,
        ];
        // SAFETY: (const float* x4, float* x2, long long x2); rows·c and c elements.
        unsafe {
            self.go(
                OpK::LayerNormBwdDwDb,
                stream,
                elementwise_grid(c),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )?;
        }
        if rows == 0 {
            return Ok(());
        }
        let grid = rows_grid(rows, "layernorm_backward")?;
        let mut s = [p(x), p(w), p(g), p(mean), p(rstd), pm(dx), i(rows)?, i(c)?];
        // SAFETY: (const float* x5, float*, long long x2); sizes checked above.
        unsafe {
            self.go(
                OpK::LayerNormBwdDx,
                stream,
                grid,
                row_block(c),
                &mut s,
                None,
            )
        }
    }

    /// RMSNorm forward over rows of `c = w.len()`: `out = x / √(mean(x²) + eps) · w`, writing
    /// 1/rms per row to `rstd`. CPU twin: `ferrite_core::kernels::rmsnorm_rows`.
    pub fn rmsnorm_rows(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        eps: f32,
        out: &mut DeviceBuffer<f32>,
        rstd: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[x.context(), w.context(), out.context(), rstd.context()],
        )?;
        let c = w.len();
        let rows = x.len().checked_div(c).unwrap_or(0);
        if c == 0 || x.len() != out.len() || !x.len().is_multiple_of(c) || rstd.len() != rows {
            return Err(bad(format!(
                "rmsnorm_rows: x {}, w {c}, out {}, rstd {}",
                x.len(),
                out.len(),
                rstd.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let grid = rows_grid(rows, "rmsnorm_rows")?;
        let mut s = [p(x), p(w), pm(out), pm(rstd), i(rows)?, i(c)?, f(eps)];
        // SAFETY: (const float* x2, float* x2, long long x2, float); sizes checked above.
        unsafe { self.go(OpK::RmsNormFwd, stream, grid, row_block(c), &mut s, None) }
    }

    /// RMSNorm backward: `dx` per row and `dw` summed over rows. CPU twin: ferrite-core's
    /// `rmsnorm_backward`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_backward(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        rstd: &DeviceBuffer<f32>,
        dx: &mut DeviceBuffer<f32>,
        dw: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[
                x.context(),
                w.context(),
                g.context(),
                rstd.context(),
                dx.context(),
                dw.context(),
            ],
        )?;
        let c = w.len();
        let n = Self::same_len("rmsnorm_backward", &[x.len(), g.len(), dx.len()])?;
        let rows = n.checked_div(c).unwrap_or(0);
        if c == 0 || !n.is_multiple_of(c) || rstd.len() != rows || dw.len() != c {
            return Err(bad(format!(
                "rmsnorm_backward: x {n}, w {c}, rstd {}, dw {}",
                rstd.len(),
                dw.len()
            )));
        }
        let mut s = [p(x), p(g), p(rstd), pm(dw), i(rows)?, i(c)?];
        // SAFETY: (const float* x3, float*, long long x2); sizes checked above.
        unsafe {
            self.go(
                OpK::RmsNormBwdDw,
                stream,
                elementwise_grid(c),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )?;
        }
        if rows == 0 {
            return Ok(());
        }
        let grid = rows_grid(rows, "rmsnorm_backward")?;
        let mut s = [p(x), p(w), p(g), p(rstd), pm(dx), i(rows)?, i(c)?];
        // SAFETY: (const float* x4, float*, long long x2); sizes checked above.
        unsafe { self.go(OpK::RmsNormBwdDx, stream, grid, row_block(c), &mut s, None) }
    }

    /// Rotary embedding of rows of `d` floats, row `r` at table position `r % t` (`cos`/`sin`
    /// are `[t, d/2]`, from `ferrite_core::kernels::rope_tables`); `inverse` rotates back (the
    /// backward). CPU twin: `ferrite_core::kernels::rope_rotate`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        cos: &DeviceBuffer<f32>,
        sin: &DeviceBuffer<f32>,
        t: usize,
        d: usize,
        inverse: bool,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[x.context(), cos.context(), sin.context(), out.context()],
        )?;
        let half = d / 2;
        let rows = x.len().checked_div(d).unwrap_or(0);
        let table = t.checked_mul(half);
        let ok = d.is_multiple_of(2)
            && x.len() == out.len()
            && (d == 0 || x.len().is_multiple_of(d))
            && table == Some(cos.len())
            && table == Some(sin.len())
            && (rows == 0 || t > 0);
        if !ok {
            return Err(bad(format!(
                "rope: x {}, out {}, cos {}, sin {} for t {t}, d {d}",
                x.len(),
                out.len(),
                cos.len(),
                sin.len()
            )));
        }
        let n = rows * half;
        if n == 0 {
            return Ok(());
        }
        let mut s = [
            p(x),
            pm(out),
            p(cos),
            p(sin),
            i(rows)?,
            i(t)?,
            i(d)?,
            int(inverse as i32),
        ];
        // SAFETY: (const float*, float*, const float* x2, long long x3, int); rows·d elements,
        // tables t·d/2 and r % t < t.
        unsafe {
            self.go(
                OpK::Rope,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// Embedding backward: row `id` of `grad` (`[vocab, c]`) gets, added to it, the sum of the
    /// gradient rows of `g` (`[ids, c]`) where `id` occurred, summed in order of appearance. No
    /// atomics, so the result is deterministic. CPU twin: `Tensor::accumulate_grad_rows`.
    pub fn embedding_backward(
        &self,
        stream: &Stream,
        g: &DeviceBuffer<f32>,
        groups: &EmbeddingGroups,
        c: usize,
        grad: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[g.context(), groups.uniq.context(), grad.context()],
        )?;
        let ok = groups.n_ids.checked_mul(c) == Some(g.len())
            && groups.vocab.checked_mul(c) == Some(grad.len());
        if !ok {
            return Err(bad(format!(
                "embedding_backward: g {}, grad {} for {} ids, vocab {}, width {c}",
                g.len(),
                grad.len(),
                groups.n_ids,
                groups.vocab
            )));
        }
        let n = groups.uniq.len() * c;
        if n == 0 {
            return Ok(());
        }
        let mut s = [
            p(g),
            p(&groups.uniq),
            p(&groups.offsets),
            p(&groups.positions),
            i(groups.uniq.len())?,
            i(c)?,
            pm(grad),
        ];
        // SAFETY: (const float*, const unsigned* x3, long long x2, float*); the groups were
        // validated on upload (ids < vocab, positions < n_ids, offsets monotone up to n_ids).
        unsafe {
            self.go(
                OpK::EmbeddingBwd,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// Fused softmax + NLL per row of `x` (`[rows, vocab]`): `probs` gets the softmax rows and
    /// `loss_rows` the per-row loss `logsumexp − x[target]`; ignored rows get zeros. CPU twin:
    /// `Tensor::cross_entropy` / `cross_entropy_masked`.
    pub fn cross_entropy_forward(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        targets: &Targets,
        probs: &mut DeviceBuffer<f32>,
        loss_rows: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[
                x.context(),
                targets.buf.context(),
                probs.context(),
                loss_rows.context(),
            ],
        )?;
        let (rows, v) = (targets.rows(), targets.vocab);
        let ok = rows.checked_mul(v) == Some(x.len())
            && probs.len() == x.len()
            && loss_rows.len() == rows;
        if !ok {
            return Err(bad(format!(
                "cross_entropy_forward: x {}, probs {}, loss {} for {rows} rows of {v}",
                x.len(),
                probs.len(),
                loss_rows.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let grid = rows_grid(rows, "cross_entropy_forward")?;
        let mut s = [
            p(x),
            p(&targets.buf),
            pm(probs),
            pm(loss_rows),
            i(rows)?,
            i(v)?,
        ];
        // SAFETY: (const float*, const unsigned*, float* x2, long long x2); targets < v or
        // ignored (validated on upload).
        unsafe { self.go(OpK::CeFwd, stream, grid, row_block(v), &mut s, None) }
    }

    /// Cross-entropy backward: `out = (probs − onehot) · g[0] / n_valid`, ignored rows 0.
    pub fn cross_entropy_backward(
        &self,
        stream: &Stream,
        probs: &DeviceBuffer<f32>,
        targets: &Targets,
        g: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[
                probs.context(),
                targets.buf.context(),
                g.context(),
                out.context(),
            ],
        )?;
        let (rows, v) = (targets.rows(), targets.vocab);
        if rows.checked_mul(v) != Some(probs.len()) || out.len() != probs.len() || g.len() != 1 {
            return Err(bad(format!(
                "cross_entropy_backward: probs {}, out {}, g {} for {rows} rows of {v}",
                probs.len(),
                out.len(),
                g.len()
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        let mut s = [
            p(probs),
            p(&targets.buf),
            p(g),
            pm(out),
            i(rows)?,
            i(v)?,
            f(targets.n_valid as f32),
        ];
        // SAFETY: (const float*, const unsigned*, const float*, float*, long long x2, float).
        unsafe {
            self.go(
                OpK::CeBwd,
                stream,
                elementwise_grid(out.len()),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// One fused AdamW update of `w` with gradient `g` and moments `m`, `v` (all the same
    /// length). CPU twin: ferrite-nn's `AdamW::step`.
    pub fn adamw(
        &self,
        stream: &Stream,
        w: &mut DeviceBuffer<f32>,
        g: &DeviceBuffer<f32>,
        m: &mut DeviceBuffer<f32>,
        v: &mut DeviceBuffer<f32>,
        h: &AdamWStep,
    ) -> Result<()> {
        self.ctx_check(
            stream,
            &[w.context(), g.context(), m.context(), v.context()],
        )?;
        let n = Self::same_len("adamw", &[w.len(), g.len(), m.len(), v.len()])?;
        if n == 0 {
            return Ok(());
        }
        let mut s = [
            pm(w),
            p(g),
            pm(m),
            pm(v),
            i(n)?,
            f(h.lr),
            f(h.beta1),
            f(h.beta2),
            f(h.eps),
            f(h.weight_decay),
            f(h.bc1),
            f(h.bc2),
        ];
        // SAFETY: (float*, const float*, float* x2, long long, float x7); all hold n.
        unsafe {
            self.go(
                OpK::AdamW,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }

    /// Floats of `out` that [`Kernels::sum_squares_slot`] needs for `slots` f64 results (two
    /// floats hold one f64).
    pub fn f64_slots_len(slots: usize) -> usize {
        2 * slots
    }

    /// `out` slot `slot` (an f64 occupying floats `2·slot` and `2·slot + 1`) = `Σ x²`,
    /// accumulated in f64 (one parameter's squared gradient norm). Queue one call per gradient
    /// into the same `out`, read it back once and decode it with [`f64_values`]: a whole global
    /// norm costs one device-to-host copy. `scratch` as in [`Kernels::sum_all`]; one scratch
    /// buffer can serve every call (stream order).
    pub fn sum_squares_slot(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        scratch: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        slot: usize,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), scratch.context(), out.context()])?;
        let need = slot
            .checked_add(1)
            .map(Self::f64_slots_len)
            .ok_or_else(|| bad(format!("sum_squares_slot: slot {slot}")))?;
        if out.len() < need {
            return Err(bad(format!(
                "sum_squares_slot: slot {slot} needs {need} floats, out has {}",
                out.len()
            )));
        }
        let blocks = sum_blocks(x.len());
        if scratch.len() < 2 * blocks {
            return Err(bad(format!(
                "sum_squares_slot: scratch of {} floats, need {} (sum_scratch_len)",
                scratch.len(),
                2 * blocks
            )));
        }
        let mut s1 = [p(x), i(x.len())?, pm(scratch)];
        // SAFETY: (const float*, long long, double*); `blocks` blocks each write one double
        // part[blockIdx], inside the 2·blocks floats checked above (cuMemAlloc aligns to 256 B).
        unsafe {
            self.go(
                OpK::SumSqPartial,
                stream,
                blocks as u32,
                ELEMENTWISE_BLOCK,
                &mut s1,
                None,
            )?;
        }
        let mut s2 = [p(scratch), i(blocks)?, pm(out), i(slot)?];
        // SAFETY: (const double*, long long, double*, long long); scratch holds `blocks` doubles
        // and out at least slot + 1 (checked above; 8-byte aligned since the base is).
        unsafe {
            self.go(
                OpK::SumFinishF64,
                stream,
                1,
                ELEMENTWISE_BLOCK,
                &mut s2,
                None,
            )
        }
    }

    /// `x *= s` in place. CPU twin: the rescaling in ferrite-nn's `clip_grad_norm`.
    pub fn scale_inplace(&self, stream: &Stream, x: &mut DeviceBuffer<f32>, s: f32) -> Result<()> {
        self.ctx_check(stream, &[x.context()])?;
        if x.is_empty() {
            return Ok(());
        }
        let n = x.len();
        let mut sl = [pm(x), f(s), i(n)?];
        // SAFETY: (float*, float, long long); x holds n.
        unsafe {
            self.go(
                OpK::ScaleInplace,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut sl,
                None,
            )
        }
    }

    /// Max over the middle dim of `x` viewed as `[outer, n, inner]`: `vals` and `idx` get, per
    /// `[outer, inner]` position, the maximum and its index along the dim (the first maximum; the
    /// first NaN if there is one). CPU twin: `Tensor::max_dim` / `argmax_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn max_dim(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        outer: usize,
        n: usize,
        inner: usize,
        vals: &mut DeviceBuffer<f32>,
        idx: &mut DeviceBuffer<u32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), vals.context(), idx.context()])?;
        let (full, m) = Self::dim_check("max_dim", outer, n, inner)?;
        if x.len() != full || vals.len() != m || idx.len() != m {
            return Err(bad(format!(
                "max_dim: x {}, vals {}, idx {} for [{outer}, {n}, {inner}]",
                x.len(),
                vals.len(),
                idx.len()
            )));
        }
        if m == 0 {
            return Ok(());
        }
        if n == 0 || u32::try_from(n).is_err() {
            return Err(bad(format!("max_dim: reduction dim of size {n}")));
        }
        let mut s = [p(x), pm(vals), pm(idx), i(outer)?, i(n)?, i(inner)?];
        // SAFETY: (const float*, float*, unsigned*, long long x3); x holds outer·n·inner, vals and
        // idx outer·inner (checked above), and every index the kernel writes is < n ≤ u32::MAX.
        unsafe {
            self.go(
                OpK::MaxDim,
                stream,
                elementwise_grid(m),
                ELEMENTWISE_BLOCK,
                &mut s,
                None,
            )
        }
    }
}

impl Kernels {
    /// `y = fp16(x)` elementwise: round to nearest even, overflow to ±infinity (bit-identical to
    /// [`F16::from_f32`] for every finite and infinite input; NaN stays NaN). The operand
    /// conversion of the mixed-precision GEMMs.
    pub fn to_f16(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<F16>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), y.context()])?;
        if x.len() != y.len() {
            return Err(bad(format!(
                "to_f16: {} floats into {} halves",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let n = x.len();
        let mut sl = [p(x), pm(y), i(n)?];
        // SAFETY: (const float*, unsigned short*, long long); both buffers hold n elements.
        unsafe {
            self.go(
                OpK::ToF16,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut sl,
                None,
            )
        }
    }

    /// `y = f32(x)` elementwise (exact).
    pub fn f16_to_f32(
        &self,
        stream: &Stream,
        x: &DeviceBuffer<F16>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.ctx_check(stream, &[x.context(), y.context()])?;
        if x.len() != y.len() {
            return Err(bad(format!(
                "f16_to_f32: {} halves into {} floats",
                x.len(),
                y.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let n = x.len();
        let mut sl = [p(x), pm(y), i(n)?];
        // SAFETY: (const unsigned short*, float*, long long); both buffers hold n elements.
        unsafe {
            self.go(
                OpK::F16ToF32,
                stream,
                elementwise_grid(n),
                ELEMENTWISE_BLOCK,
                &mut sl,
                None,
            )
        }
    }
}

/// Decode the f64 results [`Kernels::sum_squares_slot`] wrote (read back as floats): two floats
/// per value, the low word first (both the GPU and the host are little-endian). The bits are
/// moved, never computed with, so every value (NaN payloads included) arrives exactly.
pub fn f64_values(raw: &[f32]) -> Vec<f64> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|[lo, hi]| f64::from_bits(u64::from(lo.to_bits()) | (u64::from(hi.to_bits()) << 32)))
        .collect()
}
