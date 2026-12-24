//! The tensor node and the reverse-mode engine.

use std::cell::{Cell, Ref, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{AutogradError, ShapeError};
use crate::ops::Op;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Whether new ops record themselves for backward on this thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// Run `f` without recording a graph (inference, optimizer updates, evaluation).
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|g| g.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|g| g.replace(false)));
    f()
}

pub(crate) struct Inner {
    pub(crate) id: usize,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: RefCell<Vec<f32>>,
    pub(crate) grad: RefCell<Option<Vec<f32>>>,
    /// Whether this tensor takes part in autograd. Fixed for op outputs; for leaves it can be
    /// switched with [`Tensor::set_requires_grad`] (parameter freezing). A `Cell` so the switch is
    /// visible through every clone of the handle, like the data.
    pub(crate) requires_grad: Cell<bool>,
    pub(crate) op: Option<Op>,
    /// Bumped by every in-place write to `data` (`update_data`). Shared by all clones of the
    /// handle, because they share the storage.
    pub(crate) version: Cell<u64>,
    /// The versions of `op.saved()` when the op ran, in the same order; backward refuses to run
    /// if any of them has changed since (see `AutogradError::ModifiedInPlace`).
    pub(crate) saved_versions: Vec<u64>,
}

/// Dropping the last handle to a deep graph would otherwise recurse once per node (Inner drops
/// its Op, which drops its input Tensors, ...) and overflow the stack for long chains. Unlink the
/// graph iteratively instead: every input we hold the last reference to has its own op detached
/// and queued before it is dropped, so each drop is shallow.
impl Drop for Inner {
    fn drop(&mut self) {
        let mut pending: Vec<Op> = self.op.take().into_iter().collect();
        while let Some(op) = pending.pop() {
            for t in op.into_inputs() {
                if let Ok(mut inner) = Rc::try_unwrap(t.0) {
                    pending.extend(inner.op.take());
                }
            }
        }
    }
}

/// A contiguous, row-major f32 tensor that can take part in automatic differentiation.
///
/// Cloning a `Tensor` is cheap: it clones the handle, not the data.
#[derive(Clone)]
pub struct Tensor(pub(crate) Rc<Inner>);

impl Tensor {
    // ---- construction -------------------------------------------------------------------------
    /// A leaf holding `data` laid out row-major as `shape`.
    ///
    /// # Panics
    /// If `data.len()` differs from the element count of `shape`, or that count overflows
    /// `usize`. [`Tensor::try_from_vec`] returns these as errors instead.
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::try_from_vec(data, shape).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`Tensor::from_vec`].
    pub fn try_from_vec(data: Vec<f32>, shape: &[usize]) -> Result<Tensor, ShapeError> {
        let n = checked_numel(shape)?;
        if data.len() != n {
            return Err(ShapeError::DataLength {
                len: data.len(),
                shape: shape.to_vec(),
            });
        }
        Ok(Tensor::make(data, shape.to_vec(), false, None))
    }

    /// # Panics
    /// If the element count of `shape` overflows `usize` (see [`Tensor::try_zeros`]).
    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::try_zeros(shape).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`Tensor::zeros`]: an error, not a panic, when the element count overflows.
    pub fn try_zeros(shape: &[usize]) -> Result<Tensor, ShapeError> {
        Tensor::try_full(shape, 0.0)
    }

    /// # Panics
    /// If the element count of `shape` overflows `usize` (see [`Tensor::try_ones`]).
    pub fn ones(shape: &[usize]) -> Tensor {
        Tensor::try_ones(shape).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`Tensor::ones`].
    pub fn try_ones(shape: &[usize]) -> Result<Tensor, ShapeError> {
        Tensor::try_full(shape, 1.0)
    }

    /// Every element equal to `value`; an error when the element count overflows.
    pub fn try_full(shape: &[usize], value: f32) -> Result<Tensor, ShapeError> {
        let n = checked_numel(shape)?;
        Tensor::try_from_vec(vec![value; n], shape)
    }

    /// Normal(0, std) with a deterministic xorshift + Box-Muller generator (no external RNG crate).
    pub fn randn(shape: &[usize], std: f32, seed: u64) -> Tensor {
        let mut rng = XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n = numel(shape);
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let u1 = rng.uniform().max(f64::MIN_POSITIVE);
            let u2 = rng.uniform();
            let r = (-2.0 * u1.ln()).sqrt();
            let t = std::f64::consts::TAU * u2;
            v.push((r * t.cos()) as f32 * std);
            if v.len() < n {
                v.push((r * t.sin()) as f32 * std);
            }
        }
        Tensor::from_vec(v, shape)
    }

    /// Mark this leaf as a parameter whose gradient should be accumulated.
    pub fn requires_grad(self) -> Tensor {
        assert!(
            self.0.op.is_none(),
            "requires_grad() is only for leaf tensors"
        );
        Tensor::make(self.to_vec(), self.0.shape.clone(), true, None)
    }

    /// Switch gradient tracking of this **leaf** on or off in place, for every clone of the handle
    /// (unlike [`Tensor::requires_grad`], which builds a new tensor). This is parameter freezing:
    ///
    /// - ops recorded while a leaf is off do not track it (if no other input is tracked, the op
    ///   records nothing), and backward never computes or accumulates a gradient into it;
    /// - its existing `.grad()` is left as it is (call [`Tensor::zero_grad`] to drop it);
    /// - turning it back on affects graphs built afterwards. Switch between training steps, not
    ///   between a forward pass and its backward: a graph built while the leaf was frozen has no
    ///   path to it.
    ///
    /// `set_requires_grad(true)` on a plain leaf makes it a parameter without copying its data.
    ///
    /// # Panics
    /// If `self` is the output of an op (only leaves can be frozen; an intermediate's tracking is
    /// decided by its inputs).
    pub fn set_requires_grad(&self, on: bool) {
        assert!(
            self.0.op.is_none(),
            "set_requires_grad() is only for leaf tensors"
        );
        self.0.requires_grad.set(on);
    }

    pub(crate) fn make(
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
        op: Option<Op>,
    ) -> Tensor {
        // The one place every tensor is built: the shape/data invariant is checked here, so no
        // tensor whose shape and data disagree can exist (an op computing a wrong output size is a
        // bug in ferrite-core, hence a panic rather than an error).
        assert_eq!(
            data.len(),
            numel(&shape),
            "internal: data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        let saved_versions = op
            .as_ref()
            .map(|op| op.saved().iter().map(|(_, t)| t.version()).collect())
            .unwrap_or_default();
        Tensor(Rc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            data: RefCell::new(data),
            grad: RefCell::new(None),
            requires_grad: Cell::new(requires_grad),
            op,
            version: Cell::new(0),
            saved_versions,
        }))
    }

    /// Output of an op: records `op` only when gradients are on and some input needs a gradient.
    pub(crate) fn from_op(data: Vec<f32>, shape: Vec<usize>, op: Op) -> Tensor {
        let track = is_grad_enabled() && op.inputs().iter().any(|t| t.is_tracked());
        if track {
            Tensor::make(data, shape, true, Some(op))
        } else {
            Tensor::make(data, shape, false, None)
        }
    }

    // ---- access -----------------------------------------------------------------------------
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn numel(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    pub fn id(&self) -> usize {
        self.0.id
    }
    /// Whether this tensor takes part in autograd: a leaf made with [`Tensor::requires_grad`] (and
    /// not frozen with [`Tensor::set_requires_grad`]), or the output of an op with a tracked input.
    pub fn is_tracked(&self) -> bool {
        self.0.requires_grad.get()
    }
    /// How many times this tensor's storage has been modified in place (by
    /// [`Tensor::update_data`]). Ops record the versions of the tensors their backward needs, and
    /// backward fails if one changed in between.
    pub fn version(&self) -> u64 {
        self.0.version.get()
    }
    pub fn data(&self) -> Ref<'_, Vec<f32>> {
        self.0.data.borrow()
    }
    pub fn to_vec(&self) -> Vec<f32> {
        self.0.data.borrow().clone()
    }
    /// The scalar value of a one-element tensor (e.g. a loss).
    pub fn item(&self) -> f32 {
        assert_eq!(
            self.numel(),
            1,
            "item() needs a one-element tensor, got {:?}",
            self.shape()
        );
        self.0.data.borrow()[0]
    }
    pub fn grad(&self) -> Option<Vec<f32>> {
        self.0.grad.borrow().clone()
    }
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }
    /// Replace the accumulated gradient (used by gradient clipping and data-parallel all-reduce).
    pub fn set_grad(&self, g: Vec<f32>) {
        assert_eq!(g.len(), self.numel(), "set_grad: wrong length");
        *self.0.grad.borrow_mut() = Some(g);
    }
    /// In-place update of a tensor's values (optimizers, weight loading). Not recorded in any
    /// graph, but it bumps [`Tensor::version`]: a graph built *before* the update that saved this
    /// tensor for backward will refuse to backpropagate (`AutogradError::ModifiedInPlace`), instead
    /// of silently computing gradients from the new values. Graphs built after the update (the
    /// next training step's forward) are unaffected.
    ///
    /// `set_grad`/`zero_grad` do not bump the version: gradients are never saved for backward.
    pub fn update_data(&self, f: impl FnOnce(&mut [f32])) {
        f(&mut self.0.data.borrow_mut());
        self.0.version.set(self.0.version.get() + 1);
    }
    /// A new leaf with the same values and no history.
    pub fn detach(&self) -> Tensor {
        Tensor::from_vec(self.to_vec(), self.shape())
    }

    pub(crate) fn accumulate_grad(&self, g: &[f32]) {
        let mut slot = self.0.grad.borrow_mut();
        match slot.as_mut() {
            Some(acc) => {
                for (a, b) in acc.iter_mut().zip(g) {
                    *a += b;
                }
            }
            None => *slot = Some(g.to_vec()),
        }
    }

    /// [`Tensor::accumulate_grad`] for a gradient the caller owns: the first contribution is moved
    /// into the slot instead of copied. Same values.
    pub(crate) fn accumulate_grad_owned(&self, g: Vec<f32>) {
        let mut slot = self.0.grad.borrow_mut();
        match slot.as_mut() {
            Some(acc) => {
                for (a, b) in acc.iter_mut().zip(&g) {
                    *a += b;
                }
            }
            None => *slot = Some(g),
        }
    }

    /// Scatter-add for a `[rows, width]` table (embedding backward): row `rows[i]` of the gradient
    /// receives `g[i·width .. (i+1)·width]`, rows that appear twice receive both.
    ///
    /// Memory: when the table has no gradient yet, the one dense buffer allocated *is* the
    /// gradient (earlier versions built a dense `[V, C]` temporary and then copied it). When a
    /// gradient exists (the tied LM head wrote it first), only the touched rows are updated, with
    /// `O(width + ids)` scratch instead of a dense `[V, C]` temporary.
    ///
    /// Arithmetic: each touched row's contributions are first summed from 0.0 in order of
    /// appearance and then added to the existing gradient once, exactly what the old dense
    /// temporary did, so the values are bit-identical. The only difference: an untouched row used
    /// to have `+0.0` added to it, which turned a stored `-0.0` into `+0.0`; now it is left as is.
    pub(crate) fn accumulate_grad_rows(&self, rows: &[usize], g: &[f32], width: usize) {
        let mut slot = self.0.grad.borrow_mut();
        if width == 0 {
            if slot.is_none() {
                *slot = Some(Vec::new());
            }
            return;
        }
        match slot.as_mut() {
            None => {
                let mut acc = vec![0.0f32; self.numel()];
                for (&r, gr) in rows.iter().zip(g.chunks(width)) {
                    for (d, gv) in acc[r * width..(r + 1) * width].iter_mut().zip(gr) {
                        *d += gv;
                    }
                }
                *slot = Some(acc);
            }
            Some(acc) => {
                // group the occurrences of each row (stable sort: order of appearance is kept)
                let mut order: Vec<usize> = (0..rows.len()).collect();
                order.sort_by_key(|&i| rows[i]);
                let mut sum = vec![0.0f32; width];
                let mut i = 0;
                while i < order.len() {
                    let r = rows[order[i]];
                    sum.fill(0.0);
                    while i < order.len() && rows[order[i]] == r {
                        let gr = &g[order[i] * width..(order[i] + 1) * width];
                        for (s, gv) in sum.iter_mut().zip(gr) {
                            *s += gv;
                        }
                        i += 1;
                    }
                    for (d, s) in acc[r * width..(r + 1) * width].iter_mut().zip(&sum) {
                        *d += s;
                    }
                }
            }
        }
    }

    // ---- backward ---------------------------------------------------------------------------
    /// Backpropagate from a one-element tensor (seed gradient 1.0).
    ///
    /// # Panics
    /// With the message of the [`AutogradError`] that [`Tensor::try_backward`] would return: if
    /// `self` is not a one-element tensor, or a tensor saved for backward was modified in place.
    pub fn backward(&self) {
        self.try_backward().unwrap_or_else(|e| panic!("{e}"));
    }

    /// [`Tensor::backward`] returning an error instead of panicking. On error no gradient has
    /// been changed.
    pub fn try_backward(&self) -> Result<(), AutogradError> {
        if self.numel() != 1 {
            return Err(AutogradError::NotScalar {
                shape: self.shape().to_vec(),
            });
        }
        self.try_backward_with(&[1.0])
    }

    /// Backpropagate with an explicit upstream gradient of the same shape as `self`.
    ///
    /// Gradients accumulate into every tracked tensor's `.grad()` (leaves keep them; intermediate
    /// gradients are freed as soon as their op has consumed them, to bound memory).
    ///
    /// # Panics
    /// As [`Tensor::try_backward_with`] would return an error.
    pub fn backward_with(&self, grad: &[f32]) {
        self.try_backward_with(grad)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// [`Tensor::backward_with`] returning an error instead of panicking: a wrong-length `grad`,
    /// or a tensor saved for backward that was modified in place after its op ran. The whole graph
    /// is validated before any op runs, so on error no gradient has been changed.
    pub fn try_backward_with(&self, grad: &[f32]) -> Result<(), AutogradError> {
        if grad.len() != self.numel() {
            return Err(AutogradError::GradLength {
                expected: self.numel(),
                got: grad.len(),
            });
        }
        if !self.is_tracked() {
            return Ok(());
        }
        let order = self.topo_order();
        for node in &order {
            check_saved_versions(node)?;
        }
        self.accumulate_grad(grad);
        for node in order.iter().rev() {
            let Some(op) = node.0.op.as_ref() else {
                continue;
            };
            let g = match node.0.grad.borrow_mut().take() {
                Some(g) => g,
                None => continue, // no gradient reached this node
            };
            op.backward(node, &g);
        }
        Ok(())
    }

    /// Nodes reachable from `self`, every node after all of its inputs (iterative DFS: GPT graphs are
    /// deep enough to overflow the stack with recursion).
    fn topo_order(&self) -> Vec<Tensor> {
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];
        while let Some((t, expanded)) = stack.pop() {
            if expanded {
                order.push(t);
                continue;
            }
            if !visited.insert(t.0.id) {
                continue;
            }
            stack.push((t.clone(), true));
            if let Some(op) = t.0.op.as_ref() {
                for inp in op.inputs() {
                    if inp.is_tracked() && !visited.contains(&inp.0.id) {
                        stack.push((inp.clone(), false));
                    }
                }
            }
        }
        order
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.0.data.borrow();
        let head: Vec<f32> = d.iter().take(6).copied().collect();
        write!(
            f,
            "Tensor(shape={:?}, tracked={}, data={:?}{})",
            self.0.shape,
            self.is_tracked(),
            head,
            if d.len() > 6 { ", ..." } else { "" }
        )
    }
}

/// Fail if a tensor that `node`'s op saved for backward has been written in place since.
fn check_saved_versions(node: &Tensor) -> Result<(), AutogradError> {
    let Some(op) = node.0.op.as_ref() else {
        return Ok(());
    };
    for ((input, t), &saved) in op.saved().iter().zip(&node.0.saved_versions) {
        let current = t.version();
        if current != saved {
            return Err(AutogradError::ModifiedInPlace {
                op: op.name(),
                input: *input,
                tensor_id: t.id(),
                saved_version: saved,
                current_version: current,
            });
        }
    }
    Ok(())
}

/// The element count of `shape`, or an error if the product overflows `usize`.
pub fn checked_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| ShapeError::Overflow {
            shape: shape.to_vec(),
        })
}

/// The element count of `shape`.
///
/// # Panics
/// If the product overflows `usize`. Every constructor validates its shape first (and the public
/// `try_*` constructors return the overflow as an error), so inside ferrite-core this only fires
/// for a shape an op derived from valid inputs, e.g. a matmul whose output is too large to index.
pub(crate) fn numel(shape: &[usize]) -> usize {
    checked_numel(shape).unwrap_or_else(|e| panic!("{e}"))
}

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
