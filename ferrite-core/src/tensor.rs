//! The tensor node and the reverse-mode engine.

use std::cell::{Cell, Ref, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    pub(crate) requires_grad: bool,
    pub(crate) op: Option<Op>,
}

/// A contiguous, row-major f32 tensor that can take part in automatic differentiation.
///
/// Cloning a `Tensor` is cheap: it clones the handle, not the data.
#[derive(Clone)]
pub struct Tensor(pub(crate) Rc<Inner>);

impl Tensor {
    // ---- construction -------------------------------------------------------------------------
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Tensor {
        assert_eq!(
            data.len(),
            numel(shape),
            "data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Tensor::make(data, shape.to_vec(), false, None)
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor::from_vec(vec![0.0; numel(shape)], shape)
    }

    pub fn ones(shape: &[usize]) -> Tensor {
        Tensor::from_vec(vec![1.0; numel(shape)], shape)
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

    pub(crate) fn make(
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
        op: Option<Op>,
    ) -> Tensor {
        Tensor(Rc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            data: RefCell::new(data),
            grad: RefCell::new(None),
            requires_grad,
            op,
        }))
    }

    /// Output of an op: records `op` only when gradients are on and some input needs a gradient.
    pub(crate) fn from_op(data: Vec<f32>, shape: Vec<usize>, op: Op) -> Tensor {
        let track = is_grad_enabled() && op.inputs().iter().any(|t| t.0.requires_grad);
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
    pub fn is_tracked(&self) -> bool {
        self.0.requires_grad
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
    /// In-place update of a leaf's values (optimizers). Not recorded in any graph.
    pub fn update_data(&self, f: impl FnOnce(&mut [f32])) {
        f(&mut self.0.data.borrow_mut());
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

    // ---- backward ---------------------------------------------------------------------------
    /// Backpropagate from a one-element tensor (seed gradient 1.0).
    pub fn backward(&self) {
        assert_eq!(
            self.numel(),
            1,
            "backward() without an explicit gradient needs a scalar, got {:?}",
            self.shape()
        );
        self.backward_with(&[1.0]);
    }

    /// Backpropagate with an explicit upstream gradient of the same shape as `self`.
    ///
    /// Gradients accumulate into every tracked tensor's `.grad()` (leaves keep them; intermediate
    /// gradients are freed as soon as their op has consumed them, to bound memory).
    pub fn backward_with(&self, grad: &[f32]) {
        assert_eq!(grad.len(), self.numel());
        if !self.0.requires_grad {
            return;
        }
        self.accumulate_grad(grad);
        for node in self.topo_order().iter().rev() {
            let Some(op) = node.0.op.as_ref() else {
                continue;
            };
            let g = match node.0.grad.borrow_mut().take() {
                Some(g) => g,
                None => continue, // no gradient reached this node
            };
            op.backward(node, &g);
        }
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
                    if inp.0.requires_grad && !visited.contains(&inp.0.id) {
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
            self.0.requires_grad,
            head,
            if d.len() > 6 { ", ..." } else { "" }
        )
    }
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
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
