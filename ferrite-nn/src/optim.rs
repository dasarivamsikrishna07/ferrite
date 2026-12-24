//! AdamW, global-norm gradient clipping and a warmup + cosine learning-rate schedule.

use ferrite_core::Tensor;

/// AdamW (Loshchilov & Hutter, 2019): Adam with weight decay applied directly to the weights
/// ("decoupled") instead of through the gradient.
///
///   m ← β1·m + (1−β1)·g          v ← β2·v + (1−β2)·g²
///   m̂ = m / (1−β1ᵗ)               v̂ = v / (1−β2ᵗ)            (bias correction)
///   w ← w − lr·( m̂ / (√v̂ + ε) + λ·w )
///
/// Weight decay is applied only to matrices (ndim ≥ 2): decaying biases and LayerNorm gains
/// towards zero hurts and is not what GPT-2 / nanoGPT do.
///
/// # Frozen and gradient-less parameters
///
/// A parameter is updated only if it is tracked (not frozen, see [`crate::module`]) **and** has a
/// gradient. Otherwise its weights, both moments and its own update count `t` are left exactly as
/// they were. The bias correction uses each parameter's own `t` (like PyTorch's per-parameter
/// `state["step"]`), so a parameter unfrozen after N steps starts with the bias correction of its
/// first update, not of step N + 1. When every parameter is updated every step (ordinary
/// training) every `t` equals [`AdamW::steps_taken`] and the arithmetic is exactly what it always
/// was.
///
/// Moments are allocated lazily: a parameter frozen when the optimizer is created gets no moment
/// memory until its first update (its entry in [`AdamW::moments`] is empty until then).
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step: u64,
    state: Vec<(Vec<f32>, Vec<f32>)>,
    /// Element count of each parameter (moments may be unallocated, so not their lengths).
    numels: Vec<usize>,
    /// Updates applied to each parameter: the `t` of its bias correction.
    param_steps: Vec<u64>,
}

impl AdamW {
    pub fn new(params: &[Tensor], weight_decay: f32) -> AdamW {
        AdamW {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay,
            step: 0,
            state: params
                .iter()
                .map(|p| {
                    let n = if p.is_tracked() { p.numel() } else { 0 };
                    (vec![0.0; n], vec![0.0; n])
                })
                .collect(),
            numels: params.iter().map(Tensor::numel).collect(),
            param_steps: vec![0; params.len()],
        }
    }

    pub fn step(&mut self, params: &[Tensor], lr: f32) {
        assert_eq!(
            params.len(),
            self.state.len(),
            "AdamW was created for a different parameter list"
        );
        self.step += 1;
        let state = self.state.iter_mut().zip(&mut self.param_steps);
        for (p, ((m, v), t)) in params.iter().zip(state) {
            if !p.is_tracked() {
                continue; // frozen: weights, moments and t untouched
            }
            let Some(g) = p.grad() else { continue };
            if m.len() != g.len() {
                // first update of a parameter that was frozen when the optimizer was created
                *m = vec![0.0; g.len()];
                *v = vec![0.0; g.len()];
            }
            *t += 1;
            let bc1 = 1.0 - self.beta1.powi(*t as i32);
            let bc2 = 1.0 - self.beta2.powi(*t as i32);
            let wd = if p.ndim() >= 2 {
                self.weight_decay
            } else {
                0.0
            };
            let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
            p.update_data(|w| {
                for i in 0..w.len() {
                    m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                    v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                    let mhat = m[i] / bc1;
                    let vhat = v[i] / bc2;
                    w[i] -= lr * (mhat / (vhat.sqrt() + eps) + wd * w[i]);
                }
            });
        }
    }

    pub fn steps_taken(&self) -> u64 {
        self.step
    }

    /// First and second moments for each parameter, in parameter order (for checkpoints). The
    /// entry of a parameter that has been frozen since the optimizer was created and never updated
    /// is empty (no memory is allocated for it); treat it as zeros.
    pub fn moments(&self) -> &[(Vec<f32>, Vec<f32>)] {
        &self.state
    }

    /// How many updates each parameter has received (its bias-correction `t`), in parameter
    /// order. All equal to [`AdamW::steps_taken`] unless some parameter was frozen or had no
    /// gradient on some step.
    pub fn param_steps(&self) -> &[u64] {
        &self.param_steps
    }

    /// Restore per-parameter update counts saved with [`AdamW::param_steps`] (call after
    /// [`AdamW::restore`], which sets every count to the global step).
    ///
    /// # Panics
    /// If `steps` has a different length than the parameter list.
    pub fn restore_param_steps(&mut self, steps: Vec<u64>) {
        assert_eq!(
            steps.len(),
            self.param_steps.len(),
            "checkpoint has a different parameter count"
        );
        self.param_steps = steps;
    }

    /// Restore the step counter and moments saved by a checkpoint. Without this, a resumed run
    /// restarts Adam from zero moments and full bias correction: a visible loss spike.
    pub fn restore(&mut self, step: u64, state: Vec<(Vec<f32>, Vec<f32>)>) {
        assert_eq!(
            state.len(),
            self.state.len(),
            "checkpoint has a different parameter count"
        );
        for ((m, v), &n) in state.iter().zip(&self.numels) {
            assert!(
                m.len() == n && v.len() == n,
                "checkpoint moment shape mismatch"
            );
        }
        self.step = step;
        self.state = state;
        self.param_steps = vec![step; self.numels.len()];
    }
}

/// The gradients hold a NaN or an infinity, so no optimizer step should be taken with them.
///
/// Returned by [`clip_grad_norm`] and [`AdamW::step_checked`]. In both cases nothing was
/// modified: not the gradients, not the weights, not the AdamW moments or step counter.
#[derive(Clone, Debug, PartialEq)]
pub struct NonFiniteGrad {
    /// The global L2 norm as computed (NaN or +inf).
    pub norm: f32,
    /// Indices (into the `params` slice) of the parameters whose gradient is not finite.
    pub params: Vec<usize>,
}

impl std::fmt::Display for NonFiniteGrad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "non-finite gradient (global norm {}) in parameter(s) {:?}",
            self.norm, self.params
        )
    }
}

impl std::error::Error for NonFiniteGrad {}

/// The gradient of `p` if it will be used: frozen parameters' (stale) gradients are ignored.
fn live_grad(p: &Tensor) -> Option<Vec<f32>> {
    if p.is_tracked() { p.grad() } else { None }
}

/// The L2 norm of all gradients together, accumulated in f64 (frozen parameters excluded).
fn global_norm(params: &[Tensor]) -> f32 {
    let total: f64 = params
        .iter()
        .filter_map(live_grad)
        .map(|g| g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
        .sum();
    total.sqrt() as f32
}

/// Parameters (by index) whose gradient contains a NaN or an infinity.
fn non_finite_params(params: &[Tensor]) -> Vec<usize> {
    params
        .iter()
        .enumerate()
        .filter(|(_, p)| live_grad(p).is_some_and(|g| g.iter().any(|x| !x.is_finite())))
        .map(|(i, _)| i)
        .collect()
}

impl AdamW {
    /// [`AdamW::step`], but only if every gradient is finite. Otherwise returns
    /// [`NonFiniteGrad`] and leaves the weights, both moments and the step counter (so the bias
    /// correction) exactly as they were: the step is skipped, not half-applied.
    ///
    /// The check is one extra pass over the gradients. Prefer checking the result of
    /// [`clip_grad_norm`] (which already computes the norm) and calling [`AdamW::step`]; use
    /// this when there is no clipping.
    pub fn step_checked(&mut self, params: &[Tensor], lr: f32) -> Result<(), NonFiniteGrad> {
        let bad = non_finite_params(params);
        if !bad.is_empty() {
            return Err(NonFiniteGrad {
                norm: global_norm(params),
                params: bad,
            });
        }
        self.step(params, lr);
        Ok(())
    }
}

/// Scale all gradients so their combined L2 norm is at most `max_norm`. Returns the norm before
/// clipping (worth logging: spikes are the first sign of instability).
///
/// If the norm is not finite (any gradient holds a NaN or an infinity, or the sum of squares
/// overflows f32) the gradients are **left untouched** and [`NonFiniteGrad`] is returned: the
/// caller must then skip the optimizer step (typically: log it, `zero_grad`, carry on with the
/// next batch). Scaling by NaN or 0 would hide the problem, and stepping would write NaN into the
/// weights and AdamW moments permanently. This is also the hook dynamic loss scaling needs.
///
/// For finite gradients the arithmetic is exactly what it has always been (bit-identical).
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> Result<f32, NonFiniteGrad> {
    let norm = global_norm(params);
    if !norm.is_finite() {
        let mut bad = non_finite_params(params);
        if bad.is_empty() {
            // every value is finite but the norm overflowed f32: report every parameter
            bad = (0..params.len())
                .filter(|&i| live_grad(&params[i]).is_some())
                .collect();
        }
        return Err(NonFiniteGrad { norm, params: bad });
    }
    if norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = live_grad(p) {
                p.set_grad(g.iter().map(|x| x * s).collect());
            }
        }
    }
    Ok(norm)
}

/// Linear warmup to `max_lr`, then cosine decay to `min_lr` at `total_steps`.
pub fn cosine_lr(step: u64, warmup: u64, total_steps: u64, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * (step + 1) as f32 / warmup as f32;
    }
    if step >= total_steps {
        return min_lr;
    }
    let progress = (step - warmup) as f32 / (total_steps - warmup).max(1) as f32;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}
