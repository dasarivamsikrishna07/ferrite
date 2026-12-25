//! AdamW, global-norm gradient clipping and a warmup + cosine learning-rate schedule.

use ferrite_core::{AdamWHyper, Device, Tensor, grad_squared_norms};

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
///
/// # Parameters on a GPU
///
/// A parameter on a GPU (`ferrite-core`'s `cuda` feature) keeps its moments on the same GPU and
/// is updated there by one fused kernel ([`Tensor::adamw_update`]), bit-identical to the CPU
/// arithmetic: no gradient, weight or moment crosses PCIe during a step. Its moments are
/// allocated on the device at its first update (not when the optimizer is created), from the
/// restored values if [`AdamW::restore`] was called, else zeros; if a parameter later moves to
/// another device, its moments follow it at its next update. [`AdamW::moments`] copies device
/// moments to the host (for checkpoints). The schedule, the per-parameter update counts and
/// the bias corrections are host values either way, so the trajectory is the same on both
/// devices up to the forward/backward rounding.
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step: u64,
    state: Vec<Moments>,
    /// Element count of each parameter (moments may be unallocated, so not their lengths).
    numels: Vec<usize>,
    /// Updates applied to each parameter: the `t` of its bias correction.
    param_steps: Vec<u64>,
}

/// One parameter's AdamW moments: host vectors (empty = not allocated yet, i.e. zeros), or
/// tensors on the parameter's GPU.
enum Moments {
    Host(Vec<f32>, Vec<f32>),
    Device(Tensor, Tensor),
}

impl Moments {
    /// Host copies (a device-to-host copy for device moments).
    fn to_host(&self) -> (Vec<f32>, Vec<f32>) {
        match self {
            Moments::Host(m, v) => (m.clone(), v.clone()),
            Moments::Device(m, v) => (m.to_vec(), v.to_vec()),
        }
    }

    /// The moments as tensors on `device` with `n` elements each, moving or allocating them
    /// there first if needed.
    fn on_device(&mut self, device: Device, n: usize) -> (&Tensor, &Tensor) {
        let placed = match self {
            Moments::Device(m, _) if m.device() == device => None,
            Moments::Device(m, v) => Some((m.to(device), v.to(device))),
            Moments::Host(m, v) => {
                let host = |x: &mut Vec<f32>| {
                    let x = std::mem::take(x);
                    let x = if x.len() == n { x } else { vec![0.0; n] };
                    Tensor::from_vec(x, &[n]).to(device)
                };
                Some((host(m), host(v)))
            }
        };
        if let Some((m, v)) = placed {
            *self = Moments::Device(m, v);
        }
        match self {
            Moments::Device(m, v) => (&*m, &*v),
            Moments::Host(..) => unreachable!("moments were placed on the device above"),
        }
    }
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
                    // a parameter on a GPU gets its moments there at its first update
                    let n = if p.is_tracked() && !p.device().is_cuda() {
                        p.numel()
                    } else {
                        0
                    };
                    Moments::Host(vec![0.0; n], vec![0.0; n])
                })
                .collect(),
            numels: params.iter().map(Tensor::numel).collect(),
            param_steps: vec![0; params.len()],
        }
    }

    /// One update of every tracked parameter that has a gradient, on the parameter's device.
    ///
    /// # Panics
    /// If `params` is not the list the optimizer was created for (a different length), or a GPU
    /// update fails (a CUDA error, as for any GPU op).
    pub fn step(&mut self, params: &[Tensor], lr: f32) {
        assert_eq!(
            params.len(),
            self.state.len(),
            "AdamW was created for a different parameter list"
        );
        self.step += 1;
        let state = self.state.iter_mut().zip(&mut self.param_steps);
        for (p, (moments, t)) in params.iter().zip(state) {
            if !p.is_tracked() {
                continue; // frozen: weights, moments and t untouched
            }
            if p.device().is_cuda() {
                if !p.has_grad() {
                    continue;
                }
                *t += 1;
                let h = AdamWHyper {
                    lr,
                    beta1: self.beta1,
                    beta2: self.beta2,
                    eps: self.eps,
                    weight_decay: if p.ndim() >= 2 {
                        self.weight_decay
                    } else {
                        0.0
                    },
                    bc1: 1.0 - self.beta1.powi(*t as i32),
                    bc2: 1.0 - self.beta2.powi(*t as i32),
                };
                let (m, v) = moments.on_device(p.device(), p.numel());
                p.adamw_update(m, v, &h);
                continue;
            }
            let Some(g) = p.grad() else { continue };
            // the parameter moved back to the CPU since its last update: so do its moments
            let back = match &*moments {
                Moments::Device(dm, dv) => Some(Moments::Host(dm.to_vec(), dv.to_vec())),
                Moments::Host(..) => None,
            };
            if let Some(h) = back {
                *moments = h;
            }
            let Moments::Host(m, v) = moments else {
                unreachable!("moments were moved to the host above")
            };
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

    /// First and second moments for each parameter, in parameter order (for checkpoints), as
    /// host copies: moments on a GPU are copied back. The entry of a parameter that has never
    /// been updated (frozen since the optimizer was created, or on a GPU and not stepped yet) is
    /// empty (no memory is allocated for it); treat it as zeros.
    ///
    /// # Panics
    /// If copying device moments back fails.
    pub fn moments(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.state.iter().map(Moments::to_host).collect()
    }

    /// How many parameters the optimizer tracks (the length of [`AdamW::moments`], without
    /// copying anything).
    pub fn num_params(&self) -> usize {
        self.state.len()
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
    /// restarts Adam from zero moments and full bias correction: a visible loss spike. The
    /// moments are held on the host until each parameter's next update, which puts them on the
    /// parameter's device (so a checkpoint resumes on either device).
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
        self.state = state
            .into_iter()
            .map(|(m, v)| Moments::Host(m, v))
            .collect();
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

/// Whether any parameter is on a GPU: then the norms are computed where the gradients are
/// ([`grad_squared_norms`]), with one copy back per device instead of every gradient.
fn any_on_gpu(params: &[Tensor]) -> bool {
    params.iter().any(|p| p.device().is_cuda())
}

/// `Σ g²` (f64) of each live gradient, `None` for frozen or gradient-less parameters: the
/// device path of the norm. The total is summed on the host in parameter order, as on the CPU.
fn live_squared_norms(params: &[Tensor]) -> Vec<Option<f64>> {
    let live: Vec<&Tensor> = params.iter().filter(|p| p.is_tracked()).collect();
    let mut sums = grad_squared_norms(&live).into_iter();
    params
        .iter()
        .map(|p| {
            if p.is_tracked() {
                sums.next().flatten()
            } else {
                None
            }
        })
        .collect()
}

/// The global norm and the non-finite parameters from per-parameter sums of squares (a
/// parameter's sum is non-finite exactly when its gradient holds a NaN or an infinity: finite
/// f32 squares cannot overflow an f64 sum).
fn norm_from_squares(sq: &[Option<f64>]) -> (f32, Vec<usize>) {
    let total: f64 = sq.iter().flatten().sum();
    let bad = sq
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_some_and(|s| !s.is_finite()))
        .map(|(i, _)| i)
        .collect();
    (total.sqrt() as f32, bad)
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
        if any_on_gpu(params) {
            let (norm, bad) = norm_from_squares(&live_squared_norms(params));
            if !bad.is_empty() {
                return Err(NonFiniteGrad { norm, params: bad });
            }
            self.step(params, lr);
            return Ok(());
        }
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
///
/// With parameters on a GPU, the per-parameter sums of squares are computed on the device and
/// read back together (one synchronisation, one f64 per parameter), the total and the scale are
/// computed on the host as above, and the gradients are rescaled in place on the device. No
/// gradient is copied. The device sums are tree reductions, so the norm can differ from the
/// CPU's serial sum in the last bits.
///
/// # Panics
/// If computing the norm on a GPU fails (a CUDA error).
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> Result<f32, NonFiniteGrad> {
    if any_on_gpu(params) {
        return clip_on_device(params, max_norm);
    }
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

/// [`clip_grad_norm`] when some parameter is on a GPU: the same decisions from device-computed
/// sums of squares.
fn clip_on_device(params: &[Tensor], max_norm: f32) -> Result<f32, NonFiniteGrad> {
    let sq = live_squared_norms(params);
    let (norm, mut bad) = norm_from_squares(&sq);
    if !norm.is_finite() {
        if bad.is_empty() {
            // every value is finite but the norm overflowed f32: report every parameter
            bad = (0..params.len()).filter(|&i| sq[i].is_some()).collect();
        }
        return Err(NonFiniteGrad { norm, params: bad });
    }
    if norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for (p, q) in params.iter().zip(&sq) {
            if q.is_some() {
                p.scale_grad(s);
            }
        }
    }
    Ok(norm)
}

/// [`clip_grad_norm`] for gradients of a loss that was multiplied by `loss_scale` (dynamic loss
/// scaling, see [`crate::amp`]): unscale, then clip, in one pass over the gradients.
///
/// The norm of the *scaled* gradients is computed exactly as [`clip_grad_norm`] computes it
/// (on the device for GPU parameters); the true norm is that divided by `loss_scale`. If it is
/// not finite (a gradient holds a NaN or an infinity: with fp16 GEMMs, usually an fp16 overflow
/// caused by too large a scale) the gradients are **left untouched** and [`NonFiniteGrad`] is
/// returned, so the caller skips the step and lowers the scale. Otherwise every gradient is
/// multiplied once by `(1 / loss_scale) · c`, where `c = max_norm / (norm + 1e-6)` if the true
/// norm exceeds `max_norm` and 1 otherwise: the same as unscaling first and then calling
/// [`clip_grad_norm`], up to f32 rounding. Returns the true (unscaled) norm before clipping.
///
/// With `loss_scale == 1` this is [`clip_grad_norm`], bit for bit.
///
/// # Panics
/// If `loss_scale` is not a positive finite number, or computing the norm on a GPU fails.
pub fn clip_grad_norm_scaled(
    params: &[Tensor],
    max_norm: f32,
    loss_scale: f32,
) -> Result<f32, NonFiniteGrad> {
    assert!(
        loss_scale.is_finite() && loss_scale > 0.0,
        "clip_grad_norm_scaled: loss scale {loss_scale} must be positive and finite"
    );
    if loss_scale == 1.0 {
        return clip_grad_norm(params, max_norm);
    }
    // per-parameter sums of squares of the scaled gradients (device or host, as clip_grad_norm)
    let sq: Vec<Option<f64>> = if any_on_gpu(params) {
        live_squared_norms(params)
    } else {
        params
            .iter()
            .map(|p| live_grad(p).map(|g| g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()))
            .collect()
    };
    let (scaled, mut bad) = norm_from_squares(&sq);
    let norm = scaled / loss_scale;
    if !scaled.is_finite() {
        if bad.is_empty() {
            // every value is finite but the scaled norm overflowed f32: report every parameter
            bad = (0..params.len()).filter(|&i| sq[i].is_some()).collect();
        }
        return Err(NonFiniteGrad { norm, params: bad });
    }
    let clip = if norm > max_norm {
        max_norm / (norm + 1e-6)
    } else {
        1.0
    };
    let factor = clip / loss_scale;
    for (p, q) in params.iter().zip(&sq) {
        if q.is_some() {
            p.scale_grad(factor);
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
