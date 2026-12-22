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
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    step: u64,
    state: Vec<(Vec<f32>, Vec<f32>)>,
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
                .map(|p| (vec![0.0; p.numel()], vec![0.0; p.numel()]))
                .collect(),
        }
    }

    pub fn step(&mut self, params: &[Tensor], lr: f32) {
        assert_eq!(
            params.len(),
            self.state.len(),
            "AdamW was created for a different parameter list"
        );
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step as i32);
        let bc2 = 1.0 - self.beta2.powi(self.step as i32);
        for (p, (m, v)) in params.iter().zip(self.state.iter_mut()) {
            let Some(g) = p.grad() else { continue };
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

    /// First and second moments for each parameter, in parameter order (for checkpoints).
    pub fn moments(&self) -> &[(Vec<f32>, Vec<f32>)] {
        &self.state
    }

    /// Restore the step counter and moments saved by a checkpoint. Without this, a resumed run
    /// restarts Adam from zero moments and full bias correction: a visible loss spike.
    pub fn restore(&mut self, step: u64, state: Vec<(Vec<f32>, Vec<f32>)>) {
        assert_eq!(
            state.len(),
            self.state.len(),
            "checkpoint has a different parameter count"
        );
        for ((m, v), (om, _)) in state.iter().zip(&self.state) {
            assert!(
                m.len() == om.len() && v.len() == om.len(),
                "checkpoint moment shape mismatch"
            );
        }
        self.step = step;
        self.state = state;
    }
}

/// Scale all gradients so their combined L2 norm is at most `max_norm`. Returns the norm before
/// clipping (worth logging: spikes are the first sign of instability).
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let total: f64 = params
        .iter()
        .filter_map(|p| p.grad())
        .map(|g| g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
        .sum();
    let norm = total.sqrt() as f32;
    if norm > max_norm {
        let s = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad() {
                p.set_grad(g.iter().map(|x| x * s).collect());
            }
        }
    }
    norm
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
