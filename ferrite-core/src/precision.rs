//! The precision of GPU matrix products (milestone M8, mixed precision).
//!
//! Ferrite's mixed precision is a per-op policy with one switch, applied at the GEMM boundary:
//!
//! - **Storage stays f32.** Parameters, activations, gradients, the AdamW moments and every
//!   saved value are f32 tensors, exactly as without mixed precision. Nothing about the graph,
//!   the `Op` records or checkpoints changes.
//! - **Matrix products on a GPU may run in fp16.** With [`MatmulPrecision::F16`], each GPU
//!   `matmul` / `matmul_t` (forward, and the two GEMMs of its backward) converts its two operands
//!   to fp16 (round to nearest even), multiplies them on the tensor cores with f32 accumulation
//!   (`cublasGemmEx`, `CUBLAS_COMPUTE_32F`) and writes an f32 result. That covers every Linear
//!   layer, the attention scores `Q·Kᵀ` and `P·V`, and the LM head.
//! - **Everything else stays f32**: softmax, LayerNorm / RMSNorm, RoPE, the activations, the
//!   cross-entropy and all reductions (they accumulate in f32 or f64 as before). These are
//!   memory-bound and gain little from fp16, and they are where fp16 range and precision hurt.
//! - **CPU matmuls ignore the setting** (always f32): there are no fp16 CPU kernels.
//!
//! Gradients flowing into an fp16 GEMM are rounded to fp16 like any operand, so small ones
//! (below 2⁻²⁴ ≈ 6e-8) flush to zero and large ones (above 65,504) overflow to infinity. Training
//! with `F16` therefore needs dynamic loss scaling (ferrite-nn's `LossScaler`): the T4 (sm_75)
//! has no bf16 tensor cores, so bf16's wider range is not an option there.
//!
//! The setting is per thread (tensors are single-threaded), read when each GEMM runs, forward
//! and backward. Set it once around a whole training step or run ([`with_matmul_precision`]);
//! the default is [`MatmulPrecision::F32`], which is bit-identical to builds before M8.

use std::cell::Cell;

/// The arithmetic of GPU matrix products (see the [module docs](self)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatmulPrecision {
    /// f32 operands, f32 accumulation (`cublasSgemm`): the reference arithmetic. The default.
    #[default]
    F32,
    /// fp16 operands, f32 accumulation, f32 result (`cublasGemmEx` on tensor cores).
    F16,
}

impl std::fmt::Display for MatmulPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MatmulPrecision::F32 => "fp32",
            MatmulPrecision::F16 => "fp16",
        })
    }
}

thread_local! {
    static MATMUL: Cell<MatmulPrecision> = const { Cell::new(MatmulPrecision::F32) };
}

/// This thread's GPU matmul precision.
pub fn matmul_precision() -> MatmulPrecision {
    MATMUL.with(Cell::get)
}

/// Set this thread's GPU matmul precision; returns the previous setting.
pub fn set_matmul_precision(p: MatmulPrecision) -> MatmulPrecision {
    MATMUL.with(|c| c.replace(p))
}

/// Run `f` with this thread's GPU matmul precision set to `p`, then restore the previous setting
/// (also if `f` panics).
pub fn with_matmul_precision<R>(p: MatmulPrecision, f: impl FnOnce() -> R) -> R {
    struct Restore(MatmulPrecision);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_matmul_precision(self.0);
        }
    }
    let _restore = Restore(set_matmul_precision(p));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_set_and_restore() {
        assert_eq!(matmul_precision(), MatmulPrecision::F32);
        let r = with_matmul_precision(MatmulPrecision::F16, || {
            assert_eq!(matmul_precision(), MatmulPrecision::F16);
            7
        });
        assert_eq!(r, 7);
        assert_eq!(matmul_precision(), MatmulPrecision::F32);
        let caught = std::panic::catch_unwind(|| {
            with_matmul_precision(MatmulPrecision::F16, || -> u8 { panic!("inside") })
        });
        assert!(caught.is_err());
        assert_eq!(
            matmul_precision(),
            MatmulPrecision::F32,
            "restored on panic"
        );
        assert_eq!(
            set_matmul_precision(MatmulPrecision::F16),
            MatmulPrecision::F32
        );
        assert_eq!(
            set_matmul_precision(MatmulPrecision::F32),
            MatmulPrecision::F16
        );
        // per thread: another thread starts at the default
        set_matmul_precision(MatmulPrecision::F16);
        let other = std::thread::spawn(matmul_precision).join().unwrap();
        assert_eq!(other, MatmulPrecision::F32);
        set_matmul_precision(MatmulPrecision::F32);
        assert_eq!(MatmulPrecision::F16.to_string(), "fp16");
    }
}
