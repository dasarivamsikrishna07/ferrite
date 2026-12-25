//! The CUDA C++ source of Ferrite's kernels and their launch geometry. Device-independent: this
//! module builds without the `cuda` feature, so the kernel names and grid arithmetic are unit-tested
//! on any machine.

/// The kernel source (`src/kernels.cu`, then the autograd kernels of `src/ops.cu`), compiled at
/// run time by NVRTC for the GPU that is present.
pub const SOURCE: &str = concat!(include_str!("kernels.cu"), include_str!("ops.cu"));

/// Every `extern "C"` kernel in [`SOURCE`], in the order they are loaded.
pub const KERNEL_NAMES: [&str; 8] = [
    "ferrite_add",
    "ferrite_mul",
    "ferrite_scale",
    "ferrite_gelu",
    "ferrite_silu",
    "ferrite_softmax_rows",
    "ferrite_layernorm_rows",
    "ferrite_embedding",
];

/// The `extern "C"` kernels of `ops.cu` (M7 steps 2 and 3: what ferrite-core's device tensors and
/// ferrite-nn's device optimizer need; M8: the fp16 conversions), in the order `ops.rs` indexes
/// them.
pub const OP_KERNEL_NAMES: [&str; 32] = [
    "ferrite_binary",
    "ferrite_reduce_bcast",
    "ferrite_unary",
    "ferrite_unary_bwd",
    "ferrite_add_inplace",
    "ferrite_fill_div",
    "ferrite_sum_partial",
    "ferrite_sum_finish",
    "ferrite_sum_dim",
    "ferrite_sum_dim_bwd",
    "ferrite_permute",
    "ferrite_slice_copy",
    "ferrite_repeat_interleave",
    "ferrite_repeat_interleave_bwd",
    "ferrite_softmax_fwd",
    "ferrite_softmax_bwd",
    "ferrite_layernorm_bwd_dx",
    "ferrite_layernorm_bwd_dwdb",
    "ferrite_rmsnorm_fwd",
    "ferrite_rmsnorm_bwd_dx",
    "ferrite_rmsnorm_bwd_dw",
    "ferrite_rope",
    "ferrite_embedding_bwd",
    "ferrite_ce_fwd",
    "ferrite_ce_bwd",
    "ferrite_adamw",
    "ferrite_sumsq_partial",
    "ferrite_sum_finish_f64",
    "ferrite_scale_inplace",
    "ferrite_max_dim",
    "ferrite_to_f16",
    "ferrite_f16_to_f32",
];

/// Threads per block for elementwise kernels.
pub const ELEMENTWISE_BLOCK: u32 = 256;

/// Upper bound on elementwise grid size; kernels grid-stride beyond it. 40 SMs on a T4 × 16
/// resident blocks of 256 threads would be 640 blocks for full occupancy; 65,535 keeps launches of
/// huge tensors cheap while saturating any current GPU.
pub const MAX_ELEMENTWISE_GRID: u32 = 65_535;

/// Grid size (blocks) for an elementwise kernel over `n` elements; at least 1.
pub fn elementwise_grid(n: usize) -> u32 {
    let blocks = n.div_ceil(ELEMENTWISE_BLOCK as usize).max(1);
    blocks.min(MAX_ELEMENTWISE_GRID as usize) as u32
}

/// Threads per block for a one-block-per-row kernel (softmax, layernorm) over rows of `cols`
/// floats: a multiple of 32 between 32 and 1024, about one thread per element for short rows.
pub fn row_block(cols: usize) -> u32 {
    (cols.next_multiple_of(32)).clamp(32, 1024) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_name_is_defined_in_the_source() {
        for name in KERNEL_NAMES.iter().chain(&OP_KERNEL_NAMES) {
            assert!(
                SOURCE.contains(&format!("extern \"C\" __global__ void {name}(")),
                "{name} missing from kernels.cu"
            );
        }
    }

    #[test]
    fn launch_geometry() {
        assert_eq!(elementwise_grid(0), 1);
        assert_eq!(elementwise_grid(1), 1);
        assert_eq!(elementwise_grid(256), 1);
        assert_eq!(elementwise_grid(257), 2);
        assert_eq!(elementwise_grid(usize::MAX / 2), MAX_ELEMENTWISE_GRID);
        assert_eq!(row_block(1), 32);
        assert_eq!(row_block(33), 64);
        assert_eq!(row_block(768), 768);
        assert_eq!(row_block(50_304), 1024);
        for c in [1, 31, 32, 100, 1023, 5000] {
            assert_eq!(row_block(c) % 32, 0);
        }
    }
}
