//! Measure matmul GFLOP/s for the shapes the char model uses (forward and both gradients).
//!   cargo run -p ferrite-core --release --example bench_matmul
use std::time::Instant;

use ferrite_core::Tensor;

fn main() {
    let threads = rayon::current_num_threads();
    println!("rayon threads: {threads}");
    for &(m, k, n) in &[
        (2048, 128, 384),
        (2048, 128, 512),
        (2048, 512, 128),
        (2048, 128, 108),
    ] {
        let a = Tensor::randn(&[m, k], 1.0, 1).requires_grad();
        let w = Tensor::randn(&[k, n], 1.0, 2).requires_grad();
        let reps = 10;
        let t0 = Instant::now();
        for _ in 0..reps {
            let y = a.matmul(&w);
            y.sum().backward();
            a.zero_grad();
            w.zero_grad();
        }
        let secs = t0.elapsed().as_secs_f64() / reps as f64;
        let flops = 3.0 * 2.0 * (m * k * n) as f64; // forward + two gradient matmuls
        println!(
            "[{m}x{k}] @ [{k}x{n}]  fwd+bwd {:.2} ms  {:.1} GFLOP/s",
            secs * 1e3,
            flops / secs / 1e9
        );
    }
}
