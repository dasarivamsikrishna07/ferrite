//! Measure matmul GFLOP/s for the shapes the char model uses (forward and both gradients).
//!   cargo run -p ferrite-core --release --example bench_matmul
//!
//! The last row repeats one shape with half of the activations exactly zero (what a ReLU-style
//! input looks like), the case where a zero-skip in the weight gradient would matter most.
use std::time::Instant;

use ferrite_core::Tensor;

fn bench(label: &str, a: &Tensor, w: &Tensor, m: usize, k: usize, n: usize) {
    let reps = 10;
    let t0 = Instant::now();
    for _ in 0..reps {
        let y = a.matmul(w);
        y.sum().backward();
        a.zero_grad();
        w.zero_grad();
    }
    let secs = t0.elapsed().as_secs_f64() / reps as f64;
    let flops = 3.0 * 2.0 * (m * k * n) as f64; // forward + two gradient matmuls
    println!(
        "[{m}x{k}] @ [{k}x{n}]{label}  fwd+bwd {:.2} ms  {:.1} GFLOP/s",
        secs * 1e3,
        flops / secs / 1e9
    );
}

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
        bench("", &a, &w, m, k, n);
    }
    let (m, k, n) = (2048, 512, 128);
    let relu: Vec<f32> = Tensor::randn(&[m, k], 1.0, 1)
        .to_vec()
        .into_iter()
        .map(|x| x.max(0.0))
        .collect();
    let a = Tensor::from_vec(relu, &[m, k]).requires_grad();
    let w = Tensor::randn(&[k, n], 1.0, 2).requires_grad();
    bench(" 50% zeros", &a, &w, m, k, n);
}
