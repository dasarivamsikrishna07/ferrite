//! f32 (`cublasSgemm`) vs fp16-operand, f32-accumulate (`cublasGemmEx`, tensor cores) GEMMs on
//! the shapes of one ~100M Llama-style training step (12 layers, width 768, 12 heads / 4 kv
//! heads, SwiGLU hidden 2048, vocab 16,384, batch 8 × 512 tokens), plus the f32 → fp16
//! conversion kernel. Needs a GPU:
//!
//! ```text
//! cargo run -p ferrite-cuda --release --features cuda --example bench_gemm_f16
//! ```
//!
//! Timing: CUDA events, 5 warm-up launches, then 5 rounds of 20 launches; best and median per
//! launch. The fp16 time is the GEMM alone (operands already converted); the conversion is timed
//! separately (GB/s counts 4 bytes read + 2 written per element). The error column is the
//! largest absolute difference from the f32 GEMM divided by `K`, an upper bound on `Σ|a||b|`
//! (the inputs are in [-1, 1)).

use ferrite_cuda::gemm::RowMajorGemm;
use ferrite_cuda::{Blas, Context, DeviceBuffer, Event, F16, Kernels, Result, Stream};

const WARMUP: usize = 5;
const ROUNDS: usize = 5;
const ITERS: usize = 20;

fn time_gpu(
    ctx: &std::rc::Rc<Context>,
    s: &Stream,
    mut f: impl FnMut() -> Result<()>,
) -> Result<(f64, f64)> {
    for _ in 0..WARMUP {
        f()?;
    }
    s.synchronize()?;
    let (t0, t1) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut per = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        t0.record(s)?;
        for _ in 0..ITERS {
            f()?;
        }
        t1.record(s)?;
        per.push(Event::elapsed_ms(&t0, &t1)? as f64 / ITERS as f64);
    }
    per.sort_by(f64::total_cmp);
    Ok((per[0], per[ROUNDS / 2]))
}

/// Deterministic pseudo-random values in [-1, 1).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn gemm(
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    b_batched: bool,
) -> RowMajorGemm {
    RowMajorGemm {
        batch,
        m,
        n,
        k,
        trans_b,
        b_batched,
    }
}

fn main() -> Result<()> {
    let ctx = Context::new(0)?;
    let s = Stream::new(&ctx)?;
    let blas = Blas::new(&s)?;
    let k = Kernels::new(&ctx)?;
    println!(
        "device: {} (cc {:?}, {} SMs); cuBLAS {}",
        ctx.name(),
        ctx.compute_capability(),
        ctx.multiprocessors(),
        blas.version()?
    );
    let rows = 8 * 512;
    let cases = [
        (
            "q proj [4096,768]x[768,768]",
            gemm(1, rows, 768, 768, false, false),
        ),
        (
            "kv proj [4096,768]x[768,512]",
            gemm(1, rows, 512, 768, false, false),
        ),
        (
            "gate/up [4096,768]x[768,2048]",
            gemm(1, rows, 2048, 768, false, false),
        ),
        (
            "down [4096,2048]x[2048,768]",
            gemm(1, rows, 768, 2048, false, false),
        ),
        (
            "lm head [4096,768]x[16384,768]^T",
            gemm(1, rows, 16384, 768, true, false),
        ),
        (
            "scores 96x[512,64]x[512,64]^T",
            gemm(96, 512, 512, 64, true, true),
        ),
        (
            "p.v 96x[512,512]x[512,64]",
            gemm(96, 512, 64, 512, false, true),
        ),
        ("square 4096^3", gemm(1, 4096, 4096, 4096, false, false)),
    ];
    println!(
        "{:<36} {:>10} {:>10} {:>10} {:>10} {:>8} {:>12}",
        "GEMM", "f32 ms", "TFLOP/s", "fp16 ms", "TFLOP/s", "speedup", "max|d|/K"
    );
    for (i, (name, g)) in cases.iter().enumerate() {
        let a = values(g.a_len()?, 1 + 2 * i as u64);
        let b = values(g.b_len()?, 2 + 2 * i as u64);
        let (da, db) = (
            DeviceBuffer::from_host(&s, &a)?,
            DeviceBuffer::from_host(&s, &b)?,
        );
        let mut ha = DeviceBuffer::<F16>::uninit(&ctx, a.len())?;
        let mut hb = DeviceBuffer::<F16>::uninit(&ctx, b.len())?;
        k.to_f16(&s, &da, &mut ha)?;
        k.to_f16(&s, &db, &mut hb)?;
        let mut c32 = DeviceBuffer::<f32>::uninit(&ctx, g.c_len()?)?;
        let mut c16 = DeviceBuffer::<f32>::uninit(&ctx, g.c_len()?)?;
        let (b32, _) = time_gpu(&ctx, &s, || blas.gemm(g, &da, &db, &mut c32))?;
        let (b16, _) = time_gpu(&ctx, &s, || blas.gemm_f16(g, &ha, &hb, &mut c16))?;
        // |a|, |b| ≤ 1, so Σ|a||b| ≤ K: a cheap upper bound on the scale
        let (x, y) = (c32.to_host(&s)?, c16.to_host(&s)?);
        let err = x
            .iter()
            .zip(&y)
            .map(|(p, q)| (p - q).abs() as f64)
            .fold(0.0, f64::max)
            / g.k as f64;
        let tf = |ms: f64| g.flops() / (ms * 1e-3) / 1e12;
        println!(
            "{name:<36} {b32:>10.3} {:>10.2} {b16:>10.3} {:>10.2} {:>7.1}x {err:>12.2e}",
            tf(b32),
            tf(b16),
            b32 / b16
        );
    }
    let n = rows * 2048;
    let x = DeviceBuffer::from_host(&s, &values(n, 99))?;
    let mut h = DeviceBuffer::<F16>::uninit(&ctx, n)?;
    let (best, med) = time_gpu(&ctx, &s, || k.to_f16(&s, &x, &mut h))?;
    println!(
        "to_f16 [{rows},2048]: best {best:.3} ms, median {med:.3} ms, {:.1} GB/s",
        6.0 * n as f64 / (best * 1e-3) / 1e9
    );
    Ok(())
}
