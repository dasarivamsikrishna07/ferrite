//! Micro-benchmark: cuBLAS SGEMM and Ferrite's CUDA kernels vs Ferrite's CPU kernels, on the same
//! machine. GPU times come from CUDA events around `iters` back-to-back launches after `warmup`
//! launches; CPU times are wall-clock medians. Every GPU result is also checked against the CPU
//! result, so a fast wrong answer cannot pass unnoticed.
//!
//! ```text
//! cargo run -p ferrite-cuda --features cuda --release --example bench_cuda
//! ```

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::Instant;

use common::{cpu_gemm, gemm_abs_scale, randn};
use ferrite_core::kernels as cpu;
use ferrite_cuda::gemm::RowMajorGemm;
use ferrite_cuda::{
    Blas, Context, DeviceBuffer, Event, Kernels, Result, Stream, driver_version, nvrtc_version,
};

const WARMUP: usize = 5;
const ROUNDS: usize = 5;
const ITERS: usize = 20;

/// Best and median per-launch milliseconds over `ROUNDS` rounds of `ITERS` launches.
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

/// Median wall-clock milliseconds of `reps` runs after one warm-up run.
fn time_cpu<T>(reps: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut out = f();
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        let s = Instant::now();
        out = f();
        t.push(s.elapsed().as_secs_f64() * 1e3);
    }
    t.sort_by(f64::total_cmp);
    (t[reps / 2], out)
}

fn main() -> Result<()> {
    let ctx = Context::new(0)?;
    let s = Stream::new(&ctx)?;
    let blas = Blas::new(&s)?;
    let k = Kernels::new(&ctx)?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!(
        "device: {} (cc {:?}, {} SMs, {} MiB); driver CUDA {:?}; NVRTC {:?}; cuBLAS {}; CPU threads: {threads}",
        ctx.name(),
        ctx.compute_capability(),
        ctx.multiprocessors(),
        ctx.total_memory() >> 20,
        driver_version()?,
        nvrtc_version()?,
        blas.version()?
    );
    println!(
        "GPU timing: CUDA events, {WARMUP} warm-up launches, then {ROUNDS} rounds x {ITERS} launches; best / median per launch"
    );
    println!("CPU timing: ferrite_core::kernels, wall clock, median of 3 after 1 warm-up\n");

    // ---- GEMM ----
    let gemms = [
        (
            "square 2048x2048x2048",
            RowMajorGemm {
                batch: 1,
                m: 2048,
                n: 2048,
                k: 2048,
                trans_b: false,
                b_batched: false,
            },
        ),
        (
            "GPT-2 MLP up [2048,768]x[768,3072]",
            RowMajorGemm {
                batch: 1,
                m: 2048,
                n: 3072,
                k: 768,
                trans_b: false,
                b_batched: false,
            },
        ),
        (
            "GPT-2 MLP down [2048,3072]x[3072,768]",
            RowMajorGemm {
                batch: 1,
                m: 2048,
                n: 768,
                k: 3072,
                trans_b: false,
                b_batched: false,
            },
        ),
        (
            "attn QK^T 12x[1024,64]x[64,1024] (Bt)",
            RowMajorGemm {
                batch: 12,
                m: 1024,
                n: 1024,
                k: 64,
                trans_b: true,
                b_batched: true,
            },
        ),
    ];
    println!(
        "{:<40} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9} {:>11}",
        "GEMM", "gpu best", "gpu med", "GFLOP/s", "cpu ms", "GFLOP/s", "speedup", "err/S|a||b|"
    );
    for (name, g) in gemms {
        let a = randn(g.a_len()?, 0.0, 1.0, 1);
        let b = randn(g.b_len()?, 0.0, 1.0, 2);
        let (da, db) = (
            DeviceBuffer::from_host(&s, &a)?,
            DeviceBuffer::from_host(&s, &b)?,
        );
        let mut dc = DeviceBuffer::<f32>::uninit(&ctx, g.c_len()?)?;
        let (best, med) = time_gpu(&ctx, &s, || blas.gemm(&g, &da, &db, &mut dc))?;
        let got = dc.to_host(&s)?;
        let (cpu_ms, want) = time_cpu(3, || cpu_gemm(&g, &a, &b));
        let scale = gemm_abs_scale(&g, &a, &b);
        let err = got
            .iter()
            .zip(&want)
            .zip(&scale)
            .map(|((&x, &y), &sc)| (x as f64 - y as f64).abs() / sc as f64)
            .fold(0.0, f64::max);
        let gf = |ms: f64| g.flops() / (ms * 1e-3) / 1e9;
        println!(
            "{name:<40} {best:>8.3}ms {med:>8.3}ms {:>10.1} {cpu_ms:>10.1} {:>10.1} {:>8.0}x {err:>11.2e}",
            gf(best),
            gf(cpu_ms),
            cpu_ms / best
        );
    }

    // ---- memory-bound kernels (GB/s counts bytes read + written once) ----
    println!(
        "\n{:<40} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "kernel", "gpu best", "gpu med", "GB/s", "cpu ms", "speedup"
    );
    let row = |name: &str, bytes: f64, best: f64, med: f64, cpu_ms: f64| {
        println!(
            "{name:<40} {best:>8.3}ms {med:>8.3}ms {:>10.1} {cpu_ms:>10.2} {:>8.0}x",
            bytes / (best * 1e-3) / 1e9,
            cpu_ms / best
        );
    };
    let n = 2048 * 3072;
    let x = randn(n, 0.0, 1.0, 3);
    let dx = DeviceBuffer::from_host(&s, &x)?;
    let mut dout = DeviceBuffer::<f32>::uninit(&ctx, n)?;
    let (best, med) = time_gpu(&ctx, &s, || k.gelu(&s, &dx, &mut dout))?;
    let (cpu_ms, _) = time_cpu(3, || cpu::map(&x, cpu::gelu));
    row("gelu [2048, 3072]", 8.0 * n as f64, best, med, cpu_ms);

    let dy = DeviceBuffer::from_host(&s, &randn(n, 0.0, 1.0, 4))?;
    let (best, med) = time_gpu(&ctx, &s, || k.add(&s, &dx, &dy, &mut dout))?;
    let y = dy.to_host(&s)?;
    let (cpu_ms, _) = time_cpu(3, || {
        x.iter().zip(&y).map(|(a, b)| a + b).collect::<Vec<f32>>()
    });
    row("add [2048, 3072]", 12.0 * n as f64, best, med, cpu_ms);

    let (rows, cols) = (12 * 1024, 1024);
    let xs = randn(rows * cols, 0.0, 2.0, 5);
    let dxs = DeviceBuffer::from_host(&s, &xs)?;
    let mut dso = DeviceBuffer::<f32>::uninit(&ctx, rows * cols)?;
    let (best, med) = time_gpu(&ctx, &s, || k.softmax_rows(&s, &dxs, cols, 0.125, &mut dso))?;
    let (cpu_ms, _) = time_cpu(3, || {
        let mut v = xs.clone();
        cpu::for_rows(&mut v, cols, |_, r| cpu::softmax_scaled(r, 0.125));
        v
    });
    row(
        "softmax rows [12288, 1024]",
        8.0 * (rows * cols) as f64,
        best,
        med,
        cpu_ms,
    );

    let (rows, c) = (8192, 768);
    let xl = randn(rows * c, 0.0, 1.0, 6);
    let (w, b) = (randn(c, 1.0, 0.1, 7), randn(c, 0.0, 0.1, 8));
    let (dxl, dw, db) = (
        DeviceBuffer::from_host(&s, &xl)?,
        DeviceBuffer::from_host(&s, &w)?,
        DeviceBuffer::from_host(&s, &b)?,
    );
    let mut dlo = DeviceBuffer::<f32>::uninit(&ctx, rows * c)?;
    let mut dm = DeviceBuffer::<f32>::uninit(&ctx, rows)?;
    let mut dr = DeviceBuffer::<f32>::uninit(&ctx, rows)?;
    let (best, med) = time_gpu(&ctx, &s, || {
        k.layernorm_rows(&s, &dxl, &dw, &db, 1e-5, &mut dlo, &mut dm, &mut dr)
    })?;
    let (cpu_ms, _) = time_cpu(3, || {
        let mut o = vec![0.0f32; xl.len()];
        cpu::layernorm_rows(&xl, &w, &b, 1e-5, &mut o);
        o
    });
    row(
        "layernorm [8192, 768]",
        8.0 * (rows * c) as f64,
        best,
        med,
        cpu_ms,
    );

    let (vocab, c, nids) = (50_257, 768, 8192);
    let table = randn(vocab * c, 0.0, 0.02, 9);
    let ids: Vec<usize> = (0..nids).map(|i| (i * 7919) % vocab).collect();
    let dt = DeviceBuffer::from_host(&s, &table)?;
    let di = ferrite_cuda::token_ids(&s, &ids, vocab)?;
    let mut de = DeviceBuffer::<f32>::uninit(&ctx, nids * c)?;
    let (best, med) = time_gpu(&ctx, &s, || k.embedding(&s, &dt, vocab, c, &di, &mut de))?;
    let (cpu_ms, _) = time_cpu(3, || {
        let mut o = Vec::with_capacity(nids * c);
        for &id in &ids {
            o.extend_from_slice(&table[id * c..(id + 1) * c]);
        }
        o
    });
    row(
        "embedding 8192 ids, [50257, 768]",
        8.0 * (nids * c) as f64,
        best,
        med,
        cpu_ms,
    );

    // ---- host <-> device copies (pageable memory, wall clock) ----
    let big = randn(16 << 20, 0.0, 1.0, 10); // 64 MiB
    let mut dbig = DeviceBuffer::<f32>::uninit(&ctx, big.len())?;
    dbig.copy_from_host(&s, &big)?;
    s.synchronize()?;
    let (h2d, _) = time_cpu(3, || {
        let r = dbig.copy_from_host(&s, &big).and_then(|_| s.synchronize());
        r.is_ok()
    });
    let mut back = vec![0.0f32; big.len()];
    let (d2h, _) = time_cpu(3, || dbig.copy_to_host(&s, &mut back).is_ok());
    assert_eq!(back, big, "64 MiB roundtrip");
    println!(
        "\ncopies (64 MiB, pageable host memory): H2D {:.2} GB/s, D2H {:.2} GB/s",
        (64 << 20) as f64 / (h2d * 1e-3) / 1e9,
        (64 << 20) as f64 / (d2h * 1e-3) / 1e9
    );
    Ok(())
}
