//! GPU vs CPU parity: every CUDA kernel and the cuBLAS GEMM path against ferrite-core's CPU
//! kernels, on random inputs of several shapes (odd sizes included). Each comparison prints one
//! `PARITY` line with the max absolute and relative error and the tolerance it was held to;
//! run with `--nocapture` to see them. Needs a CUDA GPU: compiled only with `--features cuda`.
#![cfg(feature = "cuda")]

mod common;

use std::rc::Rc;

use common::{Errors, compare, cpu_gemm, gemm_abs_scale, randn};
use ferrite_core::{Tensor, kernels as cpu};
use ferrite_cuda::gemm::RowMajorGemm;
use ferrite_cuda::{
    Blas, Context, CudaError, DeviceBuffer, Event, Kernels, Stream, device_count, driver_version,
    nvrtc_version, token_ids,
};

fn context() -> Rc<Context> {
    Context::new(0).unwrap_or_else(|e| panic!("the cuda feature needs a CUDA GPU: {e}"))
}

fn report(op: &str, shape: &str, e: Errors, tol: &str) {
    println!(
        "PARITY {op:<16} {shape:<28} max_abs={:.3e} max_rel={:.3e}  tol: {tol}  {}",
        e.max_abs,
        e.max_rel,
        if e.failures == 0 { "ok" } else { "FAIL" }
    );
    assert_eq!(
        e.failures, 0,
        "{op} {shape}: {} elements out of tolerance",
        e.failures
    );
}

fn up(s: &Stream, v: &[f32]) -> DeviceBuffer<f32> {
    DeviceBuffer::from_host(s, v).unwrap()
}

#[test]
fn device_info() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let blas = Blas::new(&s).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    let (free, total) = ctx.memory_info().unwrap();
    println!(
        "DEVICE {} of {}: {} cc {:?}, {} SMs, {} MiB total ({} MiB free); driver CUDA {:?}; \
         NVRTC {:?}; cuBLAS {}; kernels compiled for {} ({} bytes of PTX)",
        ctx.ordinal(),
        device_count().unwrap(),
        ctx.name(),
        ctx.compute_capability(),
        ctx.multiprocessors(),
        ctx.total_memory() >> 20,
        free >> 20,
        driver_version().unwrap(),
        nvrtc_version().unwrap(),
        blas.version().unwrap(),
        k.arch(),
        k.ptx_bytes()
    );
    assert_eq!(total, ctx.total_memory());
}

#[test]
fn errors_carry_cuda_names() {
    let ctx = context();
    // 1 PiB cannot be allocated: the driver's own error name must come through
    let e = DeviceBuffer::<f32>::uninit(&ctx, 1 << 48).unwrap_err();
    println!("ERROR oversized alloc -> {e}");
    match &e {
        CudaError::Driver { call, name, .. } => {
            assert_eq!(*call, "cuMemAlloc_v2");
            assert_eq!(name, "CUDA_ERROR_OUT_OF_MEMORY");
        }
        other => panic!("expected a driver error, got {other:?}"),
    }
    assert!(matches!(
        Context::new(1000),
        Err(CudaError::NoDevice {
            requested: 1000,
            ..
        })
    ));
    // a bad kernel reports NVRTC's error and the compiler log
    let e = ferrite_cuda::compile_ptx(
        "extern \"C\" __global__ void k(float* x) { x[0] = undefined_name; }",
        "bad.cu",
        &["--gpu-architecture=compute_75"],
    )
    .unwrap_err();
    println!("ERROR bad kernel -> {e}");
    match &e {
        CudaError::Nvrtc { name, log, .. } => {
            assert_eq!(name, "NVRTC_ERROR_COMPILATION");
            assert!(log.contains("undefined_name"), "log: {log}");
        }
        other => panic!("expected an NVRTC error, got {other:?}"),
    }
}

#[test]
fn host_device_roundtrip() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    for n in [0usize, 1, 7, 1000, 1 << 20] {
        let v = randn(n, 0.0, 1.0, n as u64 + 1);
        let d = up(&s, &v);
        assert_eq!(d.len(), n);
        assert_eq!(d.to_host(&s).unwrap(), v, "f32 roundtrip n={n}");
        let ids: Vec<u32> = (0..n as u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        let di = DeviceBuffer::from_host(&s, &ids).unwrap();
        assert_eq!(di.to_host(&s).unwrap(), ids, "u32 roundtrip n={n}");
        let z = DeviceBuffer::<f32>::zeros(&s, n).unwrap();
        assert!(z.to_host(&s).unwrap().iter().all(|&x| x == 0.0));
    }
    // length mismatches are errors, not truncation
    let mut d = up(&s, &[1.0, 2.0]);
    assert!(d.copy_from_host(&s, &[1.0]).is_err());
    assert!(d.copy_to_host(&s, &mut [0.0; 3]).is_err());
    // a buffer can't be used with a stream of another context (here: the same device, but a
    // different Rc, which is how contexts are told apart)
    let other = Context::new(0).unwrap();
    let s2 = Stream::new(&other).unwrap();
    assert!(d.to_host(&s2).is_err());
    println!("PARITY roundtrip        n in {{0,1,7,1000,2^20}}       exact (bitwise)  ok");
}

#[test]
fn elementwise_parity() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    for n in [1usize, 7, 1000, 65_537, (1 << 20) + 3] {
        let a = randn(n, 0.0, 3.0, 2 * n as u64);
        let b = randn(n, 0.5, 2.0, 2 * n as u64 + 1);
        let (da, db) = (up(&s, &a), up(&s, &b));
        let mut out = DeviceBuffer::<f32>::uninit(&ctx, n).unwrap();
        let (ta, tb) = (Tensor::from_vec(a.clone(), &[n]), Tensor::from_vec(b, &[n]));
        let shape = format!("[{n}]");

        k.add(&s, &da, &db, &mut out).unwrap();
        let e = compare(&out.to_host(&s).unwrap(), &ta.add(&tb).to_vec(), 0.0, 0.0);
        report("add", &shape, e, "exact");

        k.mul(&s, &da, &db, &mut out).unwrap();
        let e = compare(&out.to_host(&s).unwrap(), &ta.mul(&tb).to_vec(), 0.0, 0.0);
        report("mul", &shape, e, "exact");

        k.scale(&s, &da, 0.37, &mut out).unwrap();
        let e = compare(
            &out.to_host(&s).unwrap(),
            &ta.scale(0.37).to_vec(),
            0.0,
            0.0,
        );
        report("scale", &shape, e, "exact");

        // transcendental functions: CUDA's tanhf/expf are within 2 ulp, Rust's (libm) within
        // 1 ulp, and NVRTC may contract a·b + c into an FMA
        k.gelu(&s, &da, &mut out).unwrap();
        let want: Vec<f32> = a.iter().map(|&x| cpu::gelu(x)).collect();
        let e = compare(&out.to_host(&s).unwrap(), &want, 2e-6, 1e-5);
        report("gelu", &shape, e, "2e-6 + 1e-5|ref|");

        k.silu(&s, &da, &mut out).unwrap();
        let want: Vec<f32> = a.iter().map(|&x| cpu::silu(x)).collect();
        let e = compare(&out.to_host(&s).unwrap(), &want, 1e-6, 1e-5);
        report("silu", &shape, e, "1e-6 + 1e-5|ref|");
    }
    // mismatched lengths are rejected before launch
    let (a, b) = (up(&s, &[1.0; 3]), up(&s, &[1.0; 4]));
    let mut out = DeviceBuffer::<f32>::uninit(&ctx, 3).unwrap();
    assert!(matches!(
        k.add(&s, &a, &b, &mut out),
        Err(CudaError::InvalidArgument(_))
    ));
}

/// Row softmax of `scale · x` in f64, rounded once to f32.
fn softmax_f64(x: &[f32], cols: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(cols) {
        let v: Vec<f64> = row.iter().map(|&a| a as f64 * scale as f64).collect();
        let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = v.iter().map(|a| (a - m).exp()).sum();
        out.extend(v.iter().map(|a| ((a - m).exp() / z) as f32));
    }
    out
}

#[test]
fn softmax_parity() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    for (rows, cols) in [
        (1, 1),
        (5, 7),
        (3, 1000),
        (64, 1023),
        (2, 4097),
        (4, 50_304),
    ] {
        for scale in [1.0f32, 0.125] {
            let x = randn(rows * cols, 0.0, 4.0, (rows * cols) as u64);
            let dx = up(&s, &x);
            let mut out = DeviceBuffer::<f32>::uninit(&ctx, x.len()).unwrap();
            k.softmax_rows(&s, &dx, cols, scale, &mut out).unwrap();
            let mut want = x.clone();
            for row in want.chunks_mut(cols) {
                cpu::softmax_scaled(row, scale);
            }
            let got = out.to_host(&s).unwrap();
            // An f64 softmax is the arbiter: the GPU sums each row with a tree of warp shuffles,
            // the CPU kernel with one serial f32 loop, whose rounding error grows with the row
            // length (worst case γₙ ≈ cols·u relative, u = 2⁻²⁴). So the GPU is held to a fixed 1e-5
            // against f64, and to 1e-5 + 2·cols·u (twice that bound) against the CPU kernel.
            let exact = softmax_f64(&x, cols, scale);
            let shape = format!("[{rows}, {cols}] scale {scale}");
            let e = compare(&got, &exact, 1e-8, 1e-5);
            report("softmax vs f64", &shape, e, "1e-8 + 1e-5|ref|");
            let e = compare(&want, &exact, f64::INFINITY, 0.0);
            println!(
                "PARITY softmax cpu-f64  {shape:<28} max_abs={:.3e} max_rel={:.3e}  (CPU kernel vs f64, reported only)",
                e.max_abs, e.max_rel
            );
            let rtol = 1e-5 + cols as f64 * f64::from(f32::EPSILON); // EPSILON = 2u
            let e = compare(&got, &want, 1e-7, rtol);
            report(
                "softmax vs cpu",
                &shape,
                e,
                &format!("1e-7 + {rtol:.1e}|ref|"),
            );
            for row in got.chunks(cols) {
                let z: f64 = row.iter().map(|&v| v as f64).sum();
                assert!((z - 1.0).abs() < 1e-5, "row sums to {z}");
            }
        }
    }
}

#[test]
fn layernorm_parity() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    for (rows, c) in [(1, 1), (4, 7), (17, 768), (3, 1025), (64, 3072)] {
        // a non-zero mean exercises the two-pass variance
        let x = randn(rows * c, 3.0, 2.0, (rows * c) as u64 + 7);
        let w = randn(c, 1.0, 0.2, c as u64 + 1);
        let b = randn(c, 0.0, 0.2, c as u64 + 2);
        let eps = 1e-5;
        let mut out = DeviceBuffer::<f32>::uninit(&ctx, x.len()).unwrap();
        let mut mean = DeviceBuffer::<f32>::uninit(&ctx, rows).unwrap();
        let mut rstd = DeviceBuffer::<f32>::uninit(&ctx, rows).unwrap();
        k.layernorm_rows(
            &s,
            &up(&s, &x),
            &up(&s, &w),
            &up(&s, &b),
            eps,
            &mut out,
            &mut mean,
            &mut rstd,
        )
        .unwrap();
        let mut want = vec![0.0f32; x.len()];
        let stats = cpu::layernorm_rows(&x, &w, &b, eps, &mut want);
        let shape = format!("[{rows}, {c}]");
        let e = compare(&out.to_host(&s).unwrap(), &want, 1e-5, 1e-4);
        report("layernorm out", &shape, e, "1e-5 + 1e-4|ref|");
        let wm: Vec<f32> = stats.iter().map(|p| p.0).collect();
        let wr: Vec<f32> = stats.iter().map(|p| p.1).collect();
        let e = compare(&mean.to_host(&s).unwrap(), &wm, 1e-5, 1e-5);
        report("layernorm mean", &shape, e, "1e-5 + 1e-5|ref|");
        let e = compare(&rstd.to_host(&s).unwrap(), &wr, 1e-5, 1e-4);
        report("layernorm rstd", &shape, e, "1e-5 + 1e-4|ref|");
    }
}

#[test]
fn embedding_parity() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    for (vocab, c, n) in [(50, 7, 23), (1000, 768, 300), (50_257, 13, 1), (3, 1, 10)] {
        let table = randn(vocab * c, 0.0, 1.0, (vocab * c) as u64);
        let mut ids: Vec<usize> = (0..n).map(|i| (i * 7919 + 13) % vocab).collect();
        ids[0] = vocab - 1;
        if n > 1 {
            ids[1] = 0;
        }
        let want = Tensor::from_vec(table.clone(), &[vocab, c])
            .embedding(&ids, &[n])
            .to_vec();
        let mut out = DeviceBuffer::<f32>::uninit(&ctx, n * c).unwrap();
        let dids = token_ids(&s, &ids, vocab).unwrap();
        k.embedding(&s, &up(&s, &table), vocab, c, &dids, &mut out)
            .unwrap();
        let e = compare(&out.to_host(&s).unwrap(), &want, 0.0, 0.0);
        report("embedding", &format!("V={vocab} C={c} ids={n}"), e, "exact");
    }
    // out-of-range ids: an error on the host path, a NaN row (never another row) on the device path
    let table = randn(4 * 3, 0.0, 1.0, 5);
    assert!(token_ids(&s, &[0, 4], 4).is_err());
    let bad = DeviceBuffer::from_host(&s, &[1u32, 9]).unwrap();
    let mut out = DeviceBuffer::<f32>::uninit(&ctx, 6).unwrap();
    k.embedding(&s, &up(&s, &table), 4, 3, &bad, &mut out)
        .unwrap();
    let got = out.to_host(&s).unwrap();
    assert_eq!(&got[..3], &table[3..6]);
    assert!(got[3..].iter().all(|v| v.is_nan()));
}

#[test]
fn gemm_parity() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let blas = Blas::new(&s).unwrap();
    // (batch, m, n, k, trans_b, b_batched)
    let cases = [
        (1, 1, 1, 1, false, false),
        (1, 7, 13, 5, false, false),
        (1, 33, 65, 17, false, false),
        (1, 128, 256, 64, false, false),
        (1, 255, 129, 511, false, false),
        (1, 37, 50, 23, true, false),    // tied LM head: x · Wᵀ
        (1, 64, 1000, 768, true, false), // ... at a GPT-2-like width
        (3, 17, 9, 31, false, false),    // [B, M, K] · shared [K, N] (a Linear on [B, T, C])
        (4, 33, 20, 7, false, true),     // per-batch B
        (12, 64, 64, 32, true, true),    // attention scores Q · Kᵀ per head
        (12, 64, 32, 64, false, true),   // attention output P · V per head
        (2, 1, 1, 1000, false, true),
    ];
    for (i, &(batch, m, n, k, trans_b, b_batched)) in cases.iter().enumerate() {
        let g = RowMajorGemm {
            batch,
            m,
            n,
            k,
            trans_b,
            b_batched,
        };
        let a = randn(g.a_len().unwrap(), 0.0, 1.0, 100 + 2 * i as u64);
        let b = randn(g.b_len().unwrap(), 0.0, 1.0, 101 + 2 * i as u64);
        let mut c = DeviceBuffer::<f32>::uninit(&ctx, g.c_len().unwrap()).unwrap();
        blas.gemm(&g, &up(&s, &a), &up(&s, &b), &mut c).unwrap();
        let got = c.to_host(&s).unwrap();
        let want = cpu_gemm(&g, &a, &b);
        let scale = gemm_abs_scale(&g, &a, &b);
        // error relative to Σ|a||b|, the scale of an f32 dot product's rounding error
        let mut e = compare(&got, &want, f64::INFINITY, 0.0);
        let mut worst = 0.0f64;
        for ((&x, &y), &sc) in got.iter().zip(&want).zip(&scale) {
            let r = (x as f64 - y as f64).abs() / (sc as f64).max(f64::MIN_POSITIVE);
            worst = worst.max(r);
            if r > 1e-5 {
                e.failures += 1;
            }
        }
        let shape = format!(
            "{batch}x[{m},{k}]·{}{}",
            if trans_b {
                format!("[{n},{k}]ᵀ")
            } else {
                format!("[{k},{n}]")
            },
            if b_batched || batch == 1 {
                ""
            } else {
                " shared"
            }
        );
        println!("PARITY gemm             {shape:<28} max |d|/Σ|a||b| = {worst:.3e}");
        report("gemm", &shape, e, "|d| ≤ 1e-5·Σ|a||b|");
    }
    // K = 0 is an empty sum: all zeros, even over a buffer holding garbage
    let g = RowMajorGemm {
        batch: 2,
        m: 3,
        n: 4,
        k: 0,
        trans_b: false,
        b_batched: true,
    };
    let mut c = up(&s, &[7.0; 24]);
    blas.gemm(&g, &up(&s, &[]), &up(&s, &[]), &mut c).unwrap();
    assert!(c.to_host(&s).unwrap().iter().all(|&v| v == 0.0));
    // wrong lengths are rejected
    let g = RowMajorGemm { k: 2, ..g };
    assert!(matches!(
        blas.gemm(&g, &up(&s, &[1.0; 3]), &up(&s, &[1.0; 16]), &mut c),
        Err(CudaError::InvalidArgument(_))
    ));
}

#[test]
fn events_time_gpu_work() {
    let ctx = context();
    let s = Stream::new(&ctx).unwrap();
    let k = Kernels::new(&ctx).unwrap();
    let x = up(&s, &randn(1 << 22, 0.0, 1.0, 3));
    let mut out = DeviceBuffer::<f32>::uninit(&ctx, 1 << 22).unwrap();
    let (t0, t1) = (Event::new(&ctx).unwrap(), Event::new(&ctx).unwrap());
    t0.record(&s).unwrap();
    for _ in 0..10 {
        k.gelu(&s, &x, &mut out).unwrap();
    }
    t1.record(&s).unwrap();
    let ms = Event::elapsed_ms(&t0, &t1).unwrap();
    println!("EVENT 10 x gelu over 4M floats: {ms:.3} ms");
    assert!(ms > 0.0 && ms < 10_000.0);
}
