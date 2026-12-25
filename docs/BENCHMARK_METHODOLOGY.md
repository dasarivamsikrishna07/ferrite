# Benchmark methodology

Rules every Ferrite benchmark follows. The harness is milestone M6 (`benchmarks/`, see its README for how to reproduce). The first
full comparison is `benchmarks/results/2026-12-25-kaggle-cpu/` (summary in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), M6).

## Controlled comparisons
- **Same setup for every framework:** hardware, architecture, parameter count, input shapes, precision, batch size and sequence length.
- **Forward and inference:** identical weights.
- **Training:** identical data and token budget.
- **Timing:**
  - Warm up first, then time at least 10 measured repetitions.
  - Report the median plus p10/p90.
  - Synchronize CUDA before reading a timer (GPU runs only).
- **One kind per table:** controlled comparisons (for example PyTorch eager vs Ferrite) and best-effort comparisons (`torch.compile`, optimized builds) never share a table.

## Recorded with every result (JSON or CSV, raw)
- **Run and code:** run id, date, framework and version, git commit, compiler version.
- **Machine:** CPU model and thread count, GPU name and CUDA version (if any), OS.
- **Model and data:** model config, parameter count, precision, batch, sequence length, dataset hash, tokenizer hash and checkpoint hash.
- **Run settings:** warmup and repetition counts, seed.
- **Measurements:** latencies (median, p10, p90), throughput, peak memory and, where relevant, validation loss.

Missing fields are left empty, never filled in by guesswork.

## This machine
The i5-1235U is firmware-throttled to about 50% of base clock under all-core load, and measured
matmul throughput varies 7–46 GFLOP/s between runs (audit §F). So:
- CPU numbers from this laptop must report thread count and variability.
- They are not comparable with numbers from other machines.
- GPU benchmarks need a real NVIDIA GPU (target: T4, 16 GB).
