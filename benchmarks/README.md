# Ferrite framework benchmarks (M6)

A CPU comparison of Ferrite with PyTorch (eager), Candle and Burn on one machine, following
[docs/BENCHMARK_METHODOLOGY.md](../docs/BENCHMARK_METHODOLOGY.md).

This directory is a **separate Cargo workspace**. The main workspace excludes it
(`exclude = ["benchmarks"]` in the root `Cargo.toml`), so the main build and CI never compile
Candle or Burn. Ferrite crates are path dependencies.

## What is measured

All in f32 on the CPU, with the same thread count for every framework (`run_all.py` sets
`RAYON_NUM_THREADS`, `CANDLE_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `MATMUL_NUM_THREADS` to the same value; PyTorch also calls
`torch.set_num_threads`).

1. **SGEMM**: n×n by n×n for n = 512, 1024, 2048, reported in GFLOP/s (2n³ flops per product).
2. **GPT forward latency**: logits for a batch of 8 × 256 tokens, no autograd.
3. **Training step**: forward, mean cross-entropy, backward and an AdamW step, reported in tokens/s
   (2,048 tokens per step).

The model is Ferrite's GPT-2 configuration: 6 layers, width 256, 8 heads, context 256,
vocabulary 4,096 (5,853,184 parameters). Pre-LayerNorm (eps 1e-5), fused q|k|v projection, GELU
(tanh approximation) MLP of width 4C, learned positions, biases in every Linear, and an output
head tied to the token embedding. Every framework implements exactly this arithmetic by hand
(`[in, out]` Linear weights, the same head-major q|k|v layout and the same causal softmax scale).

AdamW: lr 3e-4 (constant), betas (0.9, 0.95), eps 1e-8, weight decay 0.1 on matrices only, no
gradient clipping. Exceptions a framework could not express are written in its JSON `notes` and
`weight_decay_scope`.

**Shared inputs.** `pytorch_bench.py --export` writes the weights (safetensors, Ferrite names, seed
0) and one token batch (8 rows of 257 random ids, seed 1234). Every framework loads the same
files, so forward losses and the first training losses can be compared with PyTorch's (the
sanity-check table). SGEMM inputs are random per framework (recorded as such).

**Controlled vs best-effort.** The controlled tables hold Ferrite, Candle, Burn (Flex and NdArray
CPU backends) and PyTorch eager with attention written as matmul / mask / softmax / matmul.
`pytorch-sdpa` (PyTorch's fused `scaled_dot_product_attention`) is reported only in a separate
best-effort table.

## Layout

| path | what |
|---|---|
| `common/` | `bench-common`: flags, model config, batch file, timing loop, JSON report |
| `ferrite-bench/` | Ferrite (`ferrite-core`, `ferrite-nn`) |
| `candle-bench/` | Candle (`candle-core`, `candle-nn`, CPU, default features) |
| `burn-bench/` | Burn (`--backend flex` or `ndarray`) |
| `pytorch_bench.py` | PyTorch eager, and the shared-input exporter |
| `run_all.py` | the driver: builds, exports inputs, runs everything, writes results |
| `results/<run-id>/` | `raw/*.json` (one record per framework and benchmark), `results.json`, `summary.md`, `logs/` |

## Reproduce

Needs Rust (stable), Python 3 with `torch` and `numpy`, Linux (peak memory is read from
`/proc/self/status`).

```bash
cd benchmarks
python run_all.py --run-id my-run            # builds with --locked when Cargo.lock exists
python run_all.py --run-id my-run --threads 4 --frameworks ferrite,pytorch
```

The driver builds the workspace with `RUSTFLAGS="-C target-cpu=native"` (recorded in every
record; PyTorch dispatches its kernels at runtime). Defaults: SGEMM 3 warmup + 20 timed reps,
forward 3 + 20, training 3 + 12. Every record holds the raw per-rep times plus median, p10 and
p90, the machine (CPU model, vCPUs, OS), compiler and framework versions, thread settings, the
weights and batch SHA-256, peak RSS and the sanity values. Fields that were not measured are
`null`.

The published run was made on Kaggle (a CPU session, no accelerator, internet on) with
[`kaggle/run_m6.py`](kaggle/run_m6.py) as a script kernel: it unpacks the repository source from a
private dataset (`ferrite-src.tar.gz` plus `COMMIT.txt`), installs rustup, builds this workspace
and runs `run_all.py`, writing everything to `/kaggle/working`.

## Results

Draft. Run `2026-12-25-kaggle-cpu` (Kaggle CPU session: Intel Xeon @ 2.20 GHz, family 6 model 79,
4 vCPUs = 2 cores x 2 threads, AVX2/FMA, no AVX-512, 31 GB RAM, Ubuntu 24.04.5). Every framework
ran with 4 threads in that one session. Full tables, notes and raw data:
[`results/2026-12-25-kaggle-cpu/summary.md`](results/2026-12-25-kaggle-cpu/summary.md).

Medians (p10–p90 are in the summary):

| | Ferrite | Candle 0.11.1 | Burn 0.22.1 Flex | Burn 0.22.1 NdArray | PyTorch 2.11.0 eager |
|---|---|---|---|---|---|
| SGEMM 512³ (GFLOP/s) | 41.3 | 111.3 | 71.4 | 94.7 | 129.7 |
| SGEMM 1024³ (GFLOP/s) | 32.3 | 108.5 | 86.2 | 95.9 | 128.3 |
| SGEMM 2048³ (GFLOP/s) | 29.8 | 109.1 | 96.9 | 98.3 | 129.2 |
| GPT forward, B=8 T=256 (ms) | 1,766.9 | 659.4 | 1,162.9 | 1,198.0 | 379.5 |
| Training step (tokens/s) | 363 | 448 | 669 | 492 | 2,036 |

All four frameworks loaded the same weights. Their forward losses are within 9.6e-7 of PyTorch's
(8.370071), and their first five training losses are within 1.5e-6.

An earlier session on the same CPU model (an iteration that did not include Burn) measured about
20% higher for PyTorch SGEMM (157 vs 129 GFLOP/s). Kaggle sessions vary, so compare numbers only
within one run.
