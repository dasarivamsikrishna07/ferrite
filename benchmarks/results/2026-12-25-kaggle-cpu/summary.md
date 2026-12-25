# M6 benchmark results: run `2026-12-25-kaggle-cpu`

- Date (UTC): 2026-12-25T08:51:11Z
- Machine: Intel(R) Xeon(R) CPU @ 2.20GHz, 4 vCPUs (1 socket(s) x 2 core(s) x 2 thread(s)), 31.3 GiB RAM, Ubuntu 24.04.5 LTS
- Threads for every framework: 4 (env: RAYON_NUM_THREADS, CANDLE_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, MATMUL_NUM_THREADS)
- Rust: rustc 1.101.0 (4fe83d837 2026-12-22); RUSTFLAGS `-C target-cpu=native`; release profile opt-level 3, codegen-units 1, thin LTO
- Versions: Ferrite 290e9bb+uncommitted-benchmarks, burn 0.22.1, burn-autodiff 0.22.1, burn-flex 0.22.1, burn-ndarray 0.22.1, burn-optim 0.22.1, candle-core 0.11.1, candle-nn 0.11.1, gemm 0.19.0, matrixmultiply 0.3.11, ndarray 0.17.2, rayon 1.12.0, torch 2.11.0+cpu
- Model: {"vocab_size": 4096, "ctx_len": 256, "n_embd": 256, "n_head": 8, "n_layer": 6, "batch": 8, "seq_len": 256, "precision": "f32"}
- Weights sha256 `e9728b7ccad388895af0a4045786427cb7a57b449a499facf98527b50d4ebc61`, batch sha256 `5ccf655170cfdf773556f866c4a6abe806618878c2074fd2733c8819c820fd28`
- Statistics over the timed reps: median, p10, p90 (linear interpolation). Throughput percentiles are computed per rep (so p10 throughput is the slow end).

## Controlled: SGEMM f32

| benchmark | framework | GFLOP/s median | GFLOP/s p10 | GFLOP/s p90 | ms median | status |
|---|---|---|---|---|---|---|
| sgemm 512^3 | ferrite | 41.3 | 40.5 | 42.7 | 6.49 | ok |
| sgemm 512^3 | candle | 111.3 | 106.9 | 112.7 | 2.41 | ok |
| sgemm 512^3 | burn-flex | 71.4 | 69.2 | 72.8 | 3.76 | ok |
| sgemm 512^3 | burn-ndarray | 94.7 | 92.3 | 95.7 | 2.83 | ok |
| sgemm 512^3 | pytorch | 129.7 | 128.1 | 130.6 | 2.07 | ok |
| sgemm 1024^3 | ferrite | 32.3 | 32.0 | 32.5 | 66.52 | ok |
| sgemm 1024^3 | candle | 108.5 | 105.4 | 110.2 | 19.80 | ok |
| sgemm 1024^3 | burn-flex | 86.2 | 55.3 | 87.5 | 24.91 | ok |
| sgemm 1024^3 | burn-ndarray | 95.9 | 93.2 | 97.0 | 22.39 | ok |
| sgemm 1024^3 | pytorch | 128.3 | 102.7 | 129.5 | 16.74 | ok |
| sgemm 2048^3 | ferrite | 29.8 | 29.3 | 30.1 | 575.88 | ok |
| sgemm 2048^3 | candle | 109.1 | 92.8 | 109.6 | 157.43 | ok |
| sgemm 2048^3 | burn-flex | 96.9 | 94.9 | 97.5 | 177.21 | ok |
| sgemm 2048^3 | burn-ndarray | 98.3 | 68.5 | 99.7 | 174.69 | ok |
| sgemm 2048^3 | pytorch | 129.2 | 112.9 | 131.3 | 133.02 | ok |

## Controlled: GPT forward latency (B=8, T=256)

| benchmark | framework | ms median | ms p10 | ms p90 | tokens/s median | status |
|---|---|---|---|---|---|---|
| forward | ferrite | 1,766.86 | 1,748.42 | 1,799.20 | 1,159 | ok |
| forward | candle | 659.43 | 632.57 | 701.32 | 3,106 | ok |
| forward | burn-flex | 1,162.91 | 1,148.89 | 1,187.51 | 1,761 | ok |
| forward | burn-ndarray | 1,198.03 | 1,178.53 | 1,229.35 | 1,709 | ok |
| forward | pytorch | 379.48 | 374.15 | 383.00 | 5,397 | ok |

## Controlled: training step (fwd + CE + bwd + AdamW)

| benchmark | framework | tokens/s median | tokens/s p10 | tokens/s p90 | ms/step median | status |
|---|---|---|---|---|---|---|
| train | ferrite | 363 | 361 | 367 | 5,647.1 | ok |
| train | candle | 448 | 435 | 453 | 4,572.5 | ok |
| train | burn-flex | 669 | 660 | 673 | 3,062.4 | ok |
| train | burn-ndarray | 492 | 488 | 499 | 4,161.4 | ok |
| train | pytorch | 2,036 | 1,847 | 2,088 | 1,005.8 | ok |

## Best-effort (not comparable with the controlled tables): GPT forward latency (B=8, T=256)

| benchmark | framework | ms median | ms p10 | ms p90 | tokens/s median | status |
|---|---|---|---|---|---|---|
| forward | pytorch-sdpa | 290.08 | 289.11 | 297.91 | 7,060 | ok |

## Best-effort (not comparable with the controlled tables): training step (fwd + CE + bwd + AdamW)

| benchmark | framework | tokens/s median | tokens/s p10 | tokens/s p90 | ms/step median | status |
|---|---|---|---|---|---|---|
| train | pytorch-sdpa | 2,041 | 1,969 | 2,069 | 1,003.4 | ok |

## Sanity checks against PyTorch (math attention)

| framework | check | value | PyTorch | max abs diff | tolerance | pass |
|---|---|---|---|---|---|---|
| ferrite | forward loss | 8.370071 | 8.370071 | 0.000e+00 | 0.001 | True |
| ferrite | first 8 logits |  |  | 5.960e-07 | 0.001 | True |
| candle | forward loss | 8.370070 | 8.370071 | 9.537e-07 | 0.001 | True |
| candle | first 8 logits |  |  | 2.757e-07 | 0.001 | True |
| burn-flex | forward loss | 8.370071 | 8.370071 | 0.000e+00 | 0.001 | True |
| burn-flex | first 8 logits |  |  | 1.490e-07 | 0.001 | True |
| burn-ndarray | forward loss | 8.370070 | 8.370071 | 9.537e-07 | 0.001 | True |
| burn-ndarray | first 8 logits |  |  | 3.427e-07 | 0.001 | True |
| pytorch-sdpa | forward loss | 8.370071 | 8.370071 | 0.000e+00 | 0.001 | True |
| pytorch-sdpa | first 8 logits |  |  | 0.000e+00 | 0.001 | True |
| ferrite | train loss, first 5 steps | 8.37007 8.23131 8.12138 7.92104 7.94543 | 8.37007 8.23131 8.12138 7.92104 7.94543 | 1.431e-06 | 0.01 | True |
| candle | train loss, first 5 steps | 8.37007 8.23131 8.12138 7.92104 7.94543 | 8.37007 8.23131 8.12138 7.92104 7.94543 | 9.537e-07 | 0.01 | True |
| burn-flex | train loss, first 5 steps | 8.37007 8.23131 8.12138 7.92104 7.94543 | 8.37007 8.23131 8.12138 7.92104 7.94543 | 9.537e-07 | 0.01 | True |
| burn-ndarray | train loss, first 5 steps | 8.37007 8.23131 8.12138 7.92104 7.94543 | 8.37007 8.23131 8.12138 7.92104 7.94543 | 9.537e-07 | 0.01 | True |
| pytorch-sdpa | train loss, first 5 steps | 8.37007 8.23131 8.12138 7.92104 7.94544 | 8.37007 8.23131 8.12138 7.92104 7.94543 | 1.431e-06 | 0.01 | True |

## Notes recorded by the benchmarks

- burn-flex: threads: Flex runs element-wise ops and gemm (Parallelism::Rayon(0)) on rayon's global pool = 4 threads (RAYON_NUM_THREADS); matmuls under 192^3 MACs are single-threaded
- burn-flex: OMP_NUM_THREADS has no effect: no BLAS/OpenMP is compiled into either Burn backend
- burn-ndarray: threads: NdArray parallel loops (incl. batched matmul over the batch) use rayon's global pool = 4 threads (RAYON_NUM_THREADS); each matrixmultiply GEMM uses its own pool of 4 (MATMUL_NUM_THREADS=4, capped at 4) threads (matrixmultiply 0.3 MAX_THREADS = 4), so a single 2-D SGEMM uses at most 4 threads
- burn-ndarray: OMP_NUM_THREADS has no effect: no BLAS/OpenMP is compiled into either Burn backend
- candle: forward uses Candle's fused CPU layer_norm and softmax_last_dim kernels
- burn-flex: model written on Burn tensors: tensor::module::linear / layer_norm / embedding, explicit attention (matmul, 1/sqrt(D) scale, additive -inf causal mask, softmax), GELU-tanh and cross-entropy (log_softmax + gather + mean) written out; Burn's fused attention op and burn_nn loss modules are not used
- burn-ndarray: model written on Burn tensors: tensor::module::linear / layer_norm / embedding, explicit attention (matmul, 1/sqrt(D) scale, additive -inf causal mask, softmax), GELU-tanh and cross-entropy (log_softmax + gather + mean) written out; Burn's fused attention op and burn_nn loss modules are not used
- candle: train uses differentiable softmax/LayerNorm compositions (Candle's fused CPU ops have no backward)
- burn-flex: AdamW is burn::optim::AdamW (ModuleOptimizer); weight decay on matrices only via ModuleOptimizer::with_group(ParamGroup::from_ids(biases + LayerNorm), AdamW with weight_decay 0); update w·(1 − lr·λ) − lr·m̂/(√v̂ + ε), algebraically Ferrite's update (Burn keeps betas/eps in f32 and forms lr·λ in f64)
- burn-flex: train: autodiff has no LayerNorm/softmax backward kernels, so under device.autodiff() both run as Burn's default decompositions (mean/sub/mul/sqrt/div; max/sub/exp/sum/div) on the backend's primitive ops; linear and embedding have dedicated autodiff ops
- burn-ndarray: AdamW is burn::optim::AdamW (ModuleOptimizer); weight decay on matrices only via ModuleOptimizer::with_group(ParamGroup::from_ids(biases + LayerNorm), AdamW with weight_decay 0); update w·(1 − lr·λ) − lr·m̂/(√v̂ + ε), algebraically Ferrite's update (Burn keeps betas/eps in f32 and forms lr·λ in f64)
- burn-ndarray: train: autodiff has no LayerNorm/softmax backward kernels, so under device.autodiff() both run as Burn's default decompositions (mean/sub/mul/sqrt/div; max/sub/exp/sum/div) on the backend's primitive ops; linear and embedding have dedicated autodiff ops
- pytorch: torch.optim.AdamW with default implementation selection (foreach/fused not forced)
- pytorch-sdpa: torch.optim.AdamW with default implementation selection (foreach/fused not forced)
