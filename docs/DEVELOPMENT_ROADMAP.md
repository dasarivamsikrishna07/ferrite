# Development roadmap

Dependency-ordered milestones. A milestone is done only when its acceptance tests pass. Current
status lives in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Main goal: Ember (decided 2026-12-25)
Ember is a small Python code model (target about 100-150M parameters) trained entirely with Ferrite
and published on Hugging Face with a model card and honestly measured HumanEval and MBPP scores.
The aim is efficiency, not scale: a model that runs on an ordinary laptop CPU (INT4 weights,
speculative decoding), with mixture-of-experts as a later option. Data plan:
[ember/code-data.md](ember/code-data.md).

Critical path: GPU optimizer, remaining GPU ops and GPU training in the CLI (M7 step 3), faster CPU
matmul, an evaluation harness, FP16 training (M8) (all four done 2026-12-25), a 20-30M pilot, then the full run on Kaggle T4s
(estimated 30-60 GPU-hours), then INT4 quantization (M10) and release (M12).

| # | Milestone | Status | Depends on |
|---|---|---|---|
| M0 | Preserve and verify existing work, including the uncommitted Llama switches | **Done**, committed in `f5f68b3` | none |
| M1 | Correctness and safety: version counters, non-finite gradients, masked cross-entropy, shape-checked loading, empty tensors and checked `numel`, special-token validation, matmul NaN semantics, CI blind spots | **Done**, committed in `f5f68b3` (104 tests pass) | M0 |
| M2 | Tensor engine: general broadcasting, axis reductions, sub/div/exp/log/relu/sigmoid/tanh, concat, index_select/gather, memory fixes (embedding transpose, sparse embedding gradients) | **Done**, committed in `9c30e47` (138 tests pass) | M1 |
| M3 | Module system: Module, Linear, Embedding, norms, attention, MLP; parameter freezing; GPT rebuilt on it with identical names | **Done**, committed in `7e59cfd` (160 tests pass) | M2 |
| M4 | `ferrite-data` (token shards, manifests, deterministic resumable sampler) and `ferrite-train` (config, CLI, gradient accumulation) | **Done** (178 tests pass) | M1, M3 |
| M5 | First SLM: 5–10M parameters on TinyStories, full run, validation loss and perplexity, report | **Done** (2026-12-30): 5.36M Llama-style model, 49.2M tokens on the laptop CPU, val loss 1.7102 (perplexity 5.53), samples in `docs/experiments/02-tinystories-m5/` | M4 |
| M6 | Benchmark harness: JSON results; Ferrite vs PyTorch / Candle / Burn on CPU | **Done** (2026-12-25): `benchmarks/` workspace, one Kaggle CPU session, all five frameworks share weights and inputs; results in `benchmarks/results/2026-12-25-kaggle-cpu/` | M2 |
| M7 | CUDA backend: device storage, cuBLAS, FP32 kernels, CPU/GPU parity on a real T4 | **In progress**: step 1 (ferrite-cuda kernels, SGEMM) and step 2 (device tensors in autograd, `b94aade`) and step 3 (GPU optimizer, all ops, `--device cuda` training, `484fa0e`) done. Step 4 (two-GPU data parallel, `605c383`, 1.66-1.86x on 2xT4) done. Remaining: GPU generation | M2 |
| M8 | FP16 with FP32 master weights, loss scaling; 20–30M SLM on a T4 | Done 2026-12-25: FP16 (2.2x on the 100M preset) and a 30M pipeline pilot on 60M tokens (val 2.41, HumanEval 0%); a data-adequate pilot waits on a larger corpus | M7 |
| M9 | PEFT: SFT, LoRA, RSLoRA, then QLoRA (after quantization), DoRA | **Part 1 done** (`f7b726a`, 222 tests on Kaggle): LoRA, RSLoRA, SFT, finetune/merge CLI. QLoRA and DoRA later | M3, M4 |
| M10 | Inference: top-p, repetition penalty, EOS, streaming, batched KV cache; INT8/INT4 | **Done** (part 1 `0860b6b`; part 2 `f107bdf`, 280 tests on Kaggle): sampling, streaming, batched KV cache; weight-only INT8/INT4 CPU inference (GPT-2 INT4 ppl +11%, decode 3.3-4.7x faster). GPTQ/AWQ later | M3 |
| M11 | Research: MoE, Mamba/SSM (separate family), hybrids, with baselines and multi-seed ablations | Planned | M5, M7 |
| M12 | CLI, serving, conversion, release engineering | Planned | M10 |

## Milestone 1 tasks (from the audit)

| ID | Task | Acceptance |
|---|---|---|
| P1-1 | Autograd version counters | modifying a saved tensor before backward returns an error; audit probe D1 becomes a regression test |
| P0-4 | Non-finite gradient guard | NaN/Inf global norm is reported, and the optimizer step is skipped without touching weights or moments |
| P0-2 | Masked cross-entropy (`ignore_index`) | matches `torch.nn.functional.cross_entropy(ignore_index=…)` in a golden test; gradcheck; all-ignored case defined |
| P1-2 | Shape-checked weight loading | a transposed or wrong-shaped tensor returns an error, never `Ok` and never a panic |
| P1-5 | Empty tensors, checked `numel` | zero-size matmul, softmax and layernorm handled; overflow returns an error |
| P1-4 | Empty special-token validation | `""` rejected with an error; no hang |
| P1-9 | Matmul gradient NaN semantics | NaN in the upstream gradient propagates as in PyTorch; speed impact measured |
| P1-3 | CI blind spots | mandatory golden/tokenizer tests cannot pass by skipping; optional large-checkpoint tests clearly separated; `cargo doc` checked |
