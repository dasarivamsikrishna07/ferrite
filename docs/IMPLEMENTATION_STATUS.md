# Implementation status

What works today, and how it is known. Updated at the end of each milestone, with verified facts
only. Status words: **Verified** (exercised by a test or a reference comparison), **Partial**,
**Missing**, **Blocked by environment** (needs hardware this machine doesn't have).

Hardware for every result here unless stated: Intel i5-1235U laptop (12 threads, firmware-throttled
to about 50% of base clock under all-core load), 16 GB RAM, Intel Iris Xe only (**no NVIDIA GPU**).

Baseline audit: [FERRITE_AUDIT_REPORT.md](FERRITE_AUDIT_REPORT.md) (commit `5e6cc92`).

## Capability matrix

| Area | Feature | Status | Evidence |
|---|---|---|---|
| Tensor | f32 CPU tensors, row-major, `Rc` + `RefCell` storage | Verified | audit §2 |
| Tensor | add, mul (trailing-dim broadcasting) | Verified | golden + gradcheck |
| Tensor | full NumPy broadcasting (add/sub/mul/div), sum/mean/max/argmax over a dim, exp/log/relu/sigmoid/tanh/neg/sqrt, concat, index_select, gather, `matmul_t` | **Verified** (M2, 2026-12-24) | `tests/tensor_engine.rs`, 72 goldens |
| Tensor | empty tensors, checked `numel` | **Verified** (M1) | `tests/edge_cases.rs` |
| Autograd | reverse mode, hand-written backward for every op (M2 ops included) | Verified | 134 golden op cases vs PyTorch (`MANIFEST.txt`); finite-difference gradchecks (worst rel. error 4.84e-5 was measured on the original ops in the audit, not re-measured since M2) |
| Autograd | version counters (stale saved tensors) | **Verified** (M1) | `tests/inplace.rs` |
| NN | GPT-2 (pre-LN, tied head, learned positions) | Verified | `gpt_tiny` golden; GPT-2 124M vs Hugging Face max abs. error 3.929e-4 |
| NN | RMSNorm, RoPE, SiLU/SwiGLU, GQA, no-bias (`Arch`) | Verified (committed in `f5f68b3`) | `llama_tiny` golden (loss 5.617758 matches PyTorch, worst grad error 1.13e-6) |
| NN | Module trait (dotted names), Linear / Embedding / LayerNorm / RMSNorm / GELU and SwiGLU MLP / attention layers, freezing (`freeze`/`unfreeze` by prefix), per-parameter AdamW steps | **Verified** (M3, 2026-12-24) | `tests/modules.rs`, `ferrite-core/tests/freeze.rs` |
| NN | shape-checked weight loading | **Verified** (M1) | `tests/robustness.rs` |
| Training | AdamW, cosine LR with warmup, global-norm clipping | Verified (finite gradients) | AdamW equals `torch.optim.AdamW` after 3 steps (audit probe) |
| Training | non-finite gradient protection | **Verified** (M1) | `ferrite-nn` optim tests |
| Training | bit-identical checkpoint resume | Verified | `tests/checkpoint.rs` |
| Training | masked / ignore-index cross-entropy | **Verified** (M1) | 3 goldens, `tests/cross_entropy_masked.rs` |
| Training | token shards + manifest (`ferrite-data`), deterministic resumable sampler, `ferrite-train` CLI (train-tokenizer, tokenize, inspect, train, generate), gradient accumulation | **Verified** (M4, 2026-12-25) | `ferrite-data/tests`, `ferrite-train/tests` |
| Inference | KV cache, temperature, top-k | Verified | `tests/kv_cache.rs` (bit-identical logits) |
| Inference | top-p, repetition penalty, stop tokens, seeded sampling, streaming, batched generation on a ragged batched KV cache | **Verified** (M10 part 1, 2026-12-25) | `ferrite-nn/tests/generation.rs` (15 tests); batched GPT-2 greedy row equals single-sequence and Hugging Face (16/16 tokens) |
| Inference | INT8 / INT4 weight-only, CPU | **Verified** (M10 part 2, 2026-12-30): per-group symmetric INT8/INT4 (group 32 or 64, f32 scales), AVX2/FMA kernel; logits bit-identical to the dequantized f32 model; `ferrite-train quantize` / `perplexity` / `bench-decode`; GPT-2 INT8 ppl +1.2%, INT4 +11.2%; decode 3.3-4.7x faster than f32. CPU only, no calibration | `ferrite-nn/tests/quant.rs`, `ferrite-core` quant/qgemm tests, `cli_quantize_then_generate_perplexity_and_bench`; see M10 part 2 below |
| Inference | Speculative decoding (batch 1) | **Verified** (2026-12-31): draft proposes k tokens, target verifies in one pass, residual resampling; any f32/INT8/INT4 draft-target mix; greedy output token-identical to the target alone (28/28 measured settings), sampling distribution checked by chi-square. Speed-up on Kaggle CPU at most 1.42x, and slower with a weak draft or a quantized target at large k | `ferrite-nn/tests/speculative.rs` (11), `cli_speculative_generate_and_bench`; see below |
| Tokenizer | GPT-2 byte-level BPE, trainer | Verified locally | 29/29 tiktoken cases, 5,532,654 TinyStories tokens; **skipped on CI** (data not in repo) |
| Tokenizer | empty special token rejected | **Verified** (M1) | `ferrite-tok` trainer tests |
| Tokenizer | extra special tokens at training time (`train-tokenizer --special-tokens`), Ember 16k code tokenizer | **Verified** (2026-12-25) | CLI test; [ember/data-pipeline.md](ember/data-pipeline.md) |
| Backend | CUDA / GPU | **Verified for f32 training** (M7 step 3, 2026-12-25): device tensors in autograd behind the `cuda` feature; forward, backward, clipping and AdamW on the GPU; `ferrite-train train/finetune --device cuda`; checkpoints move between CPU and GPU. Generation is CPU-only. FP16 GEMMs with loss scaling since M8 | `ferrite-core/tests/cuda.rs`, GPU golden run (121/121 eligible cases), see M7 step 2 below |
| Backend | Multi-GPU data parallel (one machine) | **Verified on 2xT4** (M7 step 4, 2026-12-30): `train --devices cuda:0,cuda:1`, one thread per GPU, gradient all-reduce via peer copies or host staging, fp16 overflow skip agreed across replicas, replicas checked bit-identical; 1.66-1.86x tokens/s (80-93% efficiency). Not overlapped with backward; `finetune` single-device | `ferrite-core/tests/ddp.rs`, `ferrite-cuda/tests/peer.rs`, `ferrite-train/tests/ddp.rs`; see M7 step 4 below |
| Evaluation | HumanEval (164) and MBPP sanitized (257), pass@k, sandboxed execution | **Verified** (2026-12-25): `eval/ember_eval` + `eval/ferrite-gen`; canonical solutions 100%, codegen-350M-mono HumanEval pass@1 13.41% (paper 12.76%), Ferrite GPT-2 completions identical to transformers GPT-2 on all 421 problems | [ember/eval.md](ember/eval.md), `eval/results/2026-12-25-kaggle/` |
| Precision | FP16 / mixed precision | **Verified on a T4** (M8, 2026-12-25): `precision = fp16` runs every GPU matmul as an fp16 tensor-core GEMM (`cublasGemmEx`, f32 accumulate) with f32 weights, activations, gradients and optimizer state, plus dynamic loss scaling. 2.2x faster training step on the 100M preset. No bf16 (T4 has none); activations still f32 | `ferrite-cuda/tests/fp16.rs`, `ferrite-core/tests/precision.rs`, `ferrite-nn/tests/amp.rs`, see M8 below |
| PEFT | LoRA and RSLoRA adapters (column blocks for fused qkv), merge/unmerge, adapter-only checkpoints, loss-masked SFT, `ferrite-train finetune` / `merge` | **Verified** (M9 part 1, 2026-12-25) | `ferrite-nn/tests/lora.rs` (13 tests), `ferrite-train/tests/finetune.rs` (3 end-to-end); no PyTorch PEFT golden yet |
| PEFT | QLoRA, DoRA, full fine-tuning | Missing | |
| Quantization | weight-only INT8 / INT4 round-to-nearest (inference) | **Verified** (M10 part 2, 2026-12-30). No GPTQ/AWQ, no activation quantization, no QLoRA | see M10 part 2 below |
| Benchmarks | Ferrite vs Candle / Burn / PyTorch (CPU) | **Verified** (M6, 2026-12-25) | `benchmarks/results/2026-12-25-kaggle-cpu/`; all frameworks reproduce the PyTorch loss to 1.4e-6 or better on shared weights |

## Test suite

| Date | Checkout | Command | Result |
|---|---|---|---|
| 2026-12-24 | audited commit `5e6cc92` (clean worktree) | `cargo test --workspace --release --locked --offline` | 47 passed, 0 failed |
| 2026-12-24 | main checkout (with uncommitted Llama work) | `cargo test --workspace --release --locked --offline` | 60 passed, 0 failed; fmt and clippy `-D warnings` clean |
| 2026-12-24 | M1, committed as `f5f68b3` | same, plus rustdoc `-D warnings` | 104 passed, 1 ignored (GPT-2 weights; passes with `--ignored`) |
| 2026-12-24 | Kaggle T4 machine, `f5f68b3` | same | 104 passed, 1 ignored |
| 2026-12-24 | M2, committed as `9c30e47` | same | 138 passed, 1 ignored |
| 2026-12-25 | M3, committed as `7e59cfd` | same | 160 passed, 1 ignored |
| 2026-12-25 | M4, committed as `586a793` | same | 178 passed, 1 ignored |
| 2026-12-25 | M7 step 1, branch `m7-cuda` at `2114a6f` (laptop, no GPU) | same | **166 passed, 1 ignored** (6 new CPU-side ferrite-cuda tests) |
| 2026-12-25 | Kaggle T4, `2114a6f` | `cargo test -p ferrite-cuda --features cuda --release --locked` | **15 passed** (6 unit + 9 GPU parity) |
| 2026-12-25 | main after merging M4 and M7 step 1 (`8bda294`) | `cargo test --workspace --release --locked --offline` | **184 passed, 1 ignored**; fmt, clippy and rustdoc `-D warnings` clean |
| 2026-12-25 | M10 part 1, `0860b6b` (Kaggle CPU, 4 threads; CI steps mirrored) | `cargo test --workspace --release --locked` | **200 passed, 1 ignored**; GPT-2 weights test run separately: passed (max error 3.815e-4); fmt, clippy, rustdoc `-D warnings` clean |
| 2026-12-25 | M9 part 1 merged with main, `f7b726a` (Kaggle CPU; CI steps mirrored) | `cargo test --workspace --release --locked` | **222 passed, 1 ignored**; fmt, clippy, rustdoc `-D warnings` clean |
| 2026-12-25 | M7 step 2 merged with main, `12d9965` (Kaggle T4) | default `cargo test --workspace --release --locked`; then `--features cuda` for ferrite-cuda / core / nn | **227 passed, 1 ignored** (default); cuda: **23 + 106 + 89 passed, 1 ignored**, 0 failed; clippy and rustdoc clean both ways |
| 2026-12-25 | CPU GEMM (FMA) merged with main, `f605a2e` (Kaggle CPU and T4) | default workspace tests; 1-thread subset; cuda suites | **243 passed, 1 ignored**; 1 thread: 44 passed; cuda: **26 + 122 + 95 + 15 passed, 1 ignored**, 0 failed; GPU golden 134/134 |
| 2026-12-25 | M8 fp16 merged with main, `0181e0c` (T4) and `b09358f` (CPU, docs-only change after `0181e0c`) | default workspace tests; cuda suites | **260 passed, 1 ignored**; cuda: **36 + 127 + 107 + 19 passed, 1 ignored**, 0 failed; GPU golden 134/134 |
| 2026-12-25 | Eval harness merged with main, `c24f88f` (Kaggle CPU) | `ferrite-gen` fmt/clippy/tests, harness unit tests, canonical/empty sanity, Ferrite GPT-2 HumanEval+MBPP | all steps exit 0; canonical 164/164 and 257/257; GPT-2 completions identical to the pre-merge run (421/421) |
| 2026-12-31 | Speculative decoding merged with main, `47d040a` (Kaggle CPU; `041f4f8` after it is docs only) | default workspace tests; fmt, clippy and rustdoc `-D warnings` (default and cuda); ferrite-gen, benchmarks, speculative benches | **302 passed, 1 ignored**, 0 failed; all steps exit 0 |
| 2026-12-30 | M7 step 4 (data parallel) merged with main, `605c383` (Kaggle 2xT4; main after it differs only in docs) | default workspace tests; cuda suites; GPU goldens; fmt, clippy and rustdoc `-D warnings` (default and cuda) | **290 passed, 1 ignored**; cuda: **39 + 143 + 115 + 28 passed, 1 ignored**, 0 failed; goldens 134/134 CPU and 134/134 cuda:0 |
| 2026-12-30 | M10 part 2 (INT8/INT4) merged with main, `f107bdf` (Kaggle CPU; `632b411` after it is docs only) | default workspace tests; fmt, clippy (default and cuda), rustdoc `-D warnings`; ferrite-gen and benchmarks builds | **280 passed, 1 ignored**, 0 failed; all steps exit 0 |
| 2026-12-25 | M7 step 3 merged with main, `484fa0e` (Kaggle T4) | default workspace tests; `--features cuda` for ferrite-cuda / core / nn / train | **232 passed, 1 ignored** (default); cuda: **26 + 111 + 95 + 15 passed, 1 ignored**, 0 failed; GPU golden run 134/134 |

## Completed tasks

### M0: preserve the existing work (2026-12-24)
- **Inspected:** branch `main` at `5e6cc92`. Uncommitted changes: 19 tracked files (+1,623 / −203 lines) and 15 new golden files, plus the experiment in `docs/experiments/` (24 data files, 8 runs in `runs/a01`).
- **Backup outside the repo:** `C:\Users\dasari\audit\backup-m0-2026-12-24\` holds a binary patch (verified to reverse-apply cleanly), copies of all 63 changed or new files, and `runs/a01`. No git state was changed: no commit, stash, reset or clean.
- **Checks:** fmt clean, clippy `-D warnings` clean, 60 tests passed (release).
- **Not done (needs the owner):** committing this work. Nothing is committed or pushed without authorization.

### M1, ferrite-core part (2026-12-24; agent report, lead verification pending)

| Task | Result | Tests |
|---|---|---|
| P1-1 version counters | Ops whose backward reads input values record those inputs' versions. Backward checks the whole graph first, so an error writes no gradients. New `try_backward()` returns `AutogradError::ModifiedInPlace`; `backward()` keeps its signature and panics with the same text. The audit D1 probe now errors instead of giving `dx=[0,0]`. Graph drop is now iterative (a 200,000-node graph used to overflow the stack). | `tests/inplace.rs` (9) |
| P1-5 empty tensors, checked numel | Added `checked_numel`, `try_zeros`, `try_ones`, `try_full`, `try_from_vec` (`ShapeError::Overflow`). Zero-size matmul, softmax, layernorm, rmsnorm, sum, mean and cross-entropy follow torch 2.16 behaviour (each checked against torch). | `tests/edge_cases.rs` (15) |
| P1-9 matmul NaN | Removed the zero-skip in `matmul_grad_w`; a NaN upstream gradient now gives `dW = NaN`, as in torch. Speed: no measurable change on dense shapes (7 interleaved runs each; see table in the agent report), about 6% slower by median on a 50%-zeros shape, which is within the noise. | edge_cases |
| P0-2 masked cross-entropy | `cross_entropy_masked(targets, ignore_index)` takes the mean over kept rows; ignored rows get exactly-zero gradient; all ignored gives NaN loss, as in torch. Bit-identical to `cross_entropy` when nothing is ignored. One documented difference: a NaN logit in an ignored row gives gradient 0 in Ferrite but NaN in torch. | 3 new goldens vs `F.cross_entropy(ignore_index)`; 2 gradchecks; `tests/cross_entropy_masked.rs` (6) |
| P1-3 (core) golden blind spot | `make_golden.py` writes `reference/golden/MANIFEST.txt` (65 cases). `golden.rs` fails on a missing directory or manifest, a listed case that didn't run, an unlisted file, or an absent `grad_*` tensor. Both failure modes were demonstrated, then restored. | golden.rs |
| D12 | Removed the stale "CUDA backend" mention in `ferrite-core/src/lib.rs`. | none |

- **Unchanged numerics:**
  - `gpt_tiny` loss 5.185013 and `llama_tiny` loss 5.617758, both equal to PyTorch.
  - All 62 pre-existing golden files are byte-identical after regenerating.
  - `check_golden.py`: 66 files, 0 failing.
### M1, ferrite-nn / ferrite-tok / CI part (2026-12-24)

| Task | Result | Tests |
|---|---|---|
| P0-4 non-finite gradients | `clip_grad_norm` returns `Result<f32, NonFiniteGrad>` (lists the offending parameters). New `AdamW::step_checked` leaves weights, moments and the step counter untouched on NaN/Inf. `train_char` skips the step, logs it, stores skipped steps in the checkpoint, and has `--max-skips N` (default 10). Finite clipping is bit-identical to before. | 3 in `ferrite-nn` |
| P1-2 shape-checked loading | `load_weights` validates full shape, names, missing and extra tensors before writing anything; a transposed tensor gives `Err` and the model is unchanged. `checkpoint::load` parses once (D13) and validates optimizer moments. `hf.rs` guards `n_head`/`n_embd` = 0. | `tests/robustness.rs` (9) |
| P1-4 special tokens | Empty and duplicate special tokens are rejected in `from_parts`, `from_json` and `train`. `train` returns `Result` (API change); a too-small vocab is now `Err`, not a panic. | 5 in `ferrite-tok` |
| D5 sampler | `top_k = 0` now means no filter (the Hugging Face convention); `temperature <= 0` is greedy. Top-k uses `select_nth_unstable_by` and gives the same output as the old full sort for every k ≥ 1 (300 random cases). | 2 |
| D11, D13 | `train_char` gives a clear error on text under 1,291 characters (the sampling modulo is kept, so E01 stays reproducible). `Gpt::save` is atomic (tmp + rename). | 1 |
| P1-3 CI transparency | GPT-2 tokenizer files made committable, with provenance, SHA-256 and OpenAI's licence (`ferrite-tok/testdata/`). Tests fail when data is missing instead of passing. `gpt2_weights` is `#[ignore]` with a reason. CI adds `--locked`, `cargo doc -D warnings`, checksum verification and a scheduled/manual job that downloads the pinned GPT-2 weights (SHA-256 `248dfc39…a707`) and runs the ignored test. | none |
| docs | The lead fixed 9 rustdoc broken-link warnings in `ferrite-core` (shape notation put in backticks). | `cargo doc -D warnings` |

**M1 verification by the lead (2026-12-24, main checkout, `--locked --offline`):**
- `cargo fmt --check`: clean.
- `cargo clippy --workspace --all-targets --release -- -D warnings`: clean.
- `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps`: clean.
- `cargo test --workspace --release`: **104 passed, 0 failed, 1 ignored**. The ignored test is the 548 MB GPT-2 weights test.
- That test run explicitly with `--ignored`: passes (max abs error 3.929e-4 on both the forward and KV-cache paths; 16/16 greedy tokens identical to Hugging Face).
- `gpt_tiny` and `llama_tiny` both still match PyTorch.

### M2, tensor engine (2026-12-24)

- **New ops:** `sub`, `div`, `sum_dim`, `mean_dim`, `max_dim`, `argmax_dim`, `exp`, `log`, `relu`, `sigmoid`, `tanh`, `neg`, `sqrt`, `Tensor::concat`, `index_select`, `gather` and `matmul_t`. `add` and `mul` now broadcast fully.
- **Gradients:** every new op has a hand-written backward, a gradcheck and PyTorch goldens (72 new; 134 op cases in total).
- **Version counters:** ops whose backward reads their input record the input's version.
- **Bit-identity:** shapes that worked before take the old code path. An agent dumped all 768,151 logits, losses and gradient bits for gpt_tiny, llama_tiny and three larger random models; HEAD and the working tree gave identical results. All 66 pre-existing golden files are byte-identical.
- **Memory** (counting allocator, GPT-2 sizes V=50257, C=768, 256 rows):

| Step | Bytes allocated before → after |
|---|---|
| Tied head forward (no transposed `wte` materialised) | 205.9 → 53.6 MB |
| Tied head backward | 825.8 → 206.6 MB |
| Embedding backward, first call | 309.6 → 155.2 MB |
| Embedding backward, later calls | 155.2 → 0.8 MB |

  - Whole-run peak RSS was not measured.
  - The embedding gradient and the AdamW state stay dense.
- **Lead verification (main checkout, `--locked --offline`):**
  - fmt, clippy `-D warnings` and rustdoc `-D warnings`: clean.
  - `cargo test --workspace --release`: **138 passed, 0 failed, 1 ignored**.
  - The GPT-2 weights test with `--ignored` passes (3.929e-4; 16/16 tokens).
  - `check_golden.py`: 138 files, 0 failing; MANIFEST lists all 137 op files.
  - No pre-existing golden file modified.
- **Known limits:**
  - The new ops have no `try_*` variants; bad shapes panic, as in the existing ops.
  - Shapes outside the old layout use a single-threaded general broadcast loop, whose speed was not measured.
  - Golden files can't encode NaN, so NaN behaviour is covered by Rust tests only.

### M3, module system (2026-12-24)

- **Module trait** (`ferrite-nn/src/module.rs`):
  - One required method, `visit_parameters`; dotted names in a fixed order.
  - Provided methods: `named_parameters`, `parameter_tensors`, `trainable_parameters`, the parameter counts, `freeze(prefix)` and `unfreeze(prefix)`.
  - Prefixes match whole name parts: `h1` matches `h1.*`, not `h10.*`.
- **Layers** (`layers.rs`): `Linear`, `Embedding`, `LayerNorm`, `RmsNorm`, `GeluMlp`, `SwiGluMlp` and `CausalSelfAttention`. `Gpt` and `Block` are now built from them.
- **Freezing:**
  - `Tensor::set_requires_grad`: the flag is shared by clones, and frozen parameters get no gradient and no weight-gradient matmul.
  - AdamW skips frozen parameters and leaves weights, moments and step count untouched. It keeps a per-parameter step count (PyTorch's `state["step"]`), and moments are allocated lazily, so a parameter frozen from the start gets no moment memory.
  - Checkpoints store per-parameter steps only when they differ, so files without freezing are byte-identical to before.
  - Which parameters are frozen is not saved; the caller sets it again.
- **Bit-identity** (agent evidence, `C:\Users\dasari\audit\m3`): six configurations, from tiny to mid, covering GELU and SwiGLU, MHA, GQA and MQA, with and without RoPE and bias. Per configuration, initial weights, logits, losses, all gradients, KV-cache decode, generation and 3+3 AdamW steps across a checkpoint are byte-identical to HEAD. Checkpoints load in both directions between old and new code.
- **Compatibility:**
  - `Gpt` and `Block` method signatures are unchanged.
  - Their public fields now hold layer structs; for example, `model.wte` is an `Embedding`.
  - A parameter that skips a step now uses its own step count for bias correction. This makes no difference when every parameter has a gradient every step.
- **Lead verification (main checkout, `--locked --offline`):**
  - fmt, clippy `-D warnings` and rustdoc `-D warnings`: clean.
  - `cargo test --workspace --release`: **160 passed, 0 failed, 1 ignored**.
  - The GPT-2 weights test with `--ignored` passes (3.929e-4; 16/16 tokens).
- **LoRA groundwork:** a test wraps a `Linear` in a LoRA adapter, freezes the base, and trains only `lora_a` and `lora_b`.
- **For M9:**
  - `Block` holds concrete `Linear`s, so an adapter needs a slot there.
  - `kv_cache.rs` reads layer tensors directly, so it needs adapter support or merged weights.
- **Not done:** train/eval mode (there is no dropout), and storing freezing state in checkpoints.
### M4, data pipeline and training CLI (2026-12-25)

- **`ferrite-data`:**
  - Binary token shards with a 32-byte header (magic `FERRTOK\0`); u16 when the vocabulary is 65,536 or smaller, else u32. Writes are atomic.
  - `manifest.json` records the shard and source SHA-256 hashes, the tokenizer hash, the dtype, the EOS id and the train/val splits.
  - A streaming builder: 64 MiB blocks, rayon encoding, and a configurable document separator.
  - Its SHA-256 is written in pure std, checked against the FIPS vectors and against the published TinyStories hashes.
  - Validation gives clear errors for a wrong hash, dtype, header or tokenizer, or a truncated shard.
- **Sampler:** each row's start is a pure function of `(seed, step, row)`. The state is `{seed, step}`. Windows never cross a shard boundary and every start is reachable. Gradient accumulation doesn't change which windows a step uses.
- **`ferrite-train` CLI:** `train-tokenizer`, `tokenize`, `inspect`, `train` and `generate`; `key = value` config files with flag overrides.
  - The checkpoint stores a trajectory string. Resuming with different settings fails and lists every differing key.
  - Writes `log.csv`, an atomic `best.safetensors` and skips non-finite steps.
- **Evidence:**
  - A run killed at step 6 and resumed produces checkpoints byte-identical to an uninterrupted run (Llama + GQA, accumulation 3), including across NaN-skipped steps.
  - Gradient accumulation of 4×3 rows vs one batch of 12: worst gradient difference 5.96e-8 absolute (GPT-2 arch) and 2.98e-8 (Llama arch).
  - Threads 1, 4 and 12 gave identical checkpoints on one tiny config. This was checked by hand, not in a test.
- **TinyStories V2 (measured on this laptop):**
  - BPE-4096 tokenizer trained on the first 200 MB in 2.4 s.
  - Tokenizing 2,250 MB took 26.6 s (84.5 MB/s), with a 322 MB peak working set.
  - Train: **552,521,065 tokens** (2,717,495 stories). Val: **5,578,016 tokens** (27,630 stories).
  - Bytes per token on the valid file: BPE-4096 4.03, BPE-8192 4.16, GPT-2 4.11.
- **Smoke run:**
  - Model: Llama-style, 6 layers, width 256, 8/4 heads, ctx 256, **5,364,992 params**; 4,096 tokens per step.
  - Val loss 8.386 → 3.990 (step 100) → 3.623 (step 200).
  - **611 tokens/s**, including evaluation (i5-1235U, throttled).
- **Not done:**
  - epoch-style sampling without replacement
  - resuming an interrupted tokenization
  - recording the thread count in the trajectory
  - training-step speed work

### M7 step 1, ferrite-cuda (2026-12-25, branch `m7-cuda`)

- **What:** a new crate, `ferrite-cuda`, using raw `extern "C"` FFI to the CUDA driver API, NVRTC and cuBLAS, with no new dependencies. It provides RAII device buffers, streams and events, eight NVRTC-compiled kernels (add, mul, scale, GELU, SiLU, row softmax, LayerNorm forward, embedding gather) and row-major SGEMM, plain and strided-batched. All GPU code is behind the `cuda` feature. The default build and CI are unchanged apart from the new crate's CPU-side tests.
- **Verified on a Kaggle T4** (notebook `ferrite-m7-cuda` v2, commit `2114a6f`): 9 GPU parity tests pass, with max errors and tolerances in [guide/07-gpu.md §7.1](guide/07-gpu.md). One finding: on 50,304-wide rows the *CPU* softmax is the less accurate side (8.4e-5 relative from an f64 reference, against 2.1e-7 for the GPU), because of its serial f32 sum.
- **Measured:** f32 SGEMM at 4.2–5.0 TFLOP/s (2048³: 4,241 GFLOP/s, against 22 GFLOP/s for Ferrite's CPU kernel on the same 4-vCPU machine) and `add` at 230 GB/s. Softmax and LayerNorm are well below bandwidth (84 and 65 GB/s). Full tables are in §7.1.
- **GPU time used:** three short T4 sessions (a library probe, then two test-and-benchmark runs of about 130 s of script time each), well under 0.5 GPU-hours.
- **Not done:** device tensors in autograd. The design is in [guide/07-gpu.md §7.2](guide/07-gpu.md), marked planned. fp16 is M8.

### CPU GEMM rewrite (2026-12-25, `5bd65be`..`f605a2e`)
- **Design:** one packed, cache-blocked GEMM (Goto/BLIS style; MR 6, NR 16, KC 256, MC 72, NC 4096) behind every f32 matmul kernel, including the transposed-operand gradient kernels (strided packing, no transposed copies). Runtime kernel choice: AVX2+FMA, AVX, or portable Rust. Rayon tasks over row blocks and column slivers.
- **Determinism:** every output element is accumulated in strict k order with the same operation in every code path, so results do not depend on m, the row's position, the thread count or edge tiles (new bit-identity tests). The KV cache's hand-written dot/axpy loops now call the same `kernels::dot` / `axpy` / `dot_rows`, so cached logits stay bit-identical to the full forward.
- **Numerics change:** on x86-64 with FMA, results use fused multiply-add and differ from earlier Ferrite by about 1e-7 (closer to PyTorch: logits max difference 3.3e-7 vs 6.0e-7). Machines without FMA use multiply-then-add; each machine is self-consistent.
- **Measured** (one Kaggle CPU session, Xeon 2.20 GHz, 4 threads, median): SGEMM 2048 old 28.0, new **94.4** GFLOP/s (Candle 101.6, PyTorch 130.5); forward 1,844.9 to **1,193.4** ms (Candle 703.9, PyTorch 390.6); training 351.8 to **536.8** tokens/s (Candle 426.9, PyTorch 2,031.6). Kaggle sessions vary by up to about 20%.
- **Remaining CPU gap** is in non-matmul ops (softmax, normalisation, permute copies).
- **Logs:** `C:\Users\dasari\audit\kaggle\gemm\final\` (benchmarks), `final_merged\` (tests).

### Speculative decoding (2026-12-31, `ember-spec`..`041f4f8`)
- **What:** `ferrite_nn::speculative` (`generate`, `generate_streaming`, `stream`) over `&dyn Decoder`, KV-cache rollback (`KvCache::truncate`, `BatchKvCache::truncate_row`), `GenerateError::VocabMismatch`; `generate --draft F --draft-k N` and `bench-decode --draft` (fails if greedy output ever differs); the draft's tokenizer hash must match the target's.
- **Correctness:** greedy output token-identical to the target alone for every f32/INT8/INT4 pairing, with repetition penalty, stop tokens and past the context window; sampling checked with a chi-square test over 20,000 seeded runs (chi2 54.2, df 63), which rejects the draft's distribution (6,351).
- **Speed** (Kaggle 4 vCPU, Ember 30M pilot target, 40 HumanEval prompts, 128 greedy tokens): best **1.42x** (f32 target, 4-layer INT8 draft, k=6; 44.4 -> 63.0 tok/s). INT8/INT4 targets gain at most 1.10x and lose at k>=4; a weak 2-layer draft is slower everywhere (0.55-0.91x). Acceptance: 4-layer draft 0.77 at k=2, 0.55 at k=6.
- **Why small:** on this CPU a 5-row verification pass costs 2.1-2.6x a single-token step (up to 4.1x for 9 rows quantized), so accepted tokens are not nearly free.
- **Limits:** batch 1 only; no tree/adaptive-k/Medusa; no trained draft for Ember 100M yet; multi-row quantized kernel not optimised. 0.21 T4-hours used (draft training).
- **Logs:** `C:\Users\dasari\audit\kaggle\spec\final\`; details in [guide/04-transformer.md §15](guide/04-transformer.md).

### Ember 100M main run, segments 1-3 (2026-12-30 to 2027-01-02, `34af3c3`, `23905e0`, `01ec1e8`)
- **Config** (`ember/main/ember-100m.conf`, rationale in [ember/main-run.md](ember/main-run.md)): 88,099,584 params (12 layers, 768 wide, GQA 12/4, RMSNorm, RoPE, SwiGLU, tied, vocab 16,384), ctx 1024, 4 x 64 accumulation x 1024 = 262,144 tokens/step, **9,540 steps = 2.50B tokens** (0.86 epoch, no token repeated), lr 6e-4 -> 6e-5 cosine, warmup 300, fp16.
- **Segment 1** on Modal A10G: steps 0-760 (199.2M tokens, 8% of the run), $3.76 of compute (billing report), median 19,069 tokens/s. Survived two laptop network drops and two Modal preemptions by resuming from checkpoints; step 570 was bit-identical in all three launches that reached it.
- **Validation loss** (409,600 fixed val tokens): 9.854 (step 0), 4.003 (190), 2.288 (380), 1.938 (570), **1.809 (760)**. No fp16 overflows, skipped steps or NaN; grad norm 0.30-0.55 after step 450.
- **Segment 2** on Kaggle 2xT4 (2026-12-31, build `23905e0`, 11.1 T4x2-hours): steps 760-2310 (406M tokens), resume checks passed (checkpoint sha256, trajectory and dataset fingerprint; two independent resumes gave identical rows). Val loss 1.794 (780), 1.674 (1140), 1.606 (1520), 1.559 (1900), **1.522 (2280)**; loss scale grew to 131,072, no overflows. Throughput **15,954 tok/s** median for the first 2.5 h (1.64x one T4), then **9,365 tok/s** with both GPUs idle 8-21 min in every 30 (host-side stall, cause not found; next segment copies the data to local disk and logs `vmstat`).
- **Segment 3** on Kaggle 2xT4 (2027-01-01 to 02, about 10.2 T4x2-hours): steps 2310-4530, resume checks passed (smoke reproduced segment 2's rows 2320 and 2330 exactly). Val loss 1.495 (2660), 1.472 (3040), 1.452 (3420), 1.435 (3800), **1.420 (4180)**. Throughput flat at about **16,500 tok/s** median for the whole 10 h. The segment-2 stall was about 11.4 s extra per step; the likely cause is data reads from the gcsfuse-mounted `/kaggle/input` after checkpoint writes evicted it from the page cache (not reproduced in a controlled test). Copying the 6.1 GB dataset to `/dev/shm` removed it.
- **Progress:** step 4,530 of 9,540 (47.5%, 1.19B tokens). From here the remaining segments are chained by the Modal orchestrator `ember-orch` (Modal L40S 4530 -> 7200, then Kaggle 2xT4); see [ember/orchestrator.md](ember/orchestrator.md).
- **Logs:** `C:\Users\dasari\audit\modal\runs\ember-100m-main\`; checkpoint on Modal volume `ember-runs:/ember-100m-main/`.

### M7 step 4, data-parallel training on two GPUs (2026-12-30, `9db7c47`..`605c383`)
- **What:** `ferrite_core::ddp` (`Group`/`Replica` with abortable barriers and a parameter-layout check), a gradient all-reduce in `ferrite-core/src/cuda/ddp.rs` (flat buffer, reduce-scatter then all-gather, summed in rank order; `cuMemcpyPeerAsync` when peer access is available, otherwise driver-staged), and a CPU path (`--devices cpu,cpu`) tested in default CI. `ferrite-train` splits `grad_accum` micro-batches across devices; `devices` is not a trajectory key, so checkpoints move between 1 and 2 GPUs.
- **Safety checks:** fp16 overflow is judged on the summed gradient so every replica skips together; clipping results and a weights/moments fingerprint are compared across replicas.
- **Scaling** (Kaggle 2xT4, fp16, per-GPU 8x512): 30M 1.71-1.86x, 100M 1.66-1.80x (80-93% of the two single-GPU rates). A real 300-step CLI run got 1.51x end to end (evaluation runs on rank 0 only); val loss 5.0399 on 2 GPUs vs 5.0073 on 1.
- **Determinism:** 2 GPUs vs 1 differs by at most 1.2e-7 (fp32) / 5.0e-6 (fp16) on tiny-model checkpoints because the tied embedding gradient is summed in another order; a killed and resumed 2-GPU run is byte-identical.
- **Peer access** on Kaggle T4s depends on the session (PHB topology; false in one session, true in two); numerics are identical either way.
- **Cost:** about 0.97 T4-hours. **Limits:** all-reduce not overlapped with backward, f32 gradient exchange, single machine. Details in [guide/07-gpu.md §7.5](guide/07-gpu.md).
- **Logs:** `C:\Users\dasari\audit\kaggle\ddp\final\` (v9) and `final\earlier\`.

### M5, first small language model on TinyStories (2026-12-25 to 30)
- **Model:** Llama-style (RMSNorm, RoPE, SwiGLU, GQA 8/4 heads), 6 layers, width 256, ctx 256, BPE-4096, **5,364,992 params**. AdamW, lr 1e-3 cosine to 1e-4, warmup 200, weight decay 0.1, clip 1.0, seed 1337.
- **Run:** 6,000 steps x 8,192 tokens (batch 8 x 4 accumulation x 256) = **49.2M tokens**, about 0.09 of one pass over the 552.5M-token train split. CPU only (i5-1235U, 12 threads), ~470-720 tokens/s while training. Binary built from the main working tree on top of `e3df2fe`. Stopped at step 1500 and resumed from `ckpt.safetensors` (a detached runner); the laptop also slept from 2026-12-25 23:12 to 2026-12-30 11:04 and the process carried on after waking.
- **Validation loss** (20 eval batches every 250 steps): 8.383 (step 0), 2.284 (1000), 2.027 (2000), 1.902 (3000), 1.808 (4000), **1.7102 at step 6000** (best, still falling), so **perplexity 5.53** per BPE-4096 token. Final train loss 1.636. Single seed.
- **Samples:** grammatical, on-topic children's stories with named characters and dialogue, plus some lapses in logic (e.g. "Mia and Mrs. Fox" after naming the toy "Mr. Fox"). See [experiments/02-tinystories-m5/samples.txt](experiments/02-tinystories-m5/samples.txt).
- **Files:** raw `log.csv`, `run.txt` and `samples.txt` in [experiments/02-tinystories-m5/](experiments/02-tinystories-m5/); checkpoint `best.safetensors` (21.5 MB, sha256 `eb28604b698edb9e...`) kept off-repo in `C:\Users\dasari\audit\data\tinystories\runs\m5-5m\`.
- **Limits:** one seed, no comparison with the published TinyStories models (different tokenizer, so losses are not comparable), under 0.1 epoch.

### M10 part 2, weight-only INT8 / INT4 (2026-12-30, `ab017e7`..`632b411`)
- **Format:** symmetric per-group, s = amax/qmax, round to nearest; INT4 packed two per byte; f32 scales; group 32 (default) or 64. Block linears and the tied embedding/LM head are quantized (head INT8 by default, `--head-bits 8|4|32`); biases, norms, wpe and the KV cache stay f32. Ordinary safetensors file with `format=ferrite-quant` metadata; no silent fallback.
- **Kernel:** `ferrite-core/src/kernels/qgemm.rs`, 16-row panels, AVX2/FMA tile picked at run time, plus FMA-scalar and portable paths. Same multiply-add order as the GEMM, so quantized logits are bit-identical to the dequantized f32 model (tested exactly).
- **GPT-2 124M**, WikiText-2 test, 32,736 scored tokens: f32 **31.822** (HF transformers 31.822 on the same windows), INT8 32.204 (+1.2%, 136 MiB), INT4 g32 35.377 (+11.2%, 95.5 MiB), INT4 g64 37.413; INT4 head breaks it (898.85).
- **Ember 30M pilot**, 65,408 val tokens: f32 10.8009, INT8 10.7995, INT4 10.9332 (22.8 MiB vs 120 MiB).
- **Decode speed** (Kaggle 4 vCPU, batch 1, greedy, 128 new tokens): GPT-2 15.1 -> 51.4 (INT8) / 52.3 (INT4) tok/s; Ember-100M shape 17.8 -> 80.1 / 83.1 tok/s. Shared vCPUs vary by up to ~15% run to run. Prefill is not faster.
- **Also fixed:** config quoted values keep spaces and escapes, and round-trip through `run.txt`.
- **Limits:** weight-only, CPU only, no calibration, INT4 barely faster than INT8 on 4 threads, LoRA/fine-tuning of quantized models refused. Details in [guide/04-transformer.md §14](guide/04-transformer.md).
- **Logs:** `C:\Users\dasari\audit\kaggle\quant\final\` (run `f107bdf`) and `final\eval-run-84cca17\` (speed table).

### Ember corpus, starcoderdata Python (2026-12-30, `b003c3e`)
- **Source:** `bigcode/starcoderdata` `python/` @ `9fc30b57`, files `train-00000`..`train-00010-of-00059` (11 files, 4.32 GB parquet, sha256 recorded and checked against the Hub). Built on Modal CPU (the Kaggle secret is not passed to API-pushed kernels).
- **Filtering:** 2,398,869 files read; quality filters (size, line length, alphanumeric and non-ASCII fractions, auto-generated) keep 2,297,819; decontamination against HumanEval and MBPP removes 345 files (49 of 421 problems matched, 13-gram rule with a threshold); exact dedupe 389 and MinHash near-dedupe 1,028 more. 2,296,057 files, 10.1 GB kept.
- **Tokens:** **2,910,738,080 train** and 14,579,194 val (repository-disjoint, 0.5%), same `ember-code-16k` tokenizer (0.288 tokens/byte), 30 u16 shards; verified with `ferrite-train inspect`. Private Kaggle dataset `ember-starcoder-py-tok16k` and Modal volume `ember-data`.
- **Cost:** $0.55 of Modal free credit (including a failed run and 5.9 GB egress to Kaggle).
- **Details:** [ember/data-starcoder.md](ember/data-starcoder.md); logs `C:\Users\dasari\audit\kaggle\databig\final\`.

### Modal GPU runner (2026-12-30, `d134a1e`)
- **What:** `ember/modal/app.py` (Modal app `ember-ferrite`): CUDA 13.0.2 image built from a `git archive` of a pinned commit, volumes `ember-data` and `ember-runs`, functions `build_check`, `bench_suite`, resumable `train` (continues from `<run>/ckpt.safetensors`), `fetch_run`; every launch has a timeout and is refused if its worst case would exceed `MODAL_BUDGET_USD`. `ember/modal/pull_kaggle.py` (Kaggle dataset to volume) is written but not yet run.
- **Measured** (fp16): CUDA suites on a Modal T4 289 passed, 0 failed. 100M batch 8: T4 12,478 tokens/s, A10G 24,269 (batch 16: 26,278, 82.4M tokens per dollar); 30M batch 16: A10G 55,932. Resume after a stop at step 100 verified. L4 containers never started in two attempts.
- **Cost:** $0.1171 of free credit for all testing (Modal billing report). About 1.75-1.9B tokens of 100M training fit in the remaining $23 on an A10G.
- **Details:** [ember/modal.md](ember/modal.md); ledger `C:\Users\dasari\audit\modal\ledger.csv`.

### Ember 30M pilot (2026-12-25, `830cf3d`..`3e021bf`)
- **Run:** 31.5M params (8 layers, 512 wide, 8q/4kv heads, ctx 512, vocab 16,384), fp16 on one Kaggle T4, batch 16 x 512, 7,350 steps = 60.2M tokens (3.71 epochs of `ember-smol-tokens`), lr 1e-3 cosine to 1e-4. Median 26,288 tokens/s (24,264 including evals), 2,486 s of training, about 0.8 T4 session-hours in total.
- **Loss:** val 9.809 (step 0), 2.856 (1 epoch), 2.547 (2), 2.427 (3), best **2.4055** at step 7,000; the train/val gap grew to 0.57. One fp16 overflow step was skipped (scale 524,288 to 262,144).
- **Eval** (greedy, CPU): HumanEval 0/164 (verbatim and stripped prompts), MBPP 0/257, as expected for 16M unique tokens; canonical sanity 100%. The end-to-end path train, checkpoint, `ferrite-gen --ckpt`, evaluate works.
- **Findings:** unique data is the limit (the corpus is about 11 T4-minutes per epoch); CPU generation for this model ran at 5.4-13.4 new tokens/s because prompt plus 512 new tokens overflows ctx 512 and re-prefills (not yet measured separately); `sample_prompt` values lose trailing spaces (`TrainConfig::set` trims).
- **Details:** [ember/pilot.md](ember/pilot.md); logs `C:\Users\dasari\audit\kaggle\pilot\final\`.

### Ember eval harness (2026-12-25, `3331bd0`..`c24f88f`)
- **What:** `python -m ember_eval fetch|sanity|gen-hf|evaluate` plus `eval/ferrite-gen`, a separate Cargo workspace (like `benchmarks/`) that generates from a ferrite-train checkpoint or HF GPT-2 with batched KV-cache decoding and per-problem stop sequences. Datasets pinned: `openai/openai_humaneval` @ `7dce6050`, `google-research-datasets/mbpp` sanitized @ `4bb6404f`, with parquet sha256 recorded. Unbiased pass@k; one subprocess per sample with timeout and rlimits; refuses to run without `EMBER_EVAL_SANDBOX=1`.
- **Validation (Kaggle):** canonical solutions 100% on both, empty completions 0%. `Salesforce/codegen-350M-mono` HumanEval n=20, T=0.2: pass@1 13.41%, pass@10 20.96% (paper: 12.76% / 23.11% at n=200, best temperature); greedy MBPP 23.35%. `bigcode/tiny_starcoder_py` greedy HumanEval (stripped prompt) 9.15% (model card 7.84%). GPT-2 0% on both, through Ferrite and through transformers, with identical completions.
- **Limits:** Kaggle forbids `unshare`, so no network isolation beyond the session; `ferrite-gen` is CPU-only (about 25 new tokens/s at batch 8 for GPT-2); MBPP uses a zero-shot prompt (not comparable with 3-shot numbers). HumanEval and MBPP must be removed from Ember's training data before any score is published.
- **Logs:** `eval/results/2026-12-25-kaggle/` (in the repo) and `C:\Users\dasari\audit\kaggle\eval\merged-cpu\` (re-check after merging main).

### M8, fp16 mixed precision (2026-12-25, `940c790`..`b09358f`)
- **Design:** a per-thread `MatmulPrecision` switch (default F32, bit-identical to before). With F16, every GPU `matmul`/`matmul_t` (forward and both backward GEMMs) converts f32 operands to fp16 (NVRTC kernel, round-to-nearest-even) and calls `cublasGemmEx` with f32 accumulation and f32 output. Weights, activations, gradients, AdamW state, softmax, norms and reductions stay f32.
- **Loss scaling:** `ferrite_nn::LossScaler`, start 2^16, halve and skip on a non-finite step, double after 2000 clean steps, range [1, 2^24]. `ferrite-train` keys `precision`, `loss_scale_init`, `loss_scale_growth`; scaler state is checkpointed and kill-and-resume is bit-identical on CPU and GPU. `finetune` is fp32-only.
- **Accuracy:** GPU fp16 conversion is bit-identical to the host reference (1.1M values). PyTorch goldens with fp16 GEMMs: gpt_tiny loss 5.185081 vs 5.185013, llama_tiny 5.618433 vs 5.617758 (tolerance 1e-2). On Ember data (30M shape, 300 steps) fp16 and fp32 validation loss differ by at most 0.053 (step 300: 5.4243 vs 5.4529, one run each).
- **Measured on a T4** (`bench_train_step`, median of 10 steps):

| Config | Batch x ctx | f32 tokens/s | fp16 tokens/s | Speed-up |
|---|---|---|---|---|
| M5 5.36M | 8x4 accum x 256 | 55,002 | 75,759 | 1.38x |
| 30M | 8 x 512 | 13,521 | 26,095 | 1.93x |
| 100M (88.1M) | 8 x 512 | 5,228 | **11,502** | **2.20x** |
| 100M | 12 x 512 | 4,598 | 10,503 | 2.28x |

  Layer GEMMs alone reach 17-28 TFLOP/s in fp16 (4.0-5.9x f32); head-dim-64 attention GEMMs gain only 1.2-2.0x. Max batch for 100M is still 12 x 512 (16 runs out of memory): fp16 buys speed, not memory.
- **Implication for Ember:** 1B tokens at 100M is about 24 T4-hours of step time in fp16 (about 53 in f32).
- **Not done:** fp16 activation storage, fused elementwise kernels (most of the remaining step time, estimated), data parallelism across the second T4.
- **Logs:** `C:\Users\dasari\audit\kaggle\m8\final\` (T4 tests and benchmarks) and `final\cpu_run_b09358f\` (default tests).

### M7 step 3, GPU training (2026-12-25, `e7e1c34`..`484fa0e`)
- **Optimizer on the device:** fused AdamW kernel (bit-identical to the CPU loop over 7 steps, including frozen parameters and skipped gradients), moments on the parameter's device, global-norm clipping and non-finite refusal with one f64 read-back per step.
- **Remaining ops:** max_dim, argmax_dim, index_select, gather on the GPU; golden run now 134/134 on cuda:0.
- **CLI:** `device` config key / `--device cpu|cuda|cuda:N` for `train` and `finetune`; not a trajectory key, so a run can resume on the other device. GPU kill-and-resume is bit-identical. Samples and `generate` run on the CPU. Out-of-memory errors now report the requested size and free memory.
- **Measured on a T4** (Llama-style, f32, median of 10 steps):

| Config | Params | Batch x ctx | Step | Tokens/s | GPU memory |
|---|---|---|---|---|---|
| M5 | 5.36M | 8x4 accum x 256 | 147.8 ms | 55,432 | 1.0 GB |
| 30M (8L, 512 wide, vocab 16k) | 31.5M | 8 x 512 | 292.5 ms | 14,003 | 5.3 GB |
| 100M (12L, 768 wide, 12h/4kv, vocab 16k) | 88.1M | 8 x 512 | 753.3 ms | 5,437 | 10.4 GB |
| 100M | 88.1M | 12 x 512 | 1,248.8 ms | 4,920 | 14.4 GB (batch 16 does not fit) |

  Same-session CPU (4 vCPUs): M5 485 tokens/s (T4 is 114x faster), 30M 87 tokens/s (161x). The step-2 bench model's full step fell from 979 ms to 68.1 ms. A 200-step CLI run with `--device cuda` took 31.8 s (validation loss 8.356 to 4.204).
- **Implication for Ember:** f32 SGEMM without tensor cores reaches about 2.9 TFLOP/s on the 100M model, about 19.6M tokens per T4-hour, so 1B tokens would need about 51 T4-hours. FP16 with loss scaling (M8) is the next speed-up.
- **Logs:** `C:\Users\dasari\audit\kaggle\m7c\final\` (benchmarks) and `final_merged\` (tests).

### Ember data, first corpus and code tokenizer (2026-12-25, `73df33a`..`f3540c3`)
- **Source:** `bigcode/the-stack-smol` `data/python/data.json`, commit `4a6938ce`, 86,969,704 bytes, sha256 `9c40af89...4d12`.
- **Filtering** (Kaggle CPU): 10,000 files / 80.9 MB to 9,336 files / 59.8 MB (auto-generated files are the largest drop, 364; MinHash near-dedupe removed 53). Validation split by repository (no repo in both splits): 187 files, 1.10 MB.
- **Tokenizer:** byte-level BPE, 16,384 tokens (`ember-code-16k.json`, sha256 `0eee8445...dcd4`): `<|endoftext|>` plus three reserved FIM tokens. Validation tokens per byte: GPT-2 0.4572, 8k 0.3047, **16k 0.2885**, 32k 0.2789. A newline plus up to 32 spaces is one token; whitespace is 8.9% of tokens (GPT-2: 39.5%).
- **Shards:** 16,246,565 train and 317,652 validation tokens (u16), verified with `inspect`; byte-identical across two runs. Private Kaggle dataset `ember-smol-tokens`.
- **Assessment:** 16M tokens is enough to shake out GPU training and evaluation, not for a meaningful pilot (a 20-30M model wants 400-600M tokens). The full run needs about 2-3B tokens (7-10 GB of filtered Python); the 2.9B-token starcoderdata corpus below (2026-12-30) supersedes it for the main run.
- Tests: 228 passed on Kaggle (CI steps mirrored).

### M7 step 2, device tensors in autograd (2026-12-25, `846325a`..`b94aade`)
- **Design:** `Device` (`Cpu` / `Cuda(i)`) in ferrite-core behind the `cuda` feature; tensor data and gradients live on either device. `to(device)` is a differentiable copy; `move_to` moves leaves (and their gradients) in place; mixing devices in one op panics (no implicit copies). Per-thread runtime per device: stream, cuBLAS handle, NVRTC module, caching allocator. Default builds are unchanged (`to(Cuda)` returns `DeviceError::NotCompiled`).
- **GPU forward and backward:** add/sub/mul/div with broadcasting, scale, exp, log, relu, sigmoid, tanh, neg, sqrt, gelu, silu, sum/mean (all and by dim), matmul and matmul_t (cuBLAS), permute, reshape, narrow, concat, repeat_interleave, softmax, causal softmax, layernorm, rmsnorm, rope, embedding (deterministic backward), cross-entropy (plain and masked), `to`. 27 new NVRTC kernels, compiled with `--fmad=false` to match CPU rounding.
- **Not on the GPU yet:** max_dim, argmax_dim, index_select, gather (panic with the op name). AdamW and gradient clipping run on the host (weights and gradients cross PCIe every step). KV-cache generation, checkpoint and adapter save/load, and the train/finetune CLIs are CPU-only.
- **Correctness on a T4:** 121 of 134 PyTorch golden op cases run on cuda:0 and all match (the other 13 use the ops above). gpt_tiny loss 5.185013 and llama_tiny loss 5.617758 equal PyTorch, worst gradient error 9.1e-7 relative to tensor max. LoRA on the GPU matches the CPU (worst gradient error 2.6e-6).
- **Measured** (T4 vs Kaggle CPU, 6 layers, C=384, vocab 50,304, batch 4x256, medians): GPT-2 arch (30.1M params) forward+backward 145 ms vs 9,479 ms, full step 994 ms vs 10,123 ms (10.2x); Llama arch (28.8M) 139 ms vs 8,861 ms, full step 941 ms vs 9,489 ms (10.1x). The host-side optimizer takes about 840 ms of the GPU step, so moving AdamW and clipping to the GPU (kernels exist and are tested) is the next step.
- **Logs:** `C:\Users\dasari\audit\kaggle\m7b\final_merged\`. About 1.1 T4 GPU-hours used for the whole step.

### M9 part 1, LoRA and SFT (2026-12-25, `461a97d`..`f7b726a`)
- **Adapters** (`ferrite-nn/src/lora.rs`): `LoraConfig` (rank, alpha, dropout, RSLoRA scaling alpha/sqrt(r), targets, seed). B starts at zero, so the adapted model equals the base at step 0 (bit-identical logits, tested for GPT-2, Llama and GQA). Targets `q,k,v,qkv,o,fc,gate,up,down` and groups `attn,mlp,all`; q/k/v adapt column blocks of the fused qkv matrix. `Gpt::add_lora` freezes every base parameter; only adapters reach AdamW.
- **Merge and files:** merge/unmerge into base weights (merged equals unmerged within rel 1e-5), adapter-only safetensors with optional AdamW state (round trip bit-identical), `remove_lora(merge)` for a plain checkpoint. KV cache and batched KV cache apply unmerged adapters.
- **SFT** (`sft.rs`): prompt and padding positions masked with `IGNORE_INDEX`; `Gpt::loss_masked` equals a manual loss over the supervised subset.
- **CLI:** `ferrite-train finetune` (JSONL prompt/response data, ferrite or Hugging Face GPT-2 base, resumable bit-identically), `ferrite-train merge`, `generate --adapter`. Toy end-to-end run: validation loss 7.497 to 4.830 in 16 steps.
- **Limits:** no PyTorch PEFT golden (adapter math checked by hand values and finite differences instead); no QLoRA/DoRA, no example packing, no full fine-tuning; fine-tuning quality on a real task not yet measured.
- **Logs:** `C:\Users\dasari\audit\kaggle\m9\final\`. Guide: `docs/guide/10-peft.md`.

### M6, CPU benchmark harness (2026-12-25)
- **Harness:** `benchmarks/` is a separate Cargo workspace (excluded from the main one) with Ferrite, Candle 0.11.1 and Burn 0.22.1 (Flex and NdArray backends) binaries, `pytorch_bench.py` (torch 2.11.0+cpu) and a driver `run_all.py` that writes raw JSON, `results.json` and `summary.md`.
- **Setup:** one Kaggle CPU session (Xeon @ 2.20 GHz, 4 vCPUs, AVX2/FMA), 4 threads for every framework. GPT-2-style model, 6 layers, width 256, 8 heads, ctx 256, vocab 4096, batch 8 (5,853,184 parameters), f32. Every framework loads the same safetensors weights and token batch.
- **Correctness:** forward loss matches PyTorch (8.370071) within 9.5e-7 everywhere; the first 5 AdamW training losses match within 1.4e-6.
- **Results (median):**

| | Ferrite | Candle | Burn Flex | Burn NdArray | PyTorch |
|---|---|---|---|---|---|
| SGEMM 2048³, GFLOP/s | 29.8 | 109.1 | 96.9 | 98.3 | 129.2 |
| Forward B=8 T=256, ms | 1,766.9 | 659.4 | 1,162.9 | 1,198.0 | 379.5 |
| Training, tokens/s | 363 | 448 | 669 | 492 | 2,036 |
| Peak memory, training, MiB | 1,018 | 1,710 | 865 | 923 | 906 |

- **Reading:** Ferrite is slowest on this box. Its matmul runs at 23–32% of the others' GFLOP/s, which explains most of the forward gap; in training it is 1.23x behind Candle. Faster matmul kernels (packing, register-blocked SIMD micro-kernels) are the clear next performance task. Best-effort PyTorch with fused attention (separate table in the summary): forward 290.1 ms, training 2,041 tokens/s.
- **Caveat:** Kaggle sessions vary by about 20% (an earlier discarded run measured different absolute numbers), so compare numbers only within one run.

### M10 part 1, inference (2026-12-25, `1ed3861`..`0860b6b`)
- **Sampling** (`ferrite-nn/src/sampling.rs`): `SamplingConfig` (temperature, top-k, top-p, repetition penalty, max new tokens, stop tokens, seed) with validation. Order follows Hugging Face: penalty, greedy if temperature <= 0, top-k, temperature, top-p, draw. Seeded xorshift RNG, values pinned by a test.
- **Generation** (`generation.rs`): streaming iterator (`Gpt::stream`), callback streaming, `FinishReason::{Stop, Length}`, typed `GenerateError` instead of panics. The old `Gpt::generate` keeps its signature and reproduces the previous token sequence exactly (tested).
- **Batching** (`kv_cache/batch.rs`): `BatchKvCache` is one cache per row (ragged, no padding), matmuls batched across rows, attention per row. Batched logits equal single-sequence logits within 1e-6.
- **CLI:** `ferrite-train generate` gains `--top-p`, `--repetition-penalty`, `--stop-ids`, `--stream`, `--prompt-file`. Default flags give the previous output.
- **Measured** (Kaggle CPU, 4 threads, random weights, greedy, identical tokens asserted): 11.0M model, 8 sequences x 128 tokens: 95.9 tok/s one at a time vs 344.2 tok/s batched (3.59x). GPT-2-small shape, 8 x 32: 14.3 vs 39.6 tok/s (2.77x). KV cache vs full recompute, 11.0M model: 5.3 vs 88.6 tok/s (16.6x).
- **Limits:** no paged memory (each row reserves a full context); attention not batched; past `ctx_len` the window is re-prefilled each step; `--stream` only for a single prompt; no quantization yet.
- **Logs:** `C:\Users\dasari\audit\kaggle\m10\final\`.

### Kaggle T4 environment check (2026-12-24)

This was a private Kaggle script run (`ferrite-smoke-test`, account `vamsikrishna00007`) with the T4 accelerator, at commit `f5f68b3`. It used only the CPU, because Ferrite has no GPU backend yet. The run's purpose was to record the GPU target for M7.

| Item | Measured |
|---|---|
| GPU | 2 × Tesla T4, 15,360 MiB each, compute capability 7.5 |
| Driver | 580.178.04 |
| CUDA toolkit | `nvcc` 13.0 (V13.0.88); `libcublas`/`libcublasLt` 13.1.1.3, `libcudart` 13.0.96 and `libnvrtc` 13.0.88 present in `/usr/local/cuda/lib64` |
| CPU / RAM | 4 vCPU Intel Xeon @ 2.00 GHz, 31 GB |
| OS / Rust | Ubuntu 24.04.5; rustup stable `rustc 1.101.0` |
| Ferrite | `cargo test --workspace --release`: **104 passed, 0 failed, 1 ignored**. The build plus tests took 184 s, and the whole script ran in 199 s. |

An earlier run on a different, unverified account got no GPU and no internet. GPU and internet access need a phone-verified account.

- **Not taken on yet:** D14 (a second backward call still accumulates silently; the gradcheck tolerance of 2e-2 is loose) and D9 (safetensors parsing can panic on malformed input).
