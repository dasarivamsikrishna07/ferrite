# Ferrite technical audit

- **Audited code:** commit `5e6cc92` ("Golden test: skip files with no op"), checked out as a clean worktree at `C:\Users\dasari\audit\ferrite-head`. Nothing in it was modified.
- **Also reviewed, separately:** uncommitted work in the main checkout (`git diff 5e6cc92` plus untracked golden files, `docs/experiments/`, `runs/a01`). It is labelled **in-progress, not on GitHub** wherever it comes up (§N).
- **Date:** 2026-12-24.
- **Machine:** Intel i5-1235U (2P+8E cores, 12 threads), 16 GB RAM, Intel Iris Xe iGPU only (`Get-CimInstance Win32_VideoController` → `Intel(R) Iris(R) Xe Graphics`). There is no NVIDIA GPU. The CPU is firmware-throttled to about 50 % of base clock under all-core load, so every multi-threaded number below is noisy and lower than the silicon's potential.
- **Toolchain:** rustc 1.100.1 / cargo 1.100.1 (stable-x86_64-pc-windows-gnu). Torch 2.16.0+cpu was in the reference venv.
- **Build hygiene:** every cargo command used `--locked --offline --target-dir C:\Users\dasari\audit\target` (or `target-main` for the main checkout). Scratch code lives only in `C:\Users\dasari\audit\probes`.

Status vocabulary: **Verified** (traced and exercised by a test or probe I ran, or by a reference comparison), **Implemented, unverified**, **Partial**, **Stub**, **Missing**, **Blocked by environment**.

---

## 0. Commands run and their results (verbatim summaries)

| Command (worktree @5e6cc92) | Result |
|---|---|
| `cargo fmt --all -- --check` | exit 0, no diff |
| `cargo check --workspace --locked --offline` | exit 0, no warnings |
| `cargo clippy --workspace --all-targets --locked --offline` | exit 0, **0 warnings** |
| `cargo clippy --workspace --all-targets --release -- -D warnings` (CI form) | exit 0 |
| `cargo test --workspace --locked --offline` (debug profile, opt-level 2) | exit 0, **47 passed, 0 failed, 0 ignored** (165 s incl. build) |
| `cargo test --workspace --release --locked --offline` | exit 0, **47 passed, 0 failed, 0 ignored** (270 s incl. build) |
| `cargo test -p ferrite-core --release -- --nocapture` | "45 golden cases matched PyTorch"; gradcheck worst rel err 4.84e-5 (attention) |
| `FERRITE_GPT2_WEIGHTS=<main>/ferrite-nn/testdata/gpt2/model.safetensors cargo test -p ferrite-nn --release --test gpt2_weights -- --nocapture` | **pass.** Loaded in 1.3 s. forward max abs err vs HF 3.929e-4, KV-cache 3.929e-4 (allowed 1.2e-3 + 1e-5·\|x\|), 16/16 greedy tokens identical. Peak working set 1,018 MB |
| `cargo doc --workspace --no-deps` | builds; **7 rustdoc warnings** in ferrite-core (unescaped `[V, C]` shape text read as intra-doc links, e.g. `ops.rs:593`) |

Per-binary counts: core golden 1, gradcheck 10; nn checkpoint 2, gpt 5, gpt2_weights 1, hf_loader 4, kv_cache 4; tok unit 5, gpt2 5, properties 2, trainer 7; doctest 1.

**Important caveat on those 47 passes.** In the worktree (which matches CI), `ferrite-tok/tests/gpt2.rs` (5 tests) and `ferrite-nn/tests/gpt2_weights.rs` (1 test) **skip and report "ok"**. The files they need are gitignored: `ferrite-tok/testdata/gpt2/` and the 548 MB weights file. Their 0.00 s runtimes confirm the skip. So on GitHub CI the claims "the tokenizer is GPT-2's tokenizer" and "runs GPT-2 124M" are never exercised. I verified both by other routes: the probe below for the tokenizer, and the env-var run above for the weights.

| Command (main checkout, in-progress) | Result |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo clippy --workspace --all-targets` | exit 0, 0 warnings |
| `cargo test --workspace --release -- --test-threads 2` | exit 0, **60 passed**. 59 golden cases; `llama_tiny` loss 5.617758 vs PyTorch 5.617758, worst grad err 1.13e-6. Here the GPT-2 weights and tokenizer tests actually ran, because the data files are present locally |

---

## A. Executive summary

**Maturity.** Ferrite is a carefully built, well-verified **educational-grade CPU reference engine**, specialised to one architecture: GPT-2, plus Llama-style switches that exist only in the uncommitted in-progress work. It is not yet a general framework. It is also not yet a system that can pretrain a useful small LM in practical time.

**What genuinely works (Verified).**
- Forward and backward for every op it has, against PyTorch: 45 golden cases (59 in-progress) and finite differences.
- Whole-model GPT-2 loss and gradients against PyTorch (`gpt_tiny`).
- OpenAI GPT-2 124M loads and matches Hugging Face logits to 3.9e-4.
- KV-cache decoding equals the full forward.
- AdamW, checked here against `torch.optim.AdamW` to the last f32 bit.
- Bit-identical checkpoint resume.
- A byte-level BPE tokenizer that reproduces GPT-2/tiktoken ids exactly (29/29 cases; 338,025 tokens on TinyShakespeare; 5,532,654 tokens on TinyStories-valid, equal to the README figure).
- A deterministic BPE trainer: identical merges with 12 threads and with 1 thread.
- Clean `fmt`/`clippy` and zero `unsafe`.

**What is incomplete or missing.**
- No general broadcasting: suffix only, no size-1 dims.
- No axis reductions, sub/div/exp/log/relu/sigmoid/tanh ops, or standalone log-softmax.
- No dtype other than f32 and no device abstraction: **no GPU code at all**.
- No `Module`/parameter abstraction and no dropout.
- No loss masking or padding (`cross_entropy` has no ignore-index).
- No BPE data pipeline: the only trainer is a character-level example.
- No gradient-accumulation API and no mixed precision.
- No top-p, repetition penalty, EOS stop, or batched generation.
- No PEFT of any kind and no quantization.

**Biggest risks.**
1. **Performance.** A GPT-2 124M training step on this laptop runs at **22–23 tokens/s** (measured) with a 2.9 GB peak at T=256. CPU pretraining beyond about 1–10M parameters is not realistic. Everything in the roadmap from Stage C on depends on a CUDA backend that does not exist. The tensor design (`Rc<RefCell<Vec<f32>>>`, eager copies) has no seam for one yet.
2. **Silent-wrong-answer hazards in the autograd core.** There are no version counters: mutating a leaf between forward and backward silently produces wrong gradients, which the probe confirms. NaN gradients pass through clipping into AdamW unnoticed. `matmul_grad_w` drops NaN/Inf where an activation is exactly 0.
3. **Test gating.** The two strongest end-to-end claims are skipped in CI, and the golden harness skips silently when its inputs are absent.

**Overall.** For its stated scope (a from-scratch, PyTorch-verified GPT-2 on CPU) the quality is high and the README claims I checked are honest. One exception: `ferrite-core/src/lib.rs:10` refers to "the CUDA backend", which does not exist. As a foundation for "Ember" (100M+ parameters trained on T4s) it is at Stage A of 7. The next real milestone is a device-aware storage layer plus a CUDA matmul. It is not more CPU features.

---

## B. Architecture

### B.1 Crates and responsibilities (as built)

| Crate | Files | Responsibility | Deps |
|---|---|---|---|
| `ferrite-core` | `tensor.rs` (Tensor node, grad mode, backward/topo sort, RNG), `ops.rs` (Op enum + forward ops + hand-written backward), `kernels.rs` (plain-slice CPU kernels, rayon), `safetensors.rs` (F32-only reader/writer) | Tensor + reverse-mode autograd | rayon, serde_json |
| `ferrite-nn` | `gpt.rs` (Config, Block, Gpt: init, params, forward, loss, sampling, save/load), `kv_cache.rs` (autograd-free inference path), `hf.rs` (HF GPT-2 loader), `optim.rs` (AdamW, clip, cosine LR), `checkpoint.rs` (atomic weights+moments+step+rng) | Model, optimizer, checkpoints, inference | ferrite-core, rayon, serde_json; dev: ferrite-tok |
| `ferrite-tok` | `lib.rs` (Tokenizer, Encoder, BPE merge loop), `pretok.rs` (hand scanner equal to the GPT-2 regex, special-token split), `train.rs` (incremental BPE trainer), `io.rs` (GPT-2 files + ferrite-tok JSON), `bytes.rs`, `fxhash.rs` | Tokenizer | serde_json, rayon, fancy-regex |
| `reference/` | Python: golden generator, HF cross-check | Test oracle | torch, transformers |

**Where the pieces live:**
- Tensor: `ferrite-core/src/tensor.rs`
- Autograd: `tensor.rs:189-245` plus `ops.rs:97-257`
- Layers: no layer types exist; attention, MLP and norms are inlined in `ferrite-nn/src/gpt.rs:175-223`
- Transformer: `gpt.rs`
- Tokenizer: `ferrite-tok`
- Training: `ferrite-nn/examples/train_char.rs` plus `optim.rs`
- Inference: `gpt.rs:237-294` and `kv_cache.rs`
- Checkpoints: `checkpoint.rs` and `Gpt::save`/`load_weights`

**Missing at the architecture level:**
- a `Module`/`Parameter` abstraction
- a device/dtype layer
- a data crate
- a CLI/binary crate
- a bench crate

### B.2 Existing architecture (Mermaid)

```mermaid
graph LR
  subgraph ferrite-tok
    PT[pretok.rs<br/>GPT-2 scanner + specials] --> ENC[lib.rs Tokenizer/Encoder<br/>BPE merge loop]
    TR[train.rs<br/>incremental BPE trainer] --> ENC
    IO[io.rs<br/>vocab.json+merges.txt / JSON] --> ENC
  end
  subgraph ferrite-core
    T[tensor.rs<br/>Rc&lt;Inner&gt;: RefCell&lt;Vec&lt;f32&gt;&gt;, grad, Op<br/>backward + topo sort, no_grad] --> OPS[ops.rs<br/>Op enum: 15 ops<br/>forward + backward]
    OPS --> K[kernels.rs<br/>matmul i-k-j, softmax, LN,<br/>permute, rayon for_rows]
    ST[safetensors.rs<br/>F32 only]
  end
  subgraph ferrite-nn
    G[gpt.rs<br/>Config, Gpt, forward, loss,<br/>sample, generate] --> OPS
    KV[kv_cache.rs<br/>autograd-free decode] --> K
    HF[hf.rs<br/>HF GPT-2 loader] --> ST
    OPT[optim.rs<br/>AdamW, clip, cosine]
    CK[checkpoint.rs<br/>atomic save/resume] --> ST
    G --> KV
  end
  EX[examples/train_char.rs<br/>char-level data + loop] --> G
  EX --> OPT
  EX --> CK
  ENC -. dev-dependency only .-> G
  REF[reference/*.py<br/>PyTorch golden files] -. tests .-> OPS
  REF -. tests .-> G
```

Note that the tokenizer is not wired into any training path. It is used only by the GPT-2 example and test.

### B.3 Recommended architecture (grown from this repo, no rewrite)

```mermaid
graph LR
  core[ferrite-core<br/>Tensor = Rc&lt;Node&gt; + Storage enum<br/>DType f32/f16/bf16, version counters] --> cpu[backend: cpu<br/>today's kernels.rs]
  core --> cuda[ferrite-cuda<br/>cudarc + cuBLAS(Lt), NVRTC kernels]
  nn[ferrite-nn<br/>Module trait, Linear/Embedding/Norm/Attention,<br/>Arch configs, LoRA wrapper] --> core
  data[ferrite-data<br/>tokenize→u16/u32 shards, packing,<br/>loader, val split, manifest] --> tok[ferrite-tok]
  train[ferrite-train / CLI<br/>config file, loop, grad accum,<br/>AMP+loss scale, eval, ckpt] --> nn
  train --> data
  infer[ferrite-infer<br/>sampler (top-p, rep. penalty, EOS),<br/>batched KV cache] --> nn
  bench[ferrite-bench<br/>harness, JSON results] --> core
  bench --> nn
```

---

## C. Feature matrix

Priorities: P0 = blocks correctness or the next stage, through P5 = nice-to-have.

| Feature | Status | Evidence | Tests | Problems | Priority |
|---|---|---|---|---|---|
| Contiguous f32 storage, shapes | Verified | `tensor.rs:34-47` | all | f32 only; `numel` product can overflow (D3) | P2 |
| Strides / non-contiguous views | Missing (by design) | `lib.rs:8-9`: "ops that rearrange memory copy" | n/a | every permute/narrow/reshape/transpose copies (`ops.rs:444,471,486`) | P3 |
| Indexing / slicing | Partial | only `narrow` (`ops.rs:478`) | gradcheck `narrow` | no gather/index_select/concat/stack/split | P2 |
| Broadcasting | Partial | `check_broadcast` `ops.rs:273-280`: suffix only | golden add/mul bcast | `[3,4]+[1,4]`, `[3,4]+[3,1]`, `[2,1,4]+[2,3,4]` panic (probe) | P2 |
| reshape / transpose / permute | Verified | `ops.rs:429-475`, kernels `permute` | golden + gradcheck | always copies | P3 |
| matmul (2-D, batched, shared W) | Verified | `kernels.rs:66-221` | golden ×6, gradcheck ×4, probe vs f64 (max rel err ≤1.5e-6 up to 1023×769×257) | panics on m=0 or n=0 (D2); no batch broadcast; no 1-D; NaN masking in dW (D6) | P1 |
| Elementwise add/mul/scale, GELU | Verified | `ops.rs:341-386,561` | golden + gradcheck | no sub/div/exp/log/relu/sigmoid/tanh/pow | P2 |
| SiLU, RMSNorm, RoPE, repeat_interleave | Verified (**in-progress only**) | main-checkout `ops.rs` diff | 14 new golden + gradchecks pass | not on GitHub | P1 |
| Reductions | Partial | `sum`/`mean` over **all** elements only (`ops.rs:504-516`) | golden | no axis reductions, max, argmax, var | P1 |
| Softmax / causal softmax | Verified | `ops.rs:519-558`, `kernels.rs:22-32` | golden incl. +1000 offsets | no additive/padding mask; NaN on all -inf or +inf rows, same as PyTorch | P2 |
| log-softmax | Missing (fused only inside CE) | `ops.rs:618-649` | — | — | P3 |
| LayerNorm | Verified | `ops.rs:567-591`, backward `294-336` | golden incl. near-constant rows | panics on C=0 (divide by zero `ops.rs:573`) | P3 |
| Embedding | Verified | `ops.rs:594-615` | golden incl. repeated ids | backward allocates a dense V×C gradient per call (154 MB for GPT-2) | P2 |
| Cross-entropy | Verified | `ops.rs:618-649` | golden incl. large logits | no ignore_index/mask/weights/label smoothing; N=0 → NaN; serial | **P0 for SFT** |
| dtypes f16/bf16/int8 | Missing | `Inner.data: RefCell<Vec<f32>>` | — | blocks AMP and quantization | P0 (GPU) |
| rayon CPU parallelism | Implemented (measured) | `kernels.rs:7,130-136,213-219,224-243` | — | many backward kernels serial (layernorm, softmax, add/mul, CE, permute) | P2 |
| Explicit SIMD | Missing | relies on autovectorisation + `target-cpu=native` (`.cargo/config.toml`) | — | — | P4 |
| Thread safety | Limited | `Tensor(Rc<Inner>)`, `RefCell` ⇒ `!Send`/`!Sync` | — | no data-parallel, no multi-request serving | P3 |
| Autograd graph, topo, accumulation | Verified | `tensor.rs:189-245` (iterative DFS; 20k-deep test) | gradcheck, golden, gpt_tiny | backward twice silently accumulates (graph is always retained); intermediate grads freed | P3 |
| no_grad / detach | Verified | `tensor.rs:13-32,171` | probe | — | — |
| In-place safety (version counter) | Missing | `update_data` `tensor.rs:167` | probe shows silent wrong grad | D1 | **P1** |
| Freeze parameters | Partial (workaround) | swap a field for `.detach()`; AdamW skips `grad()==None` (`optim.rs:48`) | probe: 24/28 params updated, frozen unchanged | no API; `requires_grad` cannot be turned off | P1 |
| Module / parameter registry | Missing | `Gpt::parameters` hand-listed (`gpt.rs:142-168`) | — | blocks LoRA and other architectures | P1 |
| Init (GPT-2 scheme) | Verified | `gpt.rs:102-139` | gpt_tiny (weights replaced), overfit test | — | — |
| Dropout | Missing | — | — | — | P3 |
| MHA causal attention | Verified | `gpt.rs:206-223` | golden attention, gpt_tiny, GPT-2 124M | materialises full T×T scores (no flash/tiling) | P2 |
| GQA / RoPE / SwiGLU / RMSNorm / no-bias | Verified (**in-progress only**) | main checkout `gpt.rs` `Arch` | `llama_tiny` vs PyTorch, KV-cache tests for 4 arch combos | not committed | P1 |
| Weight tying | Verified | `gpt.rs:201-202` | gpt_tiny, GPT-2 | transposes all of `wte` every forward (D-perf) | P2 |
| GPT-2 HF weight loading | Verified | `hf.rs:78-172` | real 124M run (above) | silently ignores an untied `lm_head.weight` (`hf.rs:35`) | P3 |
| Param counting | Verified | `Config::num_params`, test 124,439,808 | ✓ | — | — |
| State dict save/load | Verified | `Gpt::save/load_weights` (`gpt.rs:296-316`) | checkpoint round-trip | numel-only check accepts transposed tensors (D4); `assert` instead of Err | P1 |
| AdamW | **Verified vs torch** | `optim.rs:14-93` | probe vs torch 2.16 AdamW: identical f32 after 3 steps | no per-group config (decay is chosen by `ndim>=2` only) | — |
| Grad clipping | Verified (finite case) | `optim.rs:97-113` | used in tests | NaN norm passes through (D7) | P1 |
| LR warmup+cosine | Verified | `optim.rs:116-125` | `lr_schedule_shape` | — | — |
| Gradient accumulation | Partial | grads accumulate into leaves, so it works manually with `scale(1/N)` | none | no API, no test | P1 |
| Mixed precision | Missing | — | — | — | P0 (GPU) |
| Checkpoint save/resume (weights+moments+step+rng) | Verified | `checkpoint.rs` | `resume_is_bit_identical` | reads file twice (`checkpoint.rs:67-68`); `best.safetensors` not atomic | P3 |
| Seeds / determinism | Verified (CPU) | xorshift RNGs; no parallel float reductions | resume test, trainer determinism probe | — | — |
| Data loading | Partial | char-level only, `train_char.rs:85-90` | none | whole file in RAM, random windows, no BPE shards/JSONL/streaming | **P0 for SLM** |
| Train/val split | Partial | contiguous 90/10 (`train_char.rs:89`), 8 fixed val batches | none | tiny noisy val estimate | P1 |
| Eval loop | Partial | mean loss over 8 batches | — | no perplexity over full val, no downstream evals | P2 |
| Greedy / temperature / top-k | Verified | `gpt.rs:72-96` | kv_cache tests, GPT-2 greedy | `top_k=0` ⇒ greedy (D5); full O(V log V) sort per token | P2 |
| top-p, repetition penalty, EOS stop, stop strings | Missing | — | — | — | P2 |
| KV cache | Verified | `kv_cache.rs` | 4 tests + GPT-2 | single sequence, f32, no paging/batching | P2 |
| Batched inference | Missing | — | — | — | P3 |
| Byte-level BPE encode/decode | **Verified** | `ferrite-tok/src/lib.rs` | probe: 29/29 tiktoken cases, JSON round-trip, TinyShakespeare round-trip | CI skips GPT-2 tests (files gitignored) | P1 (CI) |
| Pre-tokenizer vs GPT-2 regex | Verified | `pretok.rs` | 20,000-case property test vs fancy-regex | — | — |
| BPE trainer | Verified | `train.rs` | 7 tests; probe: identical merges at 12 vs 1 thread | empty special token ⇒ infinite loop (D8) | P1 |
| Special tokens | Verified (non-empty) | `pretok.rs:260-297` | tests | empty string hangs (D8) | P1 |
| Unknown tokens | n/a (byte-level) | every byte has an id (`lib.rs:113`) | — | decode of unknown id ⇒ Err | — |
| CUDA backend | **Missing** | no CUDA code; only a doc mention at `ferrite-core/src/lib.rs:10` | — | also **Blocked by environment** (no NVIDIA GPU) | **P0** |
| LoRA / QLoRA / DoRA / AdaLoRA / rsLoRA / IA3 / prefix | Missing | — | — | — | P2–P4 |
| Quantization | Missing | — | — | — | P4 |
| Bench harness | Partial | `bench_matmul`, `bench_generate`, `bench_gpt2` examples | — | no warmup in bench_matmul, mean only, no JSON output, no comparison baselines | P2 |
| CI | Implemented | `.github/workflows/ci.yml`: fmt, clippy -D warnings, release tests | — | skips GPT-2 weights and tokenizer exactness; no MSRV job; no doc job | P1 |
| `unsafe` | None | `grep unsafe` = 0 hits | — | — | — |

---

## D. Critical bugs and defects

No bug was found that makes the **GPT-2 forward/backward/training math wrong in normal use**. Everything below is a robustness gap, a silent-failure hazard, or an API trap. Severity is calibrated to impact on the stated roadmap.

### D1 — High: no in-place/version check; stale data gives silent wrong gradients
- **Where:** `ferrite-core/src/tensor.rs:167` `Tensor::update_data`. Ops store input *handles*, not snapshots (`ops.rs:11-75`). Backward reads the inputs' current data, e.g. `ops.rs:138-157`, where MatMul backward reads `b.data()`.
- **Repro (probe "in-place update between forward and backward"):** `x=[1,1]`, `w=[3,4]ᵀ`, `y=(x@w).sum()`, then `w.update_data(|d| d.fill(0))`, then `y.backward()`.
- **Expected:** `dx=[3,4]` or an error (PyTorch raises "modified by an inplace operation").
- **Actual:** `dx=[0,0]`, no error.
- **Why it matters:** an optimizer step, gradient-accumulation bug, or EMA update placed before backward corrupts training silently. This will get much more likely with LoRA merge/unmerge and gradient accumulation.
- **Fix:** add a `version: Cell<u64>` to `Inner`, bump it in `update_data`/`set_grad`, record versions in `Op` at forward time, and assert in `Op::backward`.

### D2 — Medium: empty dimensions panic in core kernels
- **Where:**
  - `kernels.rs:121,127` `chunks_mut(ROWS * n)` and `kernels.rs:131-135` `chunks_mut(m * n)`
  - `kernels.rs:226,230` `for_rows` with `width == 0`
  - `ops.rs:573` `x.len() / c`
- **Repro (probes):**
  - `[0,3]@[3,4]` → `PANIC: chunk size must be non-zero`
  - `[2,3]@[3,0]` → same
  - `softmax([2,0])` → same
  - `layernorm([2,0])` → `attempt to divide by zero`
- **Expected:** empty outputs, as in PyTorch.
- **Also:** `mean([0])` = NaN, and `cross_entropy` on an `[0,V]` tensor = NaN (`ops.rs:639` divides by n=0).
- **Fix:** early-return empty results when `numel==0`; assert `n>0` in `cross_entropy`.

### D3 — Medium: element-count overflow breaks the shape/data invariant
- **Where:** `tensor.rs:263-265` `numel = shape.iter().product()`, unchecked.
- **Repro:** `Tensor::zeros(&[1<<32, 1<<32])` in release → shape `[4294967296, 4294967296]`, `numel()=0`, data length 0.
- **Expected:** panic or error.
- **Actual:** a tensor whose shape and data disagree. Later indexing panics (memory-safe, because Rust bounds-checks), but the error appears far from the cause.
- **Fix:** `checked_mul` fold in `numel`.

### D4 — Medium: `load_weights` checks element count, not shape, and panics instead of returning Err
- **Where:** `ferrite-nn/src/gpt.rs:312` `assert_eq!(v.len(), t.numel())`.
- **Repro (probe):** save a model with `h0.attn.qkv.w` transposed to `[3C, C]`, then `load_weights` into a `[C, 3C]` model → `Ok(())`.
- **Expected:** a shape-mismatch `Err`. The weights load scrambled with no complaint. A numel mismatch panics instead of returning `Err`.
- **In-progress:** turns the numel panic into an `Err` and adds a `model_config` check, but **still compares only numel**.
- **Fix:** compare `SafeTensors.tensors[name].0` (shape) to `t.shape()`.

### D5 — Medium: `top_k = 0` silently means greedy; full-vocab sort every token
- **Where:** `gpt.rs:75` `idx.truncate(top_k.max(1))`; `gpt.rs:74` full `sort_by` over V.
- **Repro (probe):** `generate(p, 12, temperature=1.0, top_k=0, seed)` gives tokens identical to greedy.
- **Expected:** the common convention (HF, llama.cpp) treats 0 as "disabled" (sample from the full distribution).
- **Fix:** `top_k == 0 ⇒ V`; use `select_nth_unstable_by` (O(V)) for top-k. Add top-p.

### D6 — Low/Medium: `matmul_grad_w` skips exact-zero activations, hiding NaN/Inf
- **Where:** `kernels.rs:203-205` `if av == 0.0 { continue; }`.
- **Repro (probe):** `a=[0,1]ᵀ`, `w=[[1]]`, upstream grad `[NaN, 0]` → `dW=[0.0]` (IEEE and PyTorch give NaN); `da=[NaN, 0]`.
- **Impact:** divergence detection is weakened. ReLU-style sparse activations will change which NaNs surface. Timing becomes data-dependent.
- **Fix:** remove the shortcut, or keep it only behind a proven-finite fast path.

### D7 — Medium: non-finite gradients go straight into AdamW
- **Where:** `optim.rs:104` `if norm > max_norm` is false for NaN; `optim.rs:48-63` applies the update; `train_char.rs:218-221` has no finite check.
- **Repro (probe):** grad `[NaN, 1]` → `clip_grad_norm` returns NaN and leaves grads unchanged. The next `step` writes NaN into the weights and both moments, permanently.
- **Fix:** return non-finite status from `clip_grad_norm`; skip the step and log it. This is mandatory before fp16 work (loss scaling needs exactly this path).

### D8 — Medium: an empty special token hangs the tokenizer
- **Where:** `ferrite-tok/src/pretok.rs:275` `rest.find("")` returns `Some(0)` and `rest` never advances. `Tokenizer::from_parts` (`lib.rs:139-144`) and `train` (`train.rs:80-90`) accept `""`.
- **Repro (probe `hang`):** `ferrite_tok::train(&["hello"], 258, &[""])` was still running after 10 s.
- **Impact:** `encode` on such a tokenizer would push special ids forever, so memory grows without bound.
- **Fix:** reject empty special tokens in `from_parts` and `train_with_stats`.

### D9 — Low: malformed safetensors can panic instead of returning `Err`
- **Where:** `ferrite-core/src/safetensors.rs:89-92` indexes `off[0]`, `off[1]` unchecked. `:84,:90-91` use `unwrap_or(0)`, so non-integer shapes or offsets are silently coerced.
- **Repro (probe):** `"data_offsets":[0]` → `PANIC: index out of bounds: the len is 1 but the index is 1`.
- **Fix:** validate the array length; reject non-integer values; check that offsets are contiguous and non-overlapping.

### D10 — Medium (process): verification tests pass silently when inputs are missing
- **Where:**
  - `ferrite-core/tests/golden.rs:151-157` returns OK if `reference/golden` is missing, and never asserts `checked > 0`
  - `golden.rs:190-192` `continue`s on a missing `grad_*` tensor
  - `ferrite-nn/tests/gpt.rs:35-38`
  - `ferrite-nn/tests/gpt2_weights.rs:38-46`
  - `ferrite-tok/tests/common/mod.rs:77-89`
- **Impact:** on CI, 6 of the 47 tests (the GPT-2 tokenizer and GPT-2 weights tests) are no-ops. The "Verified" claims for those features depend on someone running them locally.
- **Fix:** assert a minimum golden count. Commit the tokenizer vocab files (1.5 MB, MIT-compatible OpenAI release) or cache-download them in CI. Mark heavy tests `#[ignore]` and run them in a scheduled job, instead of silently passing.

### D11 — Low: the `train_char` sampler underflows on short text, and a position is never sampled
- **Where:** `ferrite-nn/examples/train_char.rs:46` `src.len() - T - 1`. The validation split needs more than 129 characters, so files under about 1.3 kB panic (debug) or wrap (release). The exclusive modulo also never samples the last start position.
- **Fix:** guard the length; use `% (src.len() - T)`.

### D12 — Low: stale documentation claim of a CUDA backend
- **Where:** `ferrite-core/src/lib.rs:10`: "the CPU engine is the reference the CUDA backend is tested against". No CUDA code exists. The README roadmap correctly lists it as unchecked.

### D13 — Low: checkpoint I/O inefficiency and a non-atomic `best.safetensors`
- **Where:** `checkpoint.rs:67-68` reads the whole file twice. `Gpt::save` → `safetensors::save` → `fs::write` (`safetensors.rs:158`) is not atomic, and `train_char.rs:241` uses it for `best.safetensors`. The safetensors loader holds file bytes plus decoded copies, and `hf.rs:50` plus `tensor.rs:94` copy again: 1.0 GB peak to load a 548 MB GPT-2 file (measured).

### D14 — Info (semantics to document)
- `backward()` twice on the same graph silently accumulates (probe: `[2,4] → [4,8]`), because the graph is always retained.
- Calling `backward()` on an untracked output is a silent no-op.
- `requires_grad()` copies the data (`tensor.rs:94`).
- `gradcheck` uses h=1e-2 in f32 with a **2e-2 relative tolerance** (`gradcheck.rs:23,41`). Achieved errors are about 5e-5, so the threshold is 400× looser than needed and would let a 1 % backward bug through. Golden files are the stronger check.

---

## E. Numerical correctness

| Check | Reference | Tolerance | Result |
|---|---|---|---|
| 45 op cases (add/mul/matmul/transpose/reshape/sum/mean/softmax/gelu/layernorm/embedding/cross-entropy/causal attention), forward and every input grad | PyTorch, generated by `reference/make_golden.py` | per-file: 10× PyTorch's own f32-vs-f64 error (`GOLDEN_FORMAT.md`) | all pass; worst error/allowed 0.24 (layernorm_near_constant grads) |
| Finite differences, 26 input checks over 10 tests | central difference, h=1e-2 | rel 2e-2 (loose, D14) | worst 4.84e-5 (attention k) |
| matmul fwd/dA/dW, incl. parallel branches and odd sizes (probe) | f64 naive | n/a | max error / max\|ref\| ≤ 1.47e-6 at [1023×769]@[769×257]; ≤ 4.5e-7 otherwise |
| `gpt_tiny` whole model, loss and all param grads | PyTorch | loss 1e-5 abs; grads 1e-4 relative to tensor max | loss 5.185013 = 5.185013; worst grad 1.45e-6 |
| GPT-2 124M logits, 17-token prompt, full forward and KV cache | HF `GPT2LMHeadModel` (golden file) | 1.2e-3 + 1e-5·\|x\| | max 3.929e-4; 16/16 greedy tokens equal |
| KV cache vs full forward (3 schedules, 2 widths) | ferrite's own forward | 1e-5 relative | pass |
| AdamW, 3 steps, decay on a 2-D param only | `torch.optim.AdamW` 2.16 | exact print | p `[0.48254338, -0.9934983, 1.9739023]`, b `[0.2294994, -0.73843426]`; identical to torch's f32 values |
| Tokenizer | tiktoken (`expected_gpt2.json`) | exact | 29/29, decode round-trips; TinyShakespeare 338,025 tokens (round trip exact) |
| In-progress: RMSNorm, SiLU, RoPE, repeat_interleave, GQA (14 golden + 7 gradchecks); `llama_tiny` whole model | PyTorch | as above | all pass; `llama_tiny` loss 5.617758 = 5.617758, grad 1.13e-6 |

**Edge behaviour measured (probes):**
- softmax of a row of all `-inf`, or containing `+inf` or NaN → all NaN. This matches PyTorch, but it means user-supplied masks are impossible to express safely: there is no masked-softmax API.
- `cross_entropy` with a `+inf` logit → NaN.
- GELU backward at \|x\|=1e20 → NaN, from `0·inf` in `ops.rs:291`. Irrelevant in practice.
- LayerNorm on a constant row gives y=0 and finite (large) dx, which is mathematically correct.

**Not verified:** reductions over large tensors in f32 beyond the golden "big" cases (sum/mean accumulate in f64, `ops.rs:505,510`); long-sequence attention numerics (T=1024 is covered only by the 17-token GPT-2 prompt); training-curve parity with PyTorch over many steps (no test compares a multi-step loss curve against a PyTorch run).

---

## F. Performance and memory (measured only)

Settings for every row: worktree release build with `target-cpu=native` (repo `.cargo/config.toml`), Windows 11, i5-1235U, 12 rayon threads unless stated, run on battery/AC as found. The CPU is throttled to about 50 % of base clock under all-core load. Results vary ±30 % run to run, as the repeats show.

| What | Command | Reps | Result |
|---|---|---|---|
| matmul fwd+dA+dW (mean of 10 inner iterations, no warmup, includes `sum()` and alloc) | `target\release\examples\bench_matmul.exe` | 3 runs | [2048×128]@[128×384]: 13.2 / 18.1 / 19.3 ms → 45.7 / 33.3 / 31.3 GFLOP/s. [2048×128]@[128×512]: 44.4 / 33.6 / 34.1. [2048×512]@[512×128]: 28.4 / 21.7 / 30.1. [2048×128]@[128×108]: 19.4 / 7.1 / 17.9 |
| same, `RAYON_NUM_THREADS=1` | same | 1 run | 16.8 / 17.0 / 15.4 / 12.3 GFLOP/s → 12 threads give only about 2–2.7× over 1 thread |
| char model training step, 0.818 M params, B=16 T=128 (`train_char` architecture), phases | probe `ferrite-probes bench` (native) | 2 runs × 7 timed (2 warmup), median (min–max) | forward+loss 305.6 ms (258–321) / 255.9 (182–300); **backward 797.2 (749–852) / 827.9 (488–874)**; clip+AdamW+zero 18.5 / 17.2; total 1,105.6 / 1,102.7 ms ⇒ **1,852–1,857 tokens/s** |
| `train_char` end-to-end on TinyShakespeare, 40 steps, eval every 10 | `train_char.exe <tinyshakespeare> --steps 40 --eval-every 10 --ckpt-every 1000 --out audit\probes\runs\bench-char` | 1 | reported 1,257–1,416 tok/s (includes eval time); peak working set **279 MB** |
| GPT-2 124M (vocab 50,257) **training step**, B=1 T=256 | probe `ferrite-probes gpt2step 256` | 2 steps | fwd 3.32 / 2.96 s, bwd 6.14 / 6.40 s, AdamW 2.22 / 1.97 s, total 11.68 / 11.33 s ⇒ **22–23 tokens/s**; peak working set **2,940 MB** |
| GPT-2 124M load + 17-token forward + KV prefill (the test) | gpt2_weights test | 1 | load 1.3 s; peak working set 1,018 MB |
| GPT-2 124M greedy decode, 60 tokens, 5-token prompt | `generate_gpt2.exe "The meaning of life is" --tokens 60 --temperature 0` | 3 | 12.7 / 13.4 / 13.1 tokens/s (incl. prefill); load 1.1–1.3 s |
| KV cache vs uncached, 11.0 M params (6L, 384, ctx 512), 256 greedy tokens | `bench_generate.exe` | 3 | cached 95.5 / 101.0 / 88.6 tok/s; uncached 6.4 / 6.2 / 6.4 tok/s; **13.9–16.3× speed-up**, identical tokens |
| GPT-2 tokenizer encode, TinyStories-valid 22.50 MB | `bench_gpt2.exe <tinystories-valid.txt> <gpt2 dir>` | 2 | 1 thread 38.3 / 38.6 MB/s; 12 threads 188.0 / 206.4 MB/s; 5,532,654 tokens (README says 154 MB/s, so this measured faster) |
| GPT-2 tokenizer, TinyShakespeare 1.1 MB, cold cache, 1 thread | probe | 1 | 29.7 MB/s |
| BPE training, TinyShakespeare, 2,000 merges | probe | 1 | 0.05 s (identical merges at 1 thread) |

**What the measurements imply:**
- On this laptop Ferrite reaches about 10–45 GFLOP/s on matmul. A tuned BLAS or oneDNN on the same CPU would typically be several times faster (**estimate; not measured**, see §I).
- Backward costs **about 3× forward** (expected about 2×).
- CPU pretraining of GPT-2 124M on 2.5 B tokens at 22 tok/s would take about 3.6 years. Even a 10 M model would take weeks per billion tokens. **This is arithmetic from measured throughput, not a separate measurement.**

**Hypotheses for the slow backward and the high memory (not measured; profile before acting):**
1. Several backward kernels are single-threaded loops: Add/Mul broadcast reduction (`ops.rs:99-122`), softmax (`ops.rs:194-207`), LayerNorm (`ops.rs:294-336`), permute (`kernels.rs:256`), cross-entropy, and the dense embedding grad (`ops.rs:222-236`).
2. `matmul_grad_a`/`matmul_grad_w` allocate and transpose full copies of `w` and `a` on every call (`kernels.rs:156-167,188-197`).
3. The forward transposes the entire tied `wte` (`gpt.rs:202`): 154 MB for GPT-2, every step. Backward permutes it back.
4. Every `reshape` copies (`ops.rs:471`). Softmax keeps a second copy of its output (`ops.rs:548`). Cross-entropy keeps a full `probs` buffer.

---

## G. GPU / T4 readiness

**Status: Missing in code; Blocked by environment for testing.** There are no CUDA, cudarc, cuBLAS, wgpu or OpenCL dependencies, no device type, and no kernels. The machine has only an Intel iGPU, so nothing CUDA can be run or verified here.

**Why it is not a small add-on:**
- `Inner.data` is a `RefCell<Vec<f32>>` (`tensor.rs:37`).
- Every `Op::backward` reads host slices directly (`ops.rs:97-257`).
- The KV-cache path borrows host data through `Tensor::data()`.

A backend needs:
1. A `Storage` enum (`Cpu(Vec<f32>)`, `Cuda(CudaSlice<T>)`) plus a `DType`, behind the existing `Tensor` API.
2. A backend trait implemented by today's `kernels.rs`, so it remains the CPU reference and the oracle for the GPU path.
3. cudarc: device memory, a caching allocator, streams, explicit synchronisation for timing and errors.
4. cuBLAS/cuBLASLt `GemmEx` for all matmuls (strided-batched for attention).
5. NVRTC or PTX kernels for softmax, causal softmax, LayerNorm/RMSNorm (fwd/bwd), GELU/SiLU, embedding backward (atomics or sort-based), fused cross-entropy, AdamW, and the global-norm reduction.
6. A device-to-host copy only for `item()` and logging.

**T4-specific constraints** (hardware facts from NVIDIA specs, not measured here): Turing sm_75, 16 GB GDDR6 at about 320 GB/s, about 65 TFLOPS FP16 tensor-core (FP32 accumulate), about 8 TFLOPS FP32, **no BF16 tensor cores**. FlashAttention-2 does not support Turing, so plan a tiled or FA1-style or memory-efficient attention kernel of your own. Training therefore means **FP16 compute + FP32 master weights + dynamic loss scaling**, and that loss-scaling path requires the non-finite-gradient handling from D7. Memory for 124M parameters with AdamW in mixed precision is about 2 GB for weights, grads and states before activations, so it fits on one T4. Activation checkpointing is not needed at T=1024 with small micro-batches (**estimate**).

**What is needed per target:**

| Target | Status | Needed |
|---|---|---|
| CPU FP32 | exists | perf work (§F hypotheses) |
| CUDA FP32 | missing | storage/device layer, cuBLAS SGEMM, elementwise/norm/softmax/CE/AdamW kernels, parity tests vs CPU |
| CUDA FP16 AMP | missing | the above + fp16 storage, cublasGemmEx with tensor ops, fp32 master copy, loss scaler with overflow skip |
| Quantized inference (int8/4-bit) | missing | dtype + packed storage, dequant-matmul kernels (CPU first), GGUF/AWQ-style loaders optional |

---

## H. Fine-tuning readiness

| Mode | Status | Evidence / gap |
|---|---|---|
| Full fine-tune of GPT-2 124M | Implemented, unverified as a workflow | `from_hf_gpt2` returns trainable leaves (`hf.rs:50`), so loss → backward → AdamW works mechanically. No BPE dataset pipeline, no loss masking, and 22 tok/s on this CPU |
| SFT (prompt/response masking, padding, chat template) | Missing | `cross_entropy` (`ops.rs:618`) has no ignore index or weights; no attention padding mask; no batching of variable lengths |
| Freeze base, train adapters | Partial | probe: replacing fields with `.detach()` freezes them (24/28 params updated, frozen unchanged). No `requires_grad_(false)` and no named-module API. AdamW still allocates moments for frozen tensors (`optim.rs:31-34`) |
| LoRA | Missing | all needed ops exist (matmul, add, scale), but there is no Linear abstraction to wrap. The weights are raw fields of `Block`. Needs a `Linear { w, b, lora: Option<(A,B,α/r)> }` |
| rsLoRA | Missing | LoRA plus a scale of α/√r: trivial once LoRA exists |
| DoRA | Missing | needs a per-column norm of W+BA, i.e. axis reductions (missing) |
| AdaLoRA | Missing | SVD-style parametrisation and rank pruning: needs axis ops and masking |
| IA3 | Missing | elementwise scaling vectors: `mul` broadcast suffices once a Module layer exists |
| Prompt / prefix tuning | Missing | needs concat along T and KV-prefix injection into attention |
| QLoRA | Missing | needs a 4-bit NF4 dtype, double quantization, and a dequant-on-the-fly matmul. On T4 this also needs the CUDA backend |
| Adapter save/load/merge | Missing | safetensors can store arbitrary named tensors (`safetensors.rs:125`); merge = `W += BA·s` via `update_data` |

---

## I. Benchmarking strategy

**Existing bench code and its fairness problems:**
- `bench_matmul.rs`: no warmup; mean of 10 iterations, with no median or spread; times include `sum()`, `backward` bookkeeping and allocation. It reports "fwd+bwd" GFLOP/s using 3·2mkn, which is right for the matmuls only.
- `bench_generate.rs`: one warmup, a single timed run, uncached vs cached on random weights. This is fair as an internal A/B test.
- `bench_gpt2.rs`: a reasonable tokenizer benchmark (it prints a hash for cross-implementation comparison).
- None of them records the git commit, thread count, CPU frequency state or tool versions in machine-readable output.

**Plan (nothing below has been run; Candle, Burn and PyTorch comparisons require installing packages):**
1. **Harness** (`ferrite-bench` crate, or an `examples/bench_*` refactor):
   - Every case runs W warmup iterations, then N≥20 timed iterations.
   - Report median, p10/p90 and min.
   - Emit JSON: commit SHA, rustc version, RUSTFLAGS, thread count, CPU model, power state, OS, date.
   - Pin threads with `RAYON_NUM_THREADS`, and run every framework at both 1 thread and all threads.
   - For CUDA: `cudaDeviceSynchronize`/event timing, and exclude first-call JIT/cuBLAS handle creation.
2. **Controlled comparisons:** same hardware, same shapes, fp32, same weights (load the GPT-2 HF file in all four), same input ids, same thread count. Cases:
   - (a) elementwise add/mul/GELU on 1M–64M elements;
   - (b) matmul square 256–2048 and the transformer shapes [B·T, C]×[C, 3C/4C], plus dA/dW;
   - (c) softmax, LayerNorm and RMSNorm fwd/bwd on [B·H·T, T] and [B·T, C];
   - (d) causal attention fwd/bwd at T ∈ {128, 512, 1024};
   - (e) GPT-2 124M forward, backward, AdamW step and full step: tokens/s and peak RSS (Windows `PeakWorkingSet64`, Linux `/proc/self/status` VmHWM);
   - (f) prefill latency for 128 and 1024 tokens, decode tokens/s at context 128/512/1024, KV-cache memory;
   - (g) later: LoRA step at rank 8/16, QLoRA step (GPU only);
   - (h) quality: same-step validation loss on the same token shard (pretraining parity), GPT-2 124M perplexity on WikiText-103 / LAMBADA last-token accuracy.
   - References: PyTorch eager CPU (`torch.set_num_threads`); HF `GPT2LMHeadModel`; Candle (`candle-transformers` gpt2, CPU, mkl off and on); Burn (ndarray and tch/libtorch backends).
3. **Best-practical comparisons** go in a separate table: each framework with its recommended fast settings (PyTorch `torch.compile`/oneDNN, Candle with MKL/Accelerate, llama.cpp for decode). These must never be mixed with the controlled table.
4. **Regression benches:** a short subset (matmul 1024, GPT-2 forward T=128, decode 32 tokens) in a scheduled CI job, compared against committed JSON. On this throttled laptop, only treat changes above about 20 % as signals.
5. Commit raw results under `bench/results/<date>-<sha>.json`. Generate plots from those files only.

---

## J. Target architecture (grown from the current repo)

1. **ferrite-core**
   - Keep `Tensor`/`Op` and the hand-written backward. Add a version counter (D1), checked `numel` (D3) and empty-tensor handling (D2).
   - Introduce a `Storage` enum and a `DType`.
   - Move `kernels.rs` behind a `Backend` trait whose CPU implementation is the current code, unchanged, so the golden suite keeps pinning it.
   - Add the missing primitive ops in the order SFT and LoRA need them: axis `sum`/`mean`/`max`, `sub`, `div`, `exp`, `log`, masked fill or masked cross-entropy, `concat`, `index_select`, general size-1 broadcasting (`[N,1]` and `[1,C]`).
2. **ferrite-nn**
   - Add a `Module` trait (`fn params(&self, prefix) -> Vec<(String, Tensor)>`) and the types `Linear`, `Embedding`, `Norm`, `Attention`, `Mlp`, `Block`.
   - Rebuild `Gpt` on them while keeping parameter names and init order, so `gpt_tiny`, `llama_tiny` and the GPT-2 124M test stay bit-identical.
   - `Linear` hosts LoRA. `Arch` (in-progress) stays as the config surface.
3. **ferrite-data** (new): tokenize text/JSONL with ferrite-tok into flat `u16` shards (vocab ≤ 65,535) with EOT between documents, write a JSON manifest (source, hash, token count, tokenizer hash), keep a deterministic shard/offset sampler with resumable state, hold out a validation shard, and dedup at least at exact-document hash level.
4. **ferrite-train** (binary): a TOML config, the loop from `train_char` generalised (grad accumulation, finite-check/skip, eval on the full val shard, checkpoint keyed by config, data and tokenizer hashes), and CSV/JSON logs.
5. **ferrite-cuda** (behind a feature flag): see §G.
6. **ferrite-infer**: sampler (temperature, top-k with 0 = off, top-p, repetition penalty, EOS/stop), batched KV cache, streaming callback, CLI.
7. **ferrite-bench**: see §I.
8. MoE and SSM/Mamba go in later as **separate block types** behind the same `Module` trait. They should not be added as `Arch` flags: their state and kernels differ too much.

---

## K. Prioritised backlog

Complexity: S ≤ 1 day, M ≤ 1 week, L ≤ 3 weeks, XL > 3 weeks (part-time estimates).

### P0: blocks the next stage

| ID | Description | Why | Deps | Files | Acceptance criteria | Tests | Size |
|---|---|---|---|---|---|---|---|
| P0-1 | Commit the in-progress Llama-style switches (RMSNorm/RoPE/SwiGLU/GQA/no-bias) after review | 60 passing tests and golden parity exist, but only locally | — | main-checkout diff | CI green on GitHub with the 14 new golden files | existing | S |
| P0-2 | Masked / ignore-index cross-entropy | Required for padding, packing with doc masks and SFT | — | `ops.rs:618` | `cross_entropy_masked(targets, ignore=usize::MAX)` mean over valid rows; grad 0 on ignored rows | golden vs `F.cross_entropy(ignore_index=-100)`; gradcheck | S |
| P0-3 | Token-shard data pipeline (ferrite-data MVP) | No BPE training path exists; the tokenizer is unused by training | tokenizer | new crate, `train_char` generalised | tokenize a corpus to u16 shards plus manifest; resumable sampler; val shard; trains TinyStories on the 1–5 M model | round-trip shard ↔ text; sampler resume bit-identical | M |
| P0-4 | Non-finite gradient detection and step skip | Prerequisite for AMP; prevents silent poisoning (D7) | — | `optim.rs:97`, train loop | `clip_grad_norm` returns `Result`/flag; the loop skips and logs | unit test with a NaN grad | S |
| P0-5 | Device/dtype storage seam (CPU only at first) | Nothing GPU-related can start without it | — | `tensor.rs`, `ops.rs`, `kernels.rs` | `Storage::Cpu` behind the same API; all 47+ tests bit-identical | full suite | L |

### P1: correctness and hygiene with high leverage

| ID | Description | Why | Deps | Files | Acceptance | Tests | Size |
|---|---|---|---|---|---|---|---|
| P1-1 | Version counters (D1) | Silent wrong grads | — | `tensor.rs`, `ops.rs` | backward panics with a clear message after an `update_data` on a saved input | probe → test | S |
| P1-2 | Shape-checked `load_weights`, Err not panic (D4) | Silent scrambled weights | — | `gpt.rs:303` | transposed tensor ⇒ `InvalidData` | new test | S |
| P1-3 | Make CI run the GPT-2 tokenizer tests; fail loudly on missing golden files (D10) | Headline claims untested on CI | — | `golden.rs`, `tests/common`, `ci.yml` | golden asserts ≥45 cases; vocab files committed or cached; weights test in a scheduled job | CI | S |
| P1-4 | Reject empty special tokens (D8) | Hang / OOM | — | `ferrite-tok/src/lib.rs:139`, `train.rs:85` | `Err`/panic with a message | new test | S |
| P1-5 | Empty tensors and checked numel (D2, D3) | Panics in edge cases; broken invariant | — | `kernels.rs`, `tensor.rs:263`, `ops.rs:573` | zero-size matmul/softmax/LN return empty; overflow panics at construction | probes → tests | S |
| P1-6 | Module/Linear abstraction (names preserved) | Unblocks LoRA and new architectures | P0-1 | `ferrite-nn/src/*` | `gpt_tiny`, `llama_tiny`, GPT-2 124M tests unchanged | existing | M |
| P1-7 | Freeze API + AdamW skips frozen params without state | PEFT prerequisite | P1-6 | `tensor.rs`, `optim.rs` | `set_requires_grad(false)` on leaves; no moment memory for frozen | probe → test | S |
| P1-8 | Gradient-accumulation helper and test | Large effective batch on small memory | P0-4 | train loop | N micro-batches of size b produce the same grads as one batch of N·b (to 1e-6) | new test | S |
| P1-9 | Remove the zero-skip in `matmul_grad_w` or prove it safe (D6) | NaN masking | — | `kernels.rs:203` | NaN propagates; bench shows the cost | probe → test | S |

### P2: performance and missing primitives

| ID | Description | Why | Deps | Files | Acceptance | Tests | Size |
|---|---|---|---|---|---|---|---|
| P2-1 | Profile backward (e.g. `cargo flamegraph`/VTune) and parallelise the serial backward kernels | Backward is 3× forward (measured) | — | `ops.rs` backward arms | backward ≤ 2.2× forward on the char model, median of 7 | golden unchanged | M |
| P2-2 | Avoid the full `wte` transpose per forward (a dedicated `x @ Wᵀ` matmul) | 154 MB copy per GPT-2 step | — | `gpt.rs:202`, `kernels.rs` | same logits bit-for-bit; measured time and peak-RSS drop | golden, GPT-2 test | S |
| P2-3 | Axis reductions, sub/div/exp/log, size-1 broadcasting, concat/index_select | Needed for DoRA, prefix tuning, evals | — | `ops.rs` | golden + gradcheck per op | new golden | M |
| P2-4 | Sampler: top_k=0 = off, O(V) top-k, top-p, repetition penalty, EOS/stop | Usable generation (D5) | — | `gpt.rs:72` | deterministic given a seed; matches an HF `generate` reference on a fixed seed where defined | new tests | S |
| P2-5 | Bench harness with warmup/median/JSON (§I) | Honest numbers | — | `examples/bench_*` → `ferrite-bench` | JSON with commit and env; ≥20 reps | — | M |
| P2-6 | Embedding backward: sparse row accumulation | Dense 154 MB per call | — | `ops.rs:222` | same grads; memory drop measured | golden | S |

### P3–P5

| ID | Description | Size |
|---|---|---|
| P3-1 | CUDA backend, FP32 (cudarc + cuBLAS + elementwise/norm/softmax/CE/AdamW kernels); parity vs CPU on the golden suite (needs a T4: Blocked by environment here) | XL |
| P3-2 | FP16 AMP with fp32 master weights and dynamic loss scaling (depends on P0-4 and P3-1) | L |
| P3-3 | Dropout (training only, seeded) | S |
| P3-4 | Batched KV-cache inference and a streaming CLI | M |
| P3-5 | Atomic `Gpt::save`; single-read checkpoint load (D13) | S |
| P4-1 | LoRA/rsLoRA with adapter save/load/merge (depends on P1-6, P1-7); gradient parity vs PEFT on GPT-2 | M |
| P4-2 | IA3, prefix tuning, DoRA (depends on P2-3) | M |
| P4-3 | Int8 weight-only quantized inference on CPU | L |
| P4-4 | QLoRA (NF4 + double quant + CUDA dequant matmul) | XL |
| P5-1 | MoE block; Mamba/SSM block as separate Module types | XL |
| P5-2 | DPO and reward-model loss | M |
| P5-3 | Explicit SIMD micro-kernels for CPU matmul | L |

---

## L. Sequence

- **Next 2 weeks:**
  - P0-1 (commit the in-progress work)
  - P1-1, P1-2, P1-3, P1-4, P1-5, P0-4, P1-9 (all S)
  - P0-2 (masked CE)
  - P2-2 (no wte transpose)
  - P2-4 (sampler)
  - Start P0-3 (data shards)
- **1 month:**
  - Finish P0-3
  - P1-6 Module abstraction, P1-7 freeze, P1-8 grad accumulation
  - P2-1 backward profiling and parallelisation
  - P2-5 bench harness (Ferrite-only numbers plus PyTorch CPU controlled comparison)
  - First BPE TinyStories run of a 1–5 M model on CPU, with a reproducible config
- **3 months:**
  - P0-5 storage seam
  - P3-1 CUDA FP32 on a Kaggle T4, parity on the golden suite
  - P3-2 FP16 AMP
  - 5–30 M SLM on TinyStories on T4
  - P4-1 LoRA on GPT-2 124M
  - Candle/Burn/PyTorch controlled benchmarks on the T4
- **Long term:**
  - 50 M, then 100–125 M, on FineWeb-Edu (Ember)
  - QLoRA/DoRA
  - Quantized inference
  - MoE/SSM as separate blocks
  - Serving

---

## M. First 10 tasks (chosen from the findings above)

1. **Land the in-progress Llama switches** (P0-1). 60 tests pass locally, including `llama_tiny` vs PyTorch. The work exists only on this disk.
2. **Fix CI blind spots** (P1-3 / D10): golden test asserts ≥45 cases; GPT-2 vocab files available to CI; GPT-2 weights test in a scheduled job.
3. **Add version counters to catch in-place hazards** (P1-1 / D1).
4. **Non-finite-gradient guard in `clip_grad_norm` and the train loop** (P0-4 / D7).
5. **Masked/ignore-index cross-entropy** (P0-2), with golden coverage vs `F.cross_entropy(ignore_index)`.
6. **Shape-checked `load_weights` returning `Err`** (P1-2 / D4).
7. **Reject empty special tokens; empty-tensor and checked-numel fixes** (P1-4, P1-5 / D8, D2, D3).
8. **Remove the `matmul_grad_w` zero-skip** (P1-9 / D6) and the full-`wte` transpose (P2-2), with the bench before and after.
9. **Sampler fixes**: `top_k=0` = off, O(V) top-k, top-p, EOS (P2-4 / D5).
10. **Token-shard data pipeline MVP and a BPE TinyStories run** (P0-3). This is the first time ferrite-tok feeds ferrite-nn.

---

## N. In-progress work (main checkout, not on GitHub)

- **Size:** `git diff 5e6cc92 --stat` covers 19 files, +1,623/−203. There are 15 untracked golden files, plus `docs/experiments/01-modern-upgrades*` and `runs/a01*`.
- **Code:**
  - `Arch { norm, pos, mlp, n_kv_head, mlp_hidden, bias }`
  - new ops `rmsnorm`, `silu`, `rope`, `repeat_interleave` with hand-written backward
  - KV cache storing only the kv heads, with pre-rotated keys
  - checkpoint `model_config` guard
  - `load_weights` rejecting extra tensors and returning `Err` on a numel mismatch (still no shape check, D4)
  - `train_char` architecture flags plus `--match-params`
- **Verification (run by me):** fmt clean, clippy 0 warnings, **60/60 tests pass** (release), 59 golden cases, `llama_tiny` matches PyTorch (loss 5.617758; worst grad 1.13e-6), KV-cache parity for 4 arch combos.
- **Experiment 01:** the write-up is a placeholder (`SECTIONS_PLACEHOLDER` in `01-modern-upgrades.md`). Final validation losses from the logs at 2,500 steps on Django docs, 0.82 M params, B16×T128:

  | Run | Val loss |
  |---|---|
  | baseline s1 | 1.2538 |
  | baseline s2 | 1.2671 |
  | baseline s1337 | 1.2721 |
  | rmsnorm | 1.2762 |
  | gqa | 1.2680 |
  | rope | 1.1533 |
  | swiglu | 1.1669 |
  | llama | 1.0834 |

- **Reading of those numbers:** the baseline seed spread is about 0.018, and each variant ran with **one seed**. So RoPE, SwiGLU and the combined Llama config are well outside baseline noise, while RMSNorm and GQA are not distinguishable from it.
- **Caveats to put in the write-up:**
  - the validation set is only 8 fixed batches (16 k characters);
  - each variant has a single seed;
  - the logged tok/s varies from 631 to 2,548 because runs shared the CPU (lanes), so speed comparisons across variants are invalid.

---

## O. What I could not verify, and why

- **Anything CUDA/T4:** there is no code, and the hardware has no NVIDIA GPU (Blocked by environment).
- **Candle, Burn and PyTorch speed comparisons:** not run. They would need new installs and network access, which the brief excluded, so §I is a plan only. The PyTorch venv was used solely to check AdamW correctness.
- **Multi-step training-curve parity vs PyTorch:** there is no existing harness and I did not build one. Single-step gradients are verified.
- **Whether two different merges can produce identical token bytes** (which would break `to_json`, since its vocab map is keyed by string): not observed on TinyShakespeare with 2,000 merges (0 duplicates). Not proven impossible.
- **Long-context (T=1024) numerical parity:** GPT-2 was checked only on a 17-token prompt.
- **Peak-memory figures** are Windows `PeakWorkingSet64` sampled every 200–250 ms, so short spikes may be missed.

## Scratch artefacts (outside both checkouts)

- `C:\Users\dasari\audit\probes\` (probe crate `src/main.rs`, `adamw_ref.py`, `runs/bench-char/`)
- `C:\Users\dasari\audit\logs\` (fmt/check/clippy/test logs for both checkouts, `gpt2step.txt`)
- Build outputs: `C:\Users\dasari\audit\target*`
