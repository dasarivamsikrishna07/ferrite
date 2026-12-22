# Compute research: Rust transformer → ~100M SLM on free compute

Research date: **2026-12-22**. Every fact has a URL next to it. **[UNVERIFIED]** marks a claim I could not confirm from a primary source. **[ESTIMATE]** marks my own arithmetic.
Kaggle's own docs pages (kaggle.com/docs/*) render with JavaScript and returned empty pages to my fetcher. So the Kaggle numbers below come from secondary sources that agree with each other. Before you plan around them, open *Settings → Quota* in your Kaggle account and run `!nvidia-smi; !nvcc --version` in a notebook.

---

## TL;DR

| Question | Answer |
|---|---|
| Best free GPU | **Kaggle, GPU T4 x2** (2×16 GB, sm_75), ~30 GPU-h/week, 12 h sessions, 20 GB persisted `/kaggle/working`. The P100 was reportedly retired on 15 Sep 2026. |
| Precision on T4 | **fp16 with fp32 master weights and dynamic loss scaling.** T4 has no bf16 hardware path. FlashAttention-2 doesn't support Turing. |
| Rust GPU path | **Own engine + `cudarc`** (cuBLAS/cuBLASLt GEMMs + NVRTC kernels ported from llm.c). Fallback: Candle 0.11.1. Burn 0.22 is a second fallback. tch-rs is not "from scratch". |
| Model | GPT-2-small shape: 12 L, d=768, 12 heads, ctx 1024, GPT-2 BPE (50304 padded), tied embeddings = **124M total / ~85M non-embedding** (the 80–100M target, counted the Kaplan way). |
| Tokens | **~2.5B tokens** (Chinchilla ≈20 tok/param) is the target. 1B is the minimum credible run, 3–4B is the stretch goal. |
| Time | At a realistic 8–16k tok/s on 2×T4 in Rust, 2.5B tokens ≈ 45–90 GPU-hours ≈ **2–3 Kaggle weeks**. |
| Expected quality | FineWeb(-Edu) val loss ≈3.3–3.5, HellaSwag ≈27–29% (random = 25%, GPT-2 124M = 29.4%). Matching GPT-2 124M on HellaSwag at ~2.5B tokens would be a strong result. SmolLM-class scores (40%+) need 600B–2T tokens and are out of reach. |

---

## 1. Free GPU / TPU options (December 2026)

### Kaggle Notebooks — primary choice
- **Hardware:** GPU T4 x2 (2×16 GB GDDR6). Several 2026 guides say Kaggle retired its single P100 on **15 Sep 2026**, the same day Google Cloud ended P100 support ("after September 15, 2026 you cannot create or access any Google Cloud resources that run NVIDIA P100") — https://docs.cloud.google.com/compute/docs/eol/p100-eos . The Kaggle-side retirement is **[UNVERIFIED — no Kaggle announcement found]**. Other guides still list the P100 — https://gpuperhour.com/blog/free-cloud-gpus-and-credits . Check the accelerator dropdown.
- **T4 specs:** 8.1 TFLOPS FP32, **65 TFLOPS FP16 tensor**, 16 GB, 320 GB/s, 70 W — https://www.nvidia.com/en-us/data-center/tesla-t4/ . Sustained FP16 GEMM throughput on a 70 W card is well below 65 TF **[UNVERIFIED; expect ~25–40 TF in practice]**.
- **P100 (if still offered):** 9.3 TFLOPS FP32, 18.7 FP16, no tensor cores — https://www.anandtech.com/show/10433 / NVIDIA PCIe datasheet.
- **Weekly GPU quota:** "about 30 hours". Kaggle doesn't publish it; it shows in account settings and floats — https://gpuperhour.com/blog/free-cloud-gpus-and-credits , https://blog.paperspace.com/gradient-kaggle-notebook-comparison/ ("GPU/TPU access is limited to 30 hours per week for each type of processor"; the 20 h/week TPU figure comes from Kaggle forum answers, not this page). The reset day is disputed (Sat vs Sun 00:00 UTC). Quota counts session wall-clock, not GPU utilisation. I believe T4 x2 costs the same quota per hour as a single GPU **[UNVERIFIED]**.
- **Colab Pro link bonus:** Linking Colab Pro / Pro+ adds 15 / 30 GPU-h per week, and Kaggle "may change or end" this — https://gpuperhour.com/blog/free-cloud-gpus-and-credits .
- **Session length:** 12 h for CPU/GPU and 9 h for TPU (Kaggle's notebook docs, as quoted in search results and by gpuperhour; some 2026 guides claim 9 h for GPU too, so check). A committed "Save & Run All" version runs headless in the background — Packt *The Kaggle Book* (https://packtpub.com/en-at/product/the-kaggle-book-9781801817479/chapter/working-and-learning-with-kaggle-notebooks-4/section/working-and-learning-with-kaggle-notebooks-4), gpuperhour.
- **Disk:** 20 GB auto-saved `/kaggle/working` (persists as the version's output), plus non-persistent scratch (~73 GB reported) — Packt, https://amitpandeytiktok.github.io/awesome-free-compute-2026/compute.html .
- **Persistence between sessions:** A notebook version's output can be added as an input (read-only) to the next run. That is the checkpoint/resume mechanism. Datasets are another option. Interactive-session files are lost.
- **Internet:** Off by default. You can turn it on after phone verification, which accelerators also require — https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/ .
- **Toolchain:** Kaggle's GPU image is built `FROM us-docker.pkg.dev/colab-images/public/runtime:release-colab-external-images_20261027-060057_RC00` with `CUDA_HOME=/usr/local/cuda` and Python 3.13 — https://raw.githubusercontent.com/Kaggle/docker-python/main/Dockerfile.tmpl . I couldn't confirm the exact CUDA toolkit version or that `nvcc` is present (Colab images historically ship it) **[UNVERIFIED]**. Rust isn't preinstalled. With internet on, `curl https://sh.rustup.rs | sh -s -- -y` into `/root/.cargo` should work, but it needs re-installing (or caching in a dataset) each session **[UNVERIFIED]**. Easier: **build the binary once, upload it as a Kaggle dataset, and use `cudarc`'s default `dynamic-loading`**, which needs no CUDA libs at build time (pick a fixed `cuda-<version>` feature; `cuda-version-from-build-system` calls `nvcc`) — https://github.com/coreylowman/cudarc . NVRTC compiles kernels at runtime, so you don't need nvcc at all.
- **TPU:** about 20 h/week, 9 h sessions. Reports disagree on the type: v3-8 (old), v5e-8, or v6e-8 (a May-2026 script comment) — https://huggingface.co/spaces/cuilabs/bee/blob/main/scripts/push_kaggle_tpu_kernel.py (returned 401 on 2026-12-22, so it may now be private or deleted), https://medium.com/@strzelczyk/tpu-mythbusting-cost-and-usage-1ca96c85df94 **[UNVERIFIED]**. One reported number: a JAX GPT-2 124M run got **~243k tok/s on a Kaggle TPU vs ~7.4k tok/s FP32 on T4** — https://ducto489.github.io/projects/train-gpt-2-with-tpu (val loss 3.2754, HellaSwag 0.2962). Rust has no practical TPU path, so TPU is only useful for a PyTorch/JAX *reference* run.
- **Kaggle dataset limits:** The private quota is 100–200 GB depending on source, with no stated cap on public data — Packt (https://packtpub.com/en-in/product/the-kaggle-book-9781801817479/chapter/organizing-data-with-datasets-3/section/setting-up-a-dataset-ch03lvl1sec07) **[UNVERIFIED current number]**.

### Google Colab (free)
- "notebooks can run for at most 12 hours". GPU access on the free tier is "heavily restricted", limits are dynamic and unpublished, idle runtimes time out, and there is no free background execution. SSH/remote-control use can be terminated — https://research.google.com/colaboratory/faq.html . Users usually get a T4. Treat it as an occasional supplement, not something to schedule around.

### Lightning AI (free plan)
- $0 plan, "40 credits/month". T4/L4/L40S sessions are listed as unlimited length, A100/H100 sessions are capped at 4 h. 1 free Studio that "require[s] restart every 4 hours", 50 GB persistent storage, phone number required — https://lightning.ai/pricing . The credit→GPU-hour conversion isn't on the page **[UNVERIFIED]**. An older list says "15 credits ≈ 15–22 h T4", so 40 credits might mean roughly 40+ T4-hours/month. Persistent storage makes it a good **second GPU box for resume runs**.

### Modal
- Starter plan: **$30/month free credits**. T4 is $0.000150/s (≈$0.54/h → ~55 T4-h/month), A10 $0.000275/s, A100-40GB $0.000608/s (≈$2.19/h → ~13.7 h), H100 $0.001192/s (~7 h). Academics can apply for "up to $10k" — https://modal.com/pricing . Jobs are containerised; you can ship a static Rust binary. **Strong option:** ~7 H100-hours/month at maybe 10× T4 speed is equivalent to ~70 T4-hours. A card may be needed **[UNVERIFIED for India]**.

### Others
- **Paperspace Gradient free:** M4000, 6 h auto-shutdown, 5 GB. Free capacity is rarely available — gpuperhour. Not worth it.
- **SageMaker Studio Lab:** "no longer open to new customers" — gpuperhour. Dead.
- **HF ZeroGPU:** 5 min/day for free accounts, 60 s per call, Gradio Spaces only — gpuperhour. Only good for a demo Space, not training.
- **Google TPU Research Cloud (TRC):** free Cloud TPUs for accepted "researchers". You apply through an "Express interest" form and are expected to share the research (paper, code, blog) — https://sites.research.google/trc/about/ . Individuals have been accepted historically **[UNVERIFIED]**. It doesn't help Rust training.
- **AMD AI Developer Program:** $100 AMD Developer Cloud credit (~50 h MI300X), expires 30 days after activation, extra credit possible for public projects — https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html (summarised via search; the page timed out on direct fetch). AMD also announced 100k free hours for Indian researchers and startups (2025) — https://www.amd.com/en/blogs/2025/100k-hours-free-developer-cloud-access.html — I couldn't confirm eligibility or whether it is still open **[UNVERIFIED]**. ROCm would need Burn (CubeCL ROCm backend); Candle and cudarc are CUDA-only.
- **GitHub Student Pack:** $100 Azure credit and Camber "5 GPU hours"; the DigitalOcean credit wasn't found — gpuperhour. Azure for Students credit may not be usable on GPU VMs **[UNVERIFIED]**.
- **Cloud trials** (GCP $300/90 d, etc.) usually block GPU quota on trial accounts **[UNVERIFIED]** — https://amitpandeytiktok.github.io/awesome-free-compute-2026/compute.html .

### Which support multi-day training via checkpoint/resume
Kaggle (output → input chaining, or push checkpoints to HF Hub), Lightning (persistent disk), and Modal (Volumes) all work. Colab works if you checkpoint to Drive or HF, but it's unreliable. Every run must be **resumable to the exact step**: save weights, AdamW m/v, step, RNG and data-loader cursor.

---

## 2. Rust GPU training paths (late 2026)

| Path | Status | Training? | T4 notes | Portfolio "from scratch" value |
|---|---|---|---|---|
| **cudarc** (raw CUDA from Rust) | Wraps driver, NVRTC, cuBLAS, **cuBLASLt**, cuDNN, NCCL, cuRAND. CUDA 11.4–13.4. Default `dynamic-loading` needs no libs at build time. Repo now under `chelsea0x3b` — https://github.com/coreylowman/cudarc | You write it: llm.c-style kernels | Works anywhere a driver exists. cuBLAS fp16 tensor-core GEMM is fine on sm_75 | **Highest.** "I wrote the kernels, autograd and optimizer." |
| **Candle** (HF) | candle-core **0.11.1 (2026-10-31)** — https://crates.io/api/v1/crates/candle-core . README lists "Model training", CUDA, NCCL multi-GPU, cuDNN feature, flash-attn v2 layer — https://github.com/huggingface/candle . Only training examples are `mnist-training` and `reinforcement-learning` — https://api.github.com/repos/huggingface/candle/contents/candle-examples/examples | Yes (Var + backprop + AdamW). Open issue **#2913 "Poor performance in back propagation"**: GradStore reallocates every step, immutable tensors force allocations — https://github.com/huggingface/candle/issues/2913 . #1139 "Performance issues compared to PyTorch" also still open | Set `CUDA_COMPUTE_CAP=75` when nvidia-smi can't auto-detect. gcc-11 + nvcc bug with flash-attn builds. **candle-flash-attn is FA2, which needs Ampere+** — https://github.com/Dao-AILab/flash-attention ("For Turing GPUs (T4…) see flash-attention-turing"). No bf16 speed on T4 | Medium. Good fallback backend |
| **Burn** (Tracel) | Stable **0.22.1 (2026-10-20)**, 0.23.0-pre.4 (2026-12-21) — https://crates.io/api/v1/crates/burn . CubeCL backends: CUDA, ROCm, Metal, Vulkan, WebGPU, CPU. Autodiff decorator, gradient checkpointing, kernel fusion, Learner, distributed training (0.21) — https://github.com/tracel-ai/burn , https://tracel.ai/blog?product=burn . LibTorch removed | Yes, most complete Rust training stack | No published mixed-precision training docs or GPU transformer-training benchmarks vs PyTorch found **[UNVERIFIED perf]** | Medium–low (it's a framework) |
| **tch-rs** | libtorch bindings | Yes, PyTorch speed | Works | **Low.** It's PyTorch underneath, which undercuts the "from scratch" claim |

**Published throughput for GPT-2-small training in Candle or Burn vs PyTorch:** I found **none**. Nearest reference points:
- llm.c (C/CUDA) is "about 7% faster than PyTorch Nightly" — https://raw.githubusercontent.com/karpathy/llm.c/master/README.md
- llm.mojo (Mojo port with hand-written kernels) is at parity with llm.c in bf16 (30,154 vs 30,210 tok/s on GB10) but 1.40× slower in fp32 — https://forum.modular.com/t/llm-gpt-2-training-in-pure-mojo-with-hand-written-cuda-and-metal-gpu-kernels/3304 (project's own benchmark)

So a hand-written-kernel port *can* match PyTorch. A first-attempt Rust engine probably won't.

**T4-specific pitfalls:**
- bf16 is emulated on sm_75. One measurement found it **4.3× slower than fp16** on a Kaggle T4 — https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html
- llm.c's default bf16 build can fail on pre-Ampere GPUs (`__ushort_as_bfloat16` undefined; reported with CUDA 12.1, and some commenters say CUDA 12.4 compiles). The fix is `PRECISION=FP16` or FP32 — https://github.com/karpathy/llm.c/issues/359
- One T4 writer saw fp16 loss "increase" without care — https://ducto489.github.io/projects/train-gpt-2-with-tpu . Mitigation: fp32 master weights, fp32 accumulation in GEMMs, fp32 layernorm/softmax/loss, dynamic loss scaling.

---

## 3. Compute budget

**FLOPs per token** (nanoGPT/PaLM formula, 6N + 12·L·d·T): for 124M, 12 L, d=768, T=1024 → 6·124M + 12·12·768·1024 ≈ 0.744 + 0.113 ≈ **0.86 GFLOP/token** **[ESTIMATE]**.

**Throughput reference points (PyTorch/C):**
- A100 40GB, llm.c: **177,968 tok/s at 49% MFU**, ~60% MFU on 8×A100 SXM. The 124M model trained on 10B FineWeb tokens in ~90 min on 8×A100 — https://github.com/karpathy/llm.c/discussions/481
- T4, FP32: **~7,400 tok/s** (single vs dual T4 not stated) — https://ducto489.github.io/projects/train-gpt-2-with-tpu
- T4 fp16 PyTorch: no published GPT-2-124M number found **[UNVERIFIED]**. At 65 TF peak and a realistic 20–30% MFU, expect ~15–23k tok/s per T4 **[ESTIMATE]**.
- P100: no published number. It has no tensor cores, so FP16 runs at ~18.7 TF peak → estimate ~6–9k tok/s **[ESTIMATE]**.

**Rust estimate:** a first version at 30–60% of PyTorch gives **~5–12k tok/s per T4**, and data-parallel 2×T4 multiplies that by ~1.8 **[ESTIMATE]**.

**Tokens per Kaggle week** (30 h = 108,000 s, assuming ~90% of session time is actual training):

| Effective tok/s (2×T4) | Tokens per week | Weeks to 2.5B |
|---|---|---|
| 5k (fp32 / naive) | ~0.49B | ~5 |
| 10k | ~0.97B | ~2.6 |
| 16k (good fp16 kernels) | ~1.56B | ~1.6 |
| 30k (≈PyTorch-level) | ~2.9B | <1 |

Adding Modal's $30 (~7 H100-h; H100 ≈ 5–10× a T4 **[ESTIMATE]**) and Lightning credits could add another ~0.5–1B tokens/month.

**Chinchilla:** compute-optimal tokens scale ~1:1 with parameters, roughly **20 tokens/param** — Hoffmann et al. 2022, https://arxiv.org/abs/2203.15556 . For 124M that means ~2.5B tokens, so **2.5B is the target and 1B is a usable checkpoint**. Modern small models train far past Chinchilla (SmolLM2-135M on 2T tokens ≈ 16,000 tok/param), so more tokens keeps helping.

**Expected quality at 1–3B tokens:** llm.c reached train loss ~3.29 and HellaSwag 29.9 after 10B FineWeb tokens — https://github.com/karpathy/llm.c/discussions/481 . modded-nanogpt hits val loss 3.28 in <330M tokens using Muon, rotary, QK-norm, ReLU², value embeddings and similar tricks — https://github.com/KellerJordan/modded-nanogpt . So a vanilla recipe at 2.5B tokens should land around val loss ~3.35–3.5 and HellaSwag ~27–29% **[ESTIMATE]**. Adopting the modded-nanogpt changes (Muon especially) could reach GPT-2-124M parity at ≤1B tokens. That headline is achievable in Rust on free compute.

---

## 4. Data

- **FineWeb-Edu:** ODC-By v1.0 (plus CommonCrawl ToU). 1.3T tokens at classifier score ≥3. `sample-10BT` is "around 10B gpt2 tokens", 9.67M rows, sampled from sample-100BT → sample-350BT. Streaming: `load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)` — https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/raw/main/README.md . The card notes that thresholds *above* 3 "significantly degrade performance on HellaSwag and PIQA". The released set uses threshold 3, so this is a caution, not a measured penalty: HellaSwag may gain less than MMLU/ARC **[ESTIMATE]**.
- **TinyStories:** CDLA-Sharing-1.0, 2.14M stories, 7.62 GB. Use the V2 GPT-4-only file — https://huggingface.co/datasets/roneneldan/TinyStories , paper https://arxiv.org/abs/2305.07759 . Ideal for the **CPU-scale Project A demo** (a few-M-param model producing coherent stories).
- **OpenWebText:** the nanoGPT-era baseline (GPT-2 124M OWT val loss 3.12; nanoGPT repro reaches ~2.85 in ~4 days on 8×A100) — https://raw.githubusercontent.com/karpathy/nanoGPT/master/README.md . nanoGPT is now marked "very old and deprecated" in favour of nanochat. FineWeb/FineWeb-Edu has replaced OWT as the standard.
- **Pre-tokenize plan:** GPT-2 BPE stores each token as a uint16, so 2 bytes/token: 1B tokens = 2 GB, 3B = 6 GB, the full 10BT ≈ 20 GB. Tokenize on **Kaggle CPU sessions** (they don't spend GPU quota) or in a streaming loop. Write 100M-token `.bin` shards (llm.c format) and publish them as a Kaggle dataset (fits the private quota) and/or an HF dataset. HF free accounts get "best-effort" public storage and **100 GB private**, files ≤200 GB recommended (500 GB hard limit), <100k files per repo — https://huggingface.co/docs/hub/storage-limits . Keep a fixed held-out val shard (~10M tokens).

---

## 5. Evaluation references

- **HellaSwag:** random = **25%** (4-way). GPT-2 124M = **29.4%** (llm.c's number; another eval gives 29.55 acc_norm — https://huggingface.co/bardiaegz/gpt2-124m-fineweb). GPT-3 Small 125M (300B tokens) = **33.7%**. llm.c 124M @10B FineWeb = **29.9%** — https://github.com/karpathy/llm.c/discussions/481 . JAX/TPU repro = 29.62% — https://ducto489.github.io/projects/train-gpt-2-with-tpu . Karpathy's build-nanogpt uses FineWeb-Edu 10BT; I couldn't verify its exact HellaSwag figure.
- **Val loss:** report on a fixed FineWeb-Edu val shard and on the GPT-2-124M checkpoint evaluated on the *same* shard. That makes an apples-to-apples baseline. modded-nanogpt's target is 3.28 on FineWeb val.
- **LAMBADA:** GPT-2 117M = 45.99% acc / 35.13 ppl (GPT-2 paper, Table 3) — https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf . Gopher reports 41.2% for a 117M model under its own setup — https://arxiv.org/pdf/2112.11446 . It's cheap to run.
- **Others (cheap, 125M-relevant):** ARC-e, PIQA, Winogrande, OpenBookQA via lm-eval-harness-style likelihood scoring. Most sit near random for 100M models except PIQA and ARC-e.

## 6. Recent small from-scratch models (sets expectations)

| Model | Params | Tokens | HellaSwag | Other | Source |
|---|---|---|---|---|---|
| GPT-2 small | 124M | ~? (WebText) | 29.4 | — | llm.c #481 |
| OPT-125M / GPT-neo-125M / Pythia-160M | 125–160M | 180B–300B | 31.1 / 29.7 / 29.9 | avg 42.5–42.9 | https://huggingface.co/facebook/MobileLLM-125M |
| MobileLLM-125M | 124.6M (30 L, d=576, 9 heads/3 KV, tied) | 1T | 38.9 | PIQA 65.3, ARC-e 43.9, avg 46.3 (non-commercial licence) | https://huggingface.co/facebook/MobileLLM-125M |
| SmolLM-135M | 135M (GQA, deep-thin, ctx 2048, 49,152 vocab) | 600B | 41.2 | ARC 42.4, PIQA 68.4 | https://huggingface.co/blog/smollm , https://huggingface.co/HuggingFaceTB/SmolLM2-135M |
| SmolLM2-135M | 135M | 2T | 42.1 | ARC 43.9, PIQA 68.4, MMLU-cloze 31.5 | https://huggingface.co/HuggingFaceTB/SmolLM2-135M |
| llm.c GPT-2 repro | 124M | 10B | 29.9 | — | llm.c #481 |

**Honest framing:** at 1–3B tokens you're competing with *GPT-2 124M*, not SmolLM. SmolLM and MobileLLM used about 240–800× more tokens. Present the result as "matched or beat GPT-2-124M on HellaSwag/val-loss with a Rust engine I wrote, on free T4s". That's both credible and impressive. Architecture lessons worth borrowing cost nothing extra: deep-thin layouts, tied embeddings, GQA, RoPE, SwiGLU/ReLU², QK-norm, Muon.

---

## 7. Recommendation

**Framework:** extend the Project A engine with a **CUDA backend written on `cudarc`**:
- cuBLAS/cuBLASLt for every GEMM (fp16 in, fp32 accumulate, tensor cores on sm_75).
- NVRTC-compiled kernels (port llm.c's) for embedding, layernorm, GELU, softmax, causal attention, fused cross-entropy, fused AdamW and grad-norm clipping.
- Keep the same `Tensor`/autograd API, so the CPU backend becomes the **reference oracle**. Every CUDA op is tested against CPU and PyTorch (forward + grads, tolerances).

This is the most defensible "from scratch" story, and llm.c proves the kernel set is small (~20 kernels). Building a fully custom attention kernel isn't required at T=1024. Plain QKᵀ GEMM, masked softmax kernel, then ·V GEMM is fine on a 16 GB T4.

**Hardware:** Kaggle **GPU T4 x2**, data-parallel. The first milestone is a single GPU. Add the second GPU via NCCL through cudarc once single-GPU is correct. Use **Modal ($30/mo)** and **Lightning** credits as top-ups, and Colab for opportunistic runs.

**Config:**
- 12 L, d=768, 12 heads, ctx 1024, GPT-2 tokenizer (vocab padded to 50304), tied embeddings → 124M (~85M non-embedding). This allows a direct comparison to GPT-2/llm.c.
- If you want ≤100M total, use 9–10 layers or a 32k BPE trained on the data. Comparability to GPT-2 suffers slightly.
- Precision: **fp16 mixed with fp32 master weights and dynamic loss scaling**. Do the first correctness run in fp32.
- Micro-batch 8–16 × 1024 per GPU, grad-accum to **~256k–512k tokens/step**. AdamW β=(0.9, 0.95), wd 0.1, lr ~6e-4 to 1.5e-3, cosine schedule with ~700-step warmup, clip 1.0.
- Checkpoint every ~30 min: fp32 weights + m + v ≈ 1.5 GB, plus step, RNG and data cursor. Write it to `/kaggle/working`, mirror it to a private HF repo, and chain each session's output into the next session as input.

**Tokens and timeline:**
- Smoke run on TinyStories/FineWeb-Edu at 100M tokens.
- Milestone 1B tokens (HellaSwag ~27–28%, a publishable checkpoint).
- Target **2.5B tokens**, roughly 2–3 Kaggle weeks at 10–16k tok/s.
- Run HellaSwag + val loss every ~250M tokens and plot against the GPT-2-124M line.

**Risks:**
1. Kaggle quota or hardware changes, given the P100 retirement and an unpublished, floating quota.
2. fp16 instability on T4 (needs loss scaling and fp32 reductions).
3. Rust kernel throughput 3–5× below PyTorch makes 2.5B tokens take 5+ weeks. Mitigate by profiling with nsys-equivalent timers, fusing elementwise ops and using cuBLASLt epilogues.
4. Toolchain on Kaggle: no Rust preinstalled and nvcc unconfirmed. Mitigate with NVRTC + dynamic loading and a prebuilt binary uploaded as a dataset.
5. Silent gradient bugs. Mitigate with gradcheck on CPU, per-op PyTorch parity tests, and overfitting a single batch before every long run.

**Fallbacks, in order:**
- (a) Swap the GPU backend to **Candle 0.11** (same model code style, CUDA via cudarc). Own CPU engine plus Candle for GPU is still an honest "Rust" project. Accept its backprop overhead (#2913) and set `CUDA_COMPUTE_CAP=75`.
- (b) **Burn 0.22** CUDA backend, if Candle training perf is poor.
- (c) Cut scope to a ~50M model and 1B tokens.
- (d) Train a PyTorch reference on the Kaggle TPU (~243k tok/s reported) *only as a baseline*. Never present it as the Rust result.
