# Ember evaluation: HumanEval and MBPP harness

Date: 2026-12-25. The harness is in [eval/](../../eval/README.md). Raw results (one JSON per run,
with every sample's completion and status) are in
[eval/results/2026-12-25-kaggle/](../../eval/results/2026-12-25-kaggle/). All numbers below were
measured on Kaggle; nothing was downloaded or executed on the laptop.

## What it measures

Functional correctness: each completion is run against the benchmark's unit tests in a sandboxed
subprocess, and the score is pass@k (Chen et al. 2021's unbiased estimator; pass@1 greedy when
n = 1).

| Benchmark | Source (Hugging Face dataset @ commit) | Problems | Prompt |
|---|---|---|---|
| HumanEval | `openai/openai_humaneval` @ `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` (parquet sha256 `2f2871a1…dfcfb6`) | 164 | verbatim (Codex paper) |
| HumanEval, stripped prompt | same file, `prompt.strip()` | 164 | bigcode-evaluation-harness style |
| MBPP sanitized, test split | `google-research-datasets/mbpp` @ `4bb6404fdc6cacfda99d4ac4205087b89d32030c` (parquet sha256 `e9e9efa2…e15850`) | 257 | zero-shot docstring + first test (bigcode-evaluation-harness) |

The full hashes are in `data_manifest.json`. Both revisions are pinned in the Kaggle scripts.

## Validation

**Sanity checks** (execution timeout 20 s):

| Check | HumanEval | HumanEval stripped | MBPP |
|---|---|---|---|
| canonical solutions | 164/164 = 100% | 164/164 = 100% | 257/257 = 100% |
| empty completions | 0/164 = 0% | 0/164 = 0% | 0/257 = 0% |

The first scoring pass used a 5 s timeout. At that setting one MBPP reference solution (Mbpp/123,
amicable numbers up to 9999) timed out with 4 programs running in parallel, giving 256/257. The
default is now 20 s, and every run below was re-executed at 20 s from its saved completions.
Each results JSON keeps the 5 s scores under `previous_scoring`. The only differences are a few
`timeout` samples that became `error`; no pass@k value changed.

**Reference models** (transformers 5.20.2, torch 2.11.0, fp32, max 512 new tokens, same stops and
truncation):

| Model (revision) | Setting | Measured | Published | Verdict |
|---|---|---|---|---|
| `Salesforce/codegen-350M-mono` (`d9107f71…`) | HumanEval, n=20, T=0.2, top-p 0.95 | pass@1 **13.41%**, pass@10 **20.96%** | pass@1 12.76%, pass@10 23.11% (CodeGen paper Table 1: n=200, top-p 0.95, best T per k from {0.2, 0.6, 0.8}) | pass@1 within 0.65 points. Our pass@10 is at T=0.2; the paper's best-T pass@10 is normally at a higher T. **Validated.** |
| same | HumanEval greedy | **14.02%** (23/164) | (12.76% sampled, above) | consistent |
| same | HumanEval stripped, greedy (CPU) | **13.41%** (22/164) | — | consistent |
| same | MBPP greedy | **23.35%** (60/257) | none with this prompt | — |
| `bigcode/tiny_starcoder_py` (`8547527b…`) | HumanEval stripped, greedy (CPU) | **9.15%** (15/164) | 7.84% (model card, self-reported, settings not stated) | close. **Validated** with the bigcode prompt. |
| same | HumanEval verbatim prompt, greedy | 0.61% (1/164) | — | after the prompt's trailing newline the model often ends at once: 87/164 completions are empty (30 start with end-of-text); this is why bigcode strips the prompt |
| same | MBPP greedy | 10.89% (28/257) | none | — |
| `openai-community/gpt2` (`607a30d7…`) | HumanEval / MBPP greedy | 0.00% / 0.00% | — | GPT-2 was not trained on code; it writes prose and doctest lines |

**Ferrite path** (`eval/ferrite-gen`, Kaggle CPU, 4 × Xeon 2.20 GHz):

| Model | Setting | Measured |
|---|---|---|
| OpenAI GPT-2 124M (HF `model.safetensors`, sha256 `248dfc39…a707`, loaded by `Gpt::from_hf_gpt2`, GPT-2 BPE) | HumanEval greedy, batch 8 | pass@1 **0.00%** (131 failed, 33 error); 37,128 new tokens in 1,649 s (22.5 tokens/s) |
| same | MBPP greedy, batch 8 | pass@1 **0.00%** (257 error); 73,536 new tokens in 2,584 s (28.5 tokens/s) |
| same vs `transformers` GPT-2 on the same harness | truncated completions | **identical for 164/164 HumanEval and 257/257 MBPP problems** |
| same | batch 1 vs batch 8, first 8 HumanEval prompts, 64 tokens | identical raw completions 8/8 |
| tiny ferrite-train checkpoint (2 layers, width 128, vocab 2048, 0.69M params, 300 steps on 4.6 MB of CPython stdlib source, val loss 5.02, sha256 `4274088c…6b6b`) | HumanEval first 20, greedy; first 10, n=10, T=0.8, top-p 0.95 | 0% / pass@1 0%, pass@10 0% (plumbing check for the `--ckpt` path; a 0% score is expected) |

The GPT-2 row is the end-to-end check of the Ferrite generation path. Ferrite and Hugging Face
produce the same completions, so the same scores, on all 421 problems. Its 0% matches the
transformers run; we found no published GPT-2 124M HumanEval number to cite.

## Reproducing

Kaggle scripts in `eval/kaggle/`. Sessions used (wall clock):

| Kernel | Hardware | What | Time |
|---|---|---|---|
| `ferrite-eval-smoke` | CPU | reference script in smoke mode (3 problems per job) | 1,097 s (+1 failed start) |
| `ferrite-eval` | CPU | unit tests, fetch, sanity, ferrite-gen build/clippy/test, tiny checkpoint, Ferrite GPT-2 | 5,276 s (+1 failed start) |
| `ferrite-eval-ref` | **T4 x2** | codegen-350M-mono (greedy + n=20), tiny_starcoder_py, GPT-2 via transformers | **2,571 s (43 min of GPU)** |
| `ferrite-eval-extra` | CPU | stripped-prompt HumanEval for tiny_starcoder_py and codegen-350M-mono | 2,747 s |
| `ferrite-eval-rescore` | CPU | all sanity checks + re-execution of every saved completion at 20 s; ferrite-gen fmt/clippy/test with the committed Cargo.lock | 482 s |

Code commits: completions were generated at `f148b0f` (ref, cpu) and `f30ca7d` (extra). Every
result was scored at `f9bd08c` (recorded as `code.git_commit`). Generation code did not change
between those commits; the later commits only touched execution, the timeout and the stripped
variant.

## Limitations

- Execution isolation on Kaggle is the session itself plus rlimits. `unshare` is not permitted
  there, so `network_isolation` is `none` in every result. Never run `evaluate` on a personal
  machine.
- `ferrite-gen` is CPU-only and about 25 tokens/s for a 124M model, so an Ember n=20 HumanEval run
  (about 3,300 samples) needs several CPU hours or a faster backend.
- HumanEval and MBPP are public. Ember's training data (code-data.md) must be decontaminated
  against both, by exact and near-duplicate match on prompts and solutions, before a score is
  published.
- pass@k for k = 10 needs n ≥ 10 samples, and n ≥ 20 for low variance. The CodeGen paper uses
  n = 200, so our pass@10 has more variance than theirs.
- For Ember, report the verbatim and the stripped HumanEval prompt (the right one depends on how
  its tokenizer handles a trailing newline), plus MBPP with this zero-shot prompt.
