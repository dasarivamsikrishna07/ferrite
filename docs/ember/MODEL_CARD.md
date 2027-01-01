---
license: {{MODEL_LICENSE}}
language:
- code
tags:
- code
- python
- ferrite
- from-scratch
- text-generation
datasets:
- bigcode/starcoderdata
- bigcode/the-stack-smol
pipeline_tag: text-generation
---

# Ember 100M: a Python code model trained from scratch with Ferrite

Ember is a small (88,099,584 parameters) decoder-only language model for Python code. It was trained
from random initialisation with [Ferrite](https://github.com/dasarivamsikrishna07/ferrite), a deep
learning framework written from scratch in Rust: its tensor library, autograd, CUDA backend (its
own kernels compiled with NVRTC, NVIDIA's cuBLAS for the matrix multiplies), fp16 mixed
precision, data-parallel trainer, tokenizer and inference code. No PyTorch, JAX or Hugging Face
training code was used at any stage, and no pretrained weights went into it.

It is a base model that continues code. It is not instruction-tuned, not a chat model, and at this
size it is not a useful coding assistant. It exists to show the whole pipeline working end to end.

> **Drafting note (remove before upload):** every `{{...}}` is filled from the final run's
> `eval/summary.json` and `docs/ember/main-run.md`. `ember/release/export.py --upload` refuses a
> card that still has one.

## Model

| | |
|---|---|
| Parameters | 88,099,584 (tied input/output embedding counted once) |
| Architecture | decoder-only transformer, pre-norm: 12 layers, width 768, 12 query heads and 4 key/value heads (grouped-query attention, head size 64), RMSNorm, rotary position embeddings (RoPE), SwiGLU MLP (hidden 2,048), no biases, tied embeddings |
| Context | 1,024 tokens |
| Vocabulary | 16,384 (byte-level BPE, see [Tokenizer](#tokenizer)) |
| Weights | `model.safetensors`: f32, Ferrite tensor names (not a `transformers` layout). `model-int4.safetensors`: weight-only INT4 (group 32, f32 scales, embedding/head INT8), `model-int8.safetensors`: INT8, both made with `ferrite-train quantize` |
| Checkpoint | step {{FINAL_STEP}} of 9,540, the lowest validation loss of the run ({{FINAL_VAL_LOSS}}); sha256 `{{CKPT_SHA256}}` |

The files load with Ferrite only (`ferrite-train generate`, `ferrite-gen`); there is no
`transformers` integration. `config.json` records the shape, the training settings and the
checkpoint's sha256.

## Tokenizer

`tokenizer.json` is Ferrite's own format (`ferrite-tok` v1 JSON, not the `tokenizers` library's):
a GPT-2-style byte-level BPE with the GPT-2 pre-tokenizer, 256 byte tokens + 16,124 merges + 4
special tokens: `<|endoftext|>` = 16380 (end of document), and `<|fim_prefix|>` 16381,
`<|fim_middle|>` 16382, `<|fim_suffix|>` 16383, which are reserved and were **never used in
training** (no fill-in-the-middle). It was trained with `ferrite-train train-tokenizer` on the
Python files of `bigcode/the-stack-smol` (commit `4a6938ce`, 9,149 files after filtering). sha256 of
the canonical tokenizer: `0eee844512c5ca6b96f1dcb6785b727c781c827eac4f0c55f0191b0d005bcdd4`. On
held-out Python it uses about 0.287 tokens per byte.

## Training data

**`bigcode/starcoderdata`, `python/` subset**, revision `9fc30b578cedaec69e47302df72cf00feed7c8c4`,
the first 11 of its 59 parquet files (`train-00000` … `train-00010-of-00059.parquet`).

Processing (Ferrite's pipeline, `docs/ember/data-starcoder.md` in the repository):

- 2,398,869 files read; a leading `<reponame>`/`<filename>`/`<gh_stars>` metadata line removed
  where present; line endings normalised.
- Filtered by size (50 B – 100 kB), line length, alphanumeric fraction, non-ASCII share, NUL and
  special-token strings, and auto-generated markers.
- **Decontaminated against HumanEval and MBPP** (the revisions used for evaluation below):
  345 files removed.
- Exact (sha256) and near (MinHash, Jaccard ≥ 0.85) deduplication.
- Split by repository: 2,284,750 files / **2,910,738,080 tokens** for training and 11,307 files
  from 4,150 held-out repositories / 14,579,194 tokens for validation.

Training saw {{TRAIN_TOKENS}} tokens ({{TRAIN_EPOCHS}} of one epoch; no token repeated).

### Licence and terms of the data

StarCoderData is derived from The Stack, whose licence field is `other` and whose
**Terms of Use for The Stack** apply (accepted on the dataset page before download). In summary:

1. The Stack is a collection of source code from repositories with various licenses. Any use of
   all or part of the code gathered in The Stack must abide by the terms of the original
   licenses, including attribution clauses when relevant; the dataset provides provenance
   information for each data point.
2. The Stack is regularly updated to enact validated data removal requests, and users agree to
   update to the most recent usable version specified by the maintainers.
3. To host, share, or otherwise provide access to The Stack dataset, one must include the Terms of
   Use and require users to agree to them.

The full text is on the [The Stack dataset page](https://huggingface.co/datasets/bigcode/the-stack#terms-of-use-for-the-stack).
This repository does **not** redistribute any training data, only model weights. The tokenizer's
training corpus, `bigcode/the-stack-smol`, is a sample of The Stack under the same terms.

Attribution: the training data is **StarCoderData by BigCode** (`bigcode/starcoderdata`), built
from **The Stack** (Kocetkov et al., 2022, "The Stack: 3 TB of permissively licensed source code",
arXiv:2211.15533), prepared for StarCoder (Li et al., 2023, "StarCoder: may the source be with
you!", arXiv:2305.06161).

## Training

| | |
|---|---|
| Objective | next-token prediction (causal LM), documents separated by `<|endoftext|>` |
| Optimizer | AdamW, peak learning rate 6e-4, linear warmup 300 steps, cosine decay to 6e-5 over 9,540 steps, weight decay 0.1, gradient clipping 1.0 |
| Batch | 4 sequences × 64 accumulation steps × 1,024 tokens = 262,144 tokens per step |
| Precision | fp16 matrix multiplies with f32 master weights and optimizer state, dynamic loss scaling |
| Seeds | model seed 1337, data seed 0; resumable bit-identically from any checkpoint |
| Framework | Ferrite `ferrite-train`, CUDA backend; data-parallel over 2 GPUs on Kaggle |

### Compute

The run was trained in resumable segments on two platforms:

| segment | hardware | steps | notes |
|---|---|---|---|
| 1 | Modal, 1× NVIDIA A10G | 0 → 760 | 199,229,440 tokens; ~19,000 tokens/s; $3.76 of Modal compute |
| 2 | Kaggle, 2× NVIDIA T4 (data parallel) | 760 → 2,310 | 39,527 s session; 15,954 tokens/s median for the first 2.5 h, then ~9,400 tokens/s (GPUs idle waiting on the host) |
| {{FURTHER_SEGMENTS}} | | | |

Total: {{TOTAL_GPU_HOURS}} GPU-hours. Energy use and emissions were not measured.

## Evaluation

Greedy decoding (pass@1, one sample per problem), max 512 new tokens, prompts and stop sequences as
in bigcode-evaluation-harness; every completion executed against the benchmark's tests in a
sandboxed container with no network access, 20 s timeout per program. Harness: `eval/ember_eval` +
`eval/ferrite-gen` in the Ferrite repository, validated against published numbers for
codegen-350M-mono and tiny_starcoder_py (`eval/README.md`). Results file: `eval/summary.json`.

| benchmark | Ember 100M (f32) | Ember 100M (INT4) |
|---|---:|---:|
| HumanEval pass@1 (164 problems, stripped prompt) | {{HUMANEVAL_STRIPPED_PASS1}} | {{HUMANEVAL_STRIPPED_PASS1_INT4}} |
| HumanEval pass@1 (verbatim prompt, see below) | {{HUMANEVAL_PASS1}} | |
| MBPP sanitized pass@1 (257 problems, zero-shot docstring prompt) | {{MBPP_PASS1}} | {{MBPP_PASS1_INT4}} |
| validation perplexity ({{PPL_TOKENS}} held-out tokens) | {{PPL_F32}} | {{PPL_INT4}} |

The stripped prompt (`prompt.strip()`, as bigcode-evaluation-harness does) is the meaningful
HumanEval number for Ember: its tokenizer attaches indentation to the following token, so after
the verbatim prompt's bare trailing newline the model tends to start a new top-level `def` or `#`,
which ends the completion empty.

For scale, with the same harness: `bigcode/tiny_starcoder_py` scored 9.15% on HumanEval (greedy,
stripped prompt) and `Salesforce/codegen-350M-mono` 13.41% (pass@1 from 20 samples at T = 0.2;
its paper reports 12.76%). MBPP numbers depend on the
prompt format and are not comparable with 3-shot MBPP results elsewhere.

Decode speed on CPU (batch 1, greedy, 4 threads, a Modal CPU container): f32 {{DECODE_F32}}
tokens/s, INT4 {{DECODE_INT4}} tokens/s.

## Use

Intended: research and education on training language models from scratch; a small local Python
completion model; a baseline for Ferrite. Not intended: production code generation, security-
sensitive code, or anything where wrong code causes harm.

Run it on a laptop CPU (INT4, about 59 MiB):

```bash
git clone https://github.com/dasarivamsikrishna07/ferrite && cd ferrite
cargo build --release -p ferrite-train --bin ferrite-train
huggingface-cli download {{HF_REPO_ID}} --local-dir ember
./target/release/ferrite-train generate --ckpt ember/model-int4.safetensors \
    --tokenizer ember/tokenizer.json --prompt 'def fibonacci(n):' --tokens 128 --temperature 0
```

(`--temperature 0.2 --top-k 40` for sampled output; `--ckpt ember/model.safetensors` for the f32
weights; `--stream` to print tokens as they come.)

## Limitations and risks

- **Small and weak.** 88M parameters and {{TRAIN_TOKENS}} tokens: expect syntactically plausible
  Python that is often wrong. Check every output.
- **Python only**, English comments mostly. Other languages were not in the training data.
- **Base model.** It continues text; it does not follow instructions and has no safety tuning.
- **Memorisation and licences.** It can reproduce fragments of its training code, which came from
  repositories under various licences, some requiring attribution. If output looks like a
  verbatim copy of existing code, treat it under that code's licence.
- **Personal data and secrets.** Source code on GitHub contains names, emails and occasionally
  credentials. Filtering does not guarantee none were learned; do not use outputs as if they were
  free of personal data.
- **Benchmarks** are public. The training data was decontaminated against HumanEval and MBPP by
  n-gram overlap (345 files removed), which reduces but cannot rule out contamination.
- **Context 1,024 tokens**; the FIM special tokens do nothing.

## Citation

```bibtex
@misc{ember2027,
  title  = {Ember: a Python code model trained from scratch with the Ferrite Rust framework},
  author = {Dasari, Vamsi Krishna},
  year   = {2027},
  url    = {https://huggingface.co/{{HF_REPO_ID}}}
}
```
