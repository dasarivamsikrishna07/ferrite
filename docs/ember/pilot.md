# Ember pilot: 30M model, fp16, one T4 (pipeline shake-out)

Date: 2026-12-25 (training) to 2026-12-26 (evaluation). Branch `ember-pilot`. This was a shake-out
of the full path (train on the GPU, checkpoint, `ferrite-gen --ckpt`, execute HumanEval/MBPP). It
was not the real Ember run. Every number below comes from a Kaggle log that was downloaded to
`C:\Users\dasari\audit\kaggle\pilot\final\` (`train\` and `eval\`). Copies of the small files are
in [`ember/pilot/results/`](../../ember/pilot/results/).

## Summary

| | |
|---|---|
| Model | 31,498,752 params. Llama-style: 8 layers, width 512, 8 query / 4 KV heads (GQA), RoPE, RMSNorm, SwiGLU, no biases, ctx 512, vocab 16,384 (`ember-code-16k`). Same shape as `bench_train_step --preset 30m` |
| Data | `ember-smol-tokens`: 16,246,565 train / 317,652 val tokens (the-stack-smol Python; see [data-pipeline.md](data-pipeline.md)) |
| Training | 7,350 steps × 8,192 tokens = **60,211,200 tokens (3.71 epochs)**, fp16 GEMMs with f32 master weights, `--device cuda`, one T4 |
| Wall time | train command 2,486 s (41.4 min). The whole session script took 2,544 s, including the 37 s build |
| Throughput | **26,288 tokens/s** (median of the 117 log intervals with no eval). **24,264 tokens/s** over the whole run, including 30 evaluations, 15 checkpoints and samples |
| Best val loss | **2.4055** at step 7,000 (3.53 epochs). Final: 2.4061 |
| Overfitting | val loss never turned upward clearly. It flattened in the last ~0.5 epoch while the train/val gap kept growing (0.03 → 0.57) |
| HumanEval / MBPP (greedy) | **0/164, 0/164 (stripped prompt), 0/257** = 0.00% everywhere, as expected. The end-to-end path works |
| GPU used | about **0.80 T4 session-hours** (one failed 2-minute start plus the 45-minute run). Evaluation ran on a CPU session |

## Configuration

[`ember/pilot/pilot-30m.conf`](../../ember/pilot/pilot-30m.conf). The resolved config is in
`results/train/run.txt`.

| Key | Value | Why |
|---|---|---|
| `batch_size × grad_accum × ctx_len` | 16 × 1 × 512 = 8,192 tokens/step | batch 16 fits (10,467 MiB in use) and matched the M8 bench's best 30M fp16 throughput |
| `steps` | 7,350 | 60.2M tokens ≈ 3.7 epochs, the budget given for the pilot |
| `lr`, `min_lr`, `warmup` | 1e-3 → 1e-4, cosine over all steps, 200 warmup steps | 1e-3 was stable at this shape in the M8 300-step runs |
| `weight_decay`, `clip` | 0.1, 1.0 | defaults |
| `eval_interval`, `eval_iters` | 250, 40 batches × 16 × 512 = 327,680 tokens | a fixed validation set, the same windows at every eval, about the size of the val split |
| `ckpt_interval` | 500 | also writes a 64-token CPU sample (prompt `def`, T = 0.8, top-k 40) |
| `precision`, `device` | fp16, cuda | M8 loss scaling: initial 2^16, ×2 after 2,000 clean steps |
| `seed`, `data_seed` | 1337, 0 | defaults |

The `best.safetensors` sha256 is `85d08e964e746a8b836c079c6b0c39b569e0f480d08dc272880340b98b8426cd`
(126,000,480 bytes). The eval session's `checkpoint.log` shows the same hash.

## Loss curve

The train loss is the logged loss of that step's batch (one batch, so it is noisy). The val loss is
the mean over the fixed 327,680-token set. Gap = val − train. Epochs = tokens / 16,246,565.

| Step | Tokens seen | Epochs | Train loss | Val loss | Gap | Elapsed (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.00 | | 9.8092 | | 4.6 |
| 250 | 2,048,000 | 0.13 | 4.9662 | 4.9969 | 0.031 | 86.1 |
| 500 | 4,096,000 | 0.25 | 4.3041 | 4.3341 | 0.030 | 168.8 |
| 750 | 6,144,000 | 0.38 | 3.6636 | 3.7144 | 0.051 | 254.0 |
| 1000 | 8,192,000 | 0.50 | 3.3020 | 3.3893 | 0.087 | 336.9 |
| 1250 | 10,240,000 | 0.63 | 3.0787 | 3.1733 | 0.095 | 422.3 |
| 1500 | 12,288,000 | 0.76 | 2.8610 | 3.0360 | 0.175 | 505.1 |
| 1750 | 14,336,000 | 0.88 | 2.7310 | 2.9367 | 0.206 | 590.5 |
| 2000 | 16,384,000 | 1.01 | 2.7109 | 2.8556 | 0.145 | 673.3 |
| 2250 | 18,432,000 | 1.13 | 2.5801 | 2.7962 | 0.216 | 758.7 |
| 2500 | 20,480,000 | 1.26 | 2.5219 | 2.7396 | 0.218 | 841.5 |
| 2750 | 22,528,000 | 1.39 | 2.4739 | 2.7022 | 0.228 | 927.0 |
| 3000 | 24,576,000 | 1.51 | 2.3780 | 2.6612 | 0.283 | 1010.0 |
| 3250 | 26,624,000 | 1.64 | 2.3464 | 2.6238 | 0.277 | 1095.5 |
| 3500 | 28,672,000 | 1.76 | 2.3014 | 2.5987 | 0.297 | 1178.4 |
| 3750 | 30,720,000 | 1.89 | 2.2110 | 2.5775 | 0.366 | 1263.9 |
| 4000 | 32,768,000 | 2.02 | 2.2031 | 2.5470 | 0.344 | 1346.8 |
| 4250 | 34,816,000 | 2.14 | 2.1254 | 2.5216 | 0.396 | 1432.2 |
| 4500 | 36,864,000 | 2.27 | 2.1125 | 2.5030 | 0.390 | 1515.2 |
| 4750 | 38,912,000 | 2.40 | 2.0483 | 2.4900 | 0.442 | 1600.7 |
| 5000 | 40,960,000 | 2.52 | 2.0162 | 2.4773 | 0.461 | 1683.7 |
| 5250 | 43,008,000 | 2.65 | 1.9940 | 2.4618 | 0.468 | 1769.2 |
| 5500 | 45,056,000 | 2.77 | 1.9495 | 2.4454 | 0.496 | 1852.2 |
| 5750 | 47,104,000 | 2.90 | 1.9802 | 2.4376 | 0.457 | 1937.7 |
| 6000 | 49,152,000 | 3.03 | 1.9297 | 2.4269 | 0.497 | 2020.5 |
| 6250 | 51,200,000 | 3.15 | 1.8711 | 2.4205 | 0.549 | 2106.0 |
| 6500 | 53,248,000 | 3.28 | 1.8581 | 2.4142 | 0.556 | 2189.0 |
| 6750 | 55,296,000 | 3.40 | 1.8802 | 2.4107 | 0.531 | 2274.6 |
| **7000** | **57,344,000** | **3.53** | 1.8593 | **2.4055** | 0.546 | 2357.6 |
| 7250 | 59,392,000 | 3.66 | 1.8367 | 2.4086 | 0.572 | 2443.1 |
| 7350 | 60,211,200 | 3.71 | 1.8325 | 2.4061 | 0.574 | 2479.0 |

**Where it overfits.** The val loss did not reach a clear minimum followed by a rise. It kept
falling to step 7,000 (3.53 epochs, the best checkpoint). After that it moved by +0.003 and
−0.0025, which is flat. The repetition shows up elsewhere:

- The generalisation gap was 0.03 for the first quarter-epoch. It started opening at about 0.75
  epochs and was 0.15–0.22 around epoch 1, 0.34 at epoch 2, 0.50 at epoch 3 and 0.57 at the end.
- Val improvement per epoch fell fast: −6.95 in epoch 1 (9.81 → 2.86), −0.31 in epoch 2
  (2.86 → 2.55), −0.12 in epoch 3 (2.55 → 2.43) and −0.02 in the last 0.7 epoch. Over that same
  last stretch the train loss fell another 0.10.
- These two effects can't be separated in one run. The cosine schedule was still lowering the LR
  until the end, which helps val loss, and the data was repeating. A run with a 1–2-epoch cosine
  would be needed to say whether stopping earlier gives the same val loss for less compute.

In practice: on this corpus, the useful learning for a 30M model was nearly over by about
2.5 epochs (~40M tokens). Anything after that mostly memorised the training set.

For scale: 2.4055 nats/token at 0.2885 tokens/byte (the val split's compression) is about
**1.00 bits per byte**. This is computed from the two measured numbers. The val set is 40 fixed
windows, not an exact pass over the split.

## Throughput and the GPU

- Step intervals with no eval: median **26,288 tokens/s** (range 20,951–27,471; the slowest is
  the first interval, which includes start-up). The M8 bench measured 26,943 tokens/s for this
  preset at batch 16 fp16, so the CLI training loop runs at bench speed.
- Intervals that contain an evaluation: median 20,149 tokens/s. One 327,680-token evaluation
  costs about 4–5 s.
- The whole run: 60,211,200 tokens in 2,479 s of training-loop time = **24,264 tokens/s**, about
  **87M tokens per T4-hour** for the 30M shape.
- `nvidia-smi` every 60 s (41 samples while training): 10,467 MiB in use, 100% utilisation, an
  average SM clock of 1,015 MHz, 65.8 W of the 70 W cap and 76.9 °C. The T4 was
  power-limited well below its 1,590 MHz boost clock. Kaggle attached two T4s; the run used one
  (Ferrite has no data parallelism yet).
- fp16 loss scaling: the scale grew 65,536 → 131,072 (step 2,000) → 262,144 (4,000) → 524,288
  (6,000). One step overflowed (step 6,598, NaN gradient norm at 524,288) and was skipped, and the
  scale went back to 262,144. No other step was skipped in 7,350.

## Samples during training

These are the 64-token samples written at each checkpoint (`results/train/samples.txt`, prompt
`def`, T = 0.8, top-k 40). Step 500 already has Python layout (indentation, `self`, `return`). By
step 2,500 it writes well-formed `__init__` / `@property` methods, but it repeats itself:

```python
def __init__(self, id=0):
        self._id = id
        self._id = id

    @property
    def index(self):
        return self._id
```

## Evaluation (HumanEval, MBPP, greedy)

Harness: `eval/` from branch `ember-eval` at `c24f88f`, copied into the Kaggle source bundle with
`git archive ember-eval eval` (not merged). Datasets are at the pinned revisions in
`results/eval/data_manifest.json`. Generation used `ferrite-gen --ckpt best.safetensors --tokenizer
ember-smol-tokens/tokenizer.json --temperature 0 --batch 8 --max-new-tokens 512` on a Kaggle CPU
session (4 × Xeon 2.20 GHz). Programs ran there with the harness's 20 s timeout.

| Run | Problems | pass@1 | Status counts | Non-empty completions | New tokens | Generation time |
|---|---:|---:|---|---:|---:|---:|
| sanity: canonical HumanEval / MBPP | 164 / 257 | 100% / 100% | all passed | | | |
| sanity: empty HumanEval / MBPP | 164 / 257 | 0% / 0% | | | | |
| pilot, HumanEval (verbatim prompt) | 164 | **0.00%** | 146 failed, 18 error | 22 | 32,269 | 5,932 s (5.4 tok/s) |
| pilot, HumanEval (stripped prompt) | 164 | **0.00%** | 63 failed, 101 error | 164 | 77,943 | 13,828 s (5.6 tok/s) |
| pilot, MBPP (zero-shot docstring prompt) | 257 | **0.00%** | 257 error | 257 | 130,365 | 9,711 s (13.4 tok/s) |

What the counts say:

- **Verbatim HumanEval:** after the prompt's trailing newline the model usually starts a new
  top-level `def` or `#` at once. Those are stop sequences, so 142/164 truncated completions are
  empty. This is the same failure the harness found for `tiny_starcoder_py`, and the reason for the
  stripped variant. The GPT-2-style pre-tokenizer attaches the indentation to the next token (see
  data-pipeline.md §3), so after a bare `\n` the likeliest continuation is a column-0 token.
- **Stripped HumanEval:** every completion is non-empty and indented as a function body. Failures:
  AssertionError 63, SyntaxError 49, RecursionError 22 (e.g. `return strlen(string)` inside
  `strlen`), NameError 10. 66 ran to the 512-token limit, mostly repeating lines.
- **MBPP:** 239/257 completions ran to the token limit. Errors: SyntaxError 177, NameError 71
  (usually a function name different from the one the tests call), IndentationError 9.

Sample completions (greedy, stripped prompt, scored text after truncation; the full set is in
`results/eval/pilot-30m-greedy-humaneval-stripped.json`; `results/eval/samples_humaneval.md` has
the verbatim-prompt versions, which are mostly empty):

| Problem | Completion (first lines) | Result |
|---|---|---|
| HumanEval/0 `has_close_elements` | `if isinstance(numbers, List):` / `return [numbers]` / `return [numbers]` | failed (AssertionError) |
| HumanEval/2 `truncate_number` | `if number < 0:` / `return 1`, repeated until the 512-token limit | failed (AssertionError) |
| HumanEval/7 `filter_by_substring` | `if isinstance(strings, List):` / `return [ ( [ ( 'abc', ( 'abc', ...` nested until the limit | error (SyntaxError: unterminated string) |
| HumanEval/23 `strlen` | `return strlen(string)` | error (RecursionError) |
| HumanEval/28 `concatenate` | `return list(map(str, list(strings))` | error (SyntaxError: `(` never closed) |

The model has learned the surface of Python: it uses the argument names, type checks, plausible
built-ins and correct indentation. It has not learned to solve anything, which is the expected 0%
for 31.5M params trained on 16M unique tokens.

**Generation speed is a finding.** At 5.4–13.4 new tokens/s, this 31.5M model generated more
slowly on the CPU than GPT-2 124M did through the same `ferrite-gen` (22.5–28.5 tokens/s,
docs/ember/eval.md). The HumanEval prompts average 136 tokens with this tokenizer, so prompt plus
512 new tokens is more than the 512-token context. The M10 notes say that past `ctx_len` the window
is re-prefilled at every step. GPT-2's context is 1,024, so it never hits this. That is the likely
cause, but it has not been measured separately. The three generation runs took 8.2 h of CPU
session time (29,633 s for the whole eval script). For the real Ember evaluation, either cap
`--max-new-tokens` so prompt plus completion fits in `ctx_len`, train at ctx ≥ 1,024, or add a
sliding KV cache.

## GPU time

| Session | Kernel | Hardware | Time | Outcome |
|---|---|---|---|---|
| 1 | `ember-pilot` v1 | T4 (×2 attached) | about 2 min | failed before the build: Kaggle had unpacked the `.tar.gz` source archive, so the script found no archive. The archives are now named `.targz`, and the scripts fall back to an unpacked tree |
| 2 | `ember-pilot` v2 | T4 (×2 attached) | 2,544 s of script time; push to completion about 45 min | the run of record |
| 3 | `ember-pilot-eval` v1 | CPU | 29,633 s | evaluation, no GPU |

GPU total: about **0.80 T4 session-hours**, against a 3-hour budget. Kaggle counts session time,
and both GPUs were attached although only one was used.

## What this implies for data

1. **Unique tokens limit learning long before compute does.** One T4 trains this shape on about
   87M tokens per hour. The whole 16.2M-token corpus is one epoch every 11 minutes. Past about 2.5
   epochs each extra epoch improved val loss by less than 0.1 nats while the gap kept growing. The
   corpus, not the GPU, is the constraint.
2. **For the 30M shape**, 20 tokens per parameter is about 630M tokens, which is 39× this corpus.
   That is about 7 T4-hours at the measured 24k tokens/s. This is the right size for a real pilot,
   and it needs the larger corpus (smollm-corpus-python, or starcoderdata as the fallback; see
   code-data.md).
3. **For Ember at 100M**, the 2–3B-token target means 2–3B *unique* tokens, or at most a few
   epochs over 0.5–1B. This pilot measured the cost of repetition only at 30M and 16M tokens. The
   literature (Muennighoff et al. 2023, "Scaling Data-Constrained Language Models") reports that up
   to about 4 epochs costs little. Our curve agrees qualitatively: epochs 2–3 still helped, but
   with sharply diminishing returns. That is a reference, not a result of this run.
4. **Evaluate with the stripped HumanEval prompt** for this tokenizer (or fix the trailing-newline
   effect, for example by token healing). With the verbatim prompt most completions are empty.

## Reproducing

- Scripts: [`ember/pilot/kaggle/`](../../ember/pilot/kaggle/). `push.sh train|eval` commits the
  worktree, builds `ferrite-src.targz` (`git archive HEAD`) and `eval-src.targz`
  (`git archive ember-eval eval`), publishes a new version of the private dataset
  `ember-pilot-src` and pushes the private kernel (`ember-pilot` with `--accelerator NvidiaTeslaT4`,
  or `ember-pilot-eval` on CPU, which reads `ember-pilot`'s output as a kernel source).
  `wait.sh KERNEL OUTDIR [pattern]` downloads the outputs.
- Commits: the training session ran `9eac1ce` (crate source unchanged from `main` `8e1f97c`). The
  eval session ran `9eac1ce` + `ember-eval` `c24f88f`. ferrite-gen built with `--locked` against
  main's crates.

## Observations (no code changed)

- A quoted value with leading or trailing spaces loses them. `sample_prompt = "def "` became `def`,
  because `TrainConfig::set` trims every value, including after the config-file parser has removed
  the quotes. `run.txt` also writes string values unquoted, so `#` or surrounding spaces would not
  survive a round trip. This affects only the sample prompt and was left alone. A fix would trim
  only unquoted values and quote strings when writing `run.txt`, with a test.
- The per-interval `tokens_per_s` in `log.csv` includes evaluation time when the interval contains
  an eval. Use the non-eval rows (or the final summary line) for throughput.
