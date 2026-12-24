# Experiment 01: which "modern" transformer upgrades matter at small scale?

GPT-2 (2019) and Llama (2023) are the same design: a stack of pre-norm residual blocks of causal attention
and an MLP. Between them, four changes became standard: **RMSNorm** instead of LayerNorm, **rotary
position embeddings (RoPE)** instead of a learned position table, a **SwiGLU** MLP instead of GELU, and
**grouped-query attention (GQA)** instead of one key/value head per query head (plus dropping Linear biases).
Papers report each as an improvement, usually at 100M–70B parameters with BPE tokens and GPU budgets.

This experiment asks the small-scale version of that question, on an engine written from scratch:

> With the parameter count, data, data order, steps and learning-rate schedule held fixed, which of those
> upgrades changes the validation loss of a ~0.82M-parameter character-level model by more than the
> run-to-run noise of the baseline itself?

Every upgrade was implemented in Ferrite's own autograd engine (forward and hand-written backward) and
measured on a laptop CPU. Each one is a switch on the same model (`ferrite_nn::Arch`), so every variant
differs from the baseline only in the component named. The plain GPT-2 configuration is bit-for-bit
unchanged (same parameters, names, init stream and arithmetic; its PyTorch golden test still gives loss
5.185013).

**Short answer.** RoPE and SwiGLU each lowered the final validation loss by about 0.10 nats per character,
roughly ten times the seed-to-seed spread of the baseline. All four changes together (the Llama-style
model) lowered it by 0.18. RMSNorm and GQA did not move the loss outside that spread. Each variant was
run with one seed, and the baseline with three.

Every number below was computed by [`01-modern-upgrades/plot.py`](01-modern-upgrades/plot.py) from the
raw logs in [`01-modern-upgrades/data/`](01-modern-upgrades/data/), except for the resume step numbers,
which come from the console logs (see [Interruptions and resumes](#interruptions-and-resumes)).

## Setup

**Model.** A decoder-only transformer (`ferrite_nn::Gpt`): 4 layers, model width 128, 4 attention heads,
context 128 characters, vocabulary 108 (every distinct character in the text). It has no dropout and
uses tied input/output embeddings, as in GPT-2. Each variant changes one field of `Arch`:

| run id | `train_char` flags (on top of the common ones) | norm | positions | MLP | kv heads | Linear bias | MLP hidden | params | vs baseline |
|---|---|---|---|---|---:|---|---:|---:|---:|
| `baseline-s1337` | (none) | LayerNorm | learned | GELU | 4 | yes | 512 | 823,552 | +0.00% |
| `baseline-s1` | `--seed 1` | LayerNorm | learned | GELU | 4 | yes | 512 | 823,552 | +0.00% |
| `baseline-s2` | `--seed 2` | LayerNorm | learned | GELU | 4 | yes | 512 | 823,552 | +0.00% |
| `rmsnorm` | `--norm rms` | RMSNorm | learned | GELU | 4 | yes | 512 | 822,400 | −0.14% |
| `rope` | `--pos rope` | LayerNorm | RoPE | GELU | 4 | yes | 528 | 823,616 | +0.01% |
| `swiglu` | `--mlp swiglu` | LayerNorm | learned | SwiGLU | 4 | yes | 344 | 828,352 | +0.58% |
| `gqa` | `--kv-heads 2` | LayerNorm | learned | GELU | 2 | yes | 576 | 823,296 | −0.03% |
| `llama` | `--llama --kv-heads 2` | RMSNorm | RoPE | SwiGLU | 2 | no | 400 | 825,984 | +0.30% |

(Parameter counts and MLP widths are copied from each run's `run.txt`.)

**Equal parameter counts.** `--match-params` picks the MLP hidden width (a multiple of 8) that brings the
total parameter count closest to the GPT-2 model's. So a variant that removes parameters, such as RoPE
(no position table) or GQA (smaller K/V projections), gets a slightly wider MLP, and one that adds
parameters, such as SwiGLU (three matrices instead of two), gets a narrower one. All counts are within
0.6% of the baseline. Strictly, a variant therefore differs from the baseline in the named component
*and* in its MLP width. That is the usual way to compare architectures at equal size, but it is part of
what was measured.

**Data.** `data/django_docs.txt`: 1,711,052 characters of Django's reStructuredText documentation (the
file is git-ignored and its provenance is not recorded in the repository; its SHA-256 is
`4753965a8e4651712a8e176d6900cc8c38143671eb3c50b1e2d9ca7f5304ca8b`). The first 90% is the training text
(1,539,946 characters) and the last 10% is the validation text (171,106 characters).

**Fixed budget (identical for every run).**
- 2,500 AdamW steps (weight decay 0.1), each on a batch of 16 sequences of 128 characters. That is
  5,120,000 training characters, about 3.3 passes over the training text.
- Learning rate: 100 warm-up steps, then cosine decay from 1e-3 to 1e-4 at step 2,500. Gradients are
  clipped to global norm 1.0.
- Data order: batches are drawn from one fixed xorshift stream (`SAMPLER_SEED`). `--seed` changes only
  the weight initialisation, so every run sees exactly the same batches in the same order.
- Validation: every 100 steps (and at step 1), the mean loss over the same 8 batches of 16×128 characters
  from the validation text, drawn once from `VAL_SEED`. That is 16,384 characters, scored identically
  at every evaluation and in every run. "Loss" means mean cross-entropy in nats per character.

**Hardware.** One laptop, Intel Core i5-1235U (10 cores / 12 threads), CPU only. Under sustained load the
CPU ran throttled, at about half its base clock.

### Interruptions and resumes

The runs were made with up to three lanes of `run.ps1` running at once. Some processes were killed by the
OS or stopped when the driver lost its connection, and `run.ps1` / `train_char` resumed them. A resume
reloads the checkpoint (weights, AdamW moments, step, data-sampler state), which is written every 250
steps. The continued run is bit-identical to one that never stopped (`resume_is_bit_identical` and
`resume_is_bit_identical_llama_style` in `ferrite-nn/tests/checkpoint.rs`). From the console logs
(`runs/a01/<id>.console.log`):

| run | what happened |
|---|---|
| `baseline-s1337` | resumed from the step-1,750 checkpoint twice; each time it reproduced val 1.3531 at step 1,800 |
| `rope` | resumed from step 1,500; it recomputed steps 1,600 and 1,700 with identical val (1.2258, 1.2185) and train loss |
| `swiglu` | resumed from step 1,750; it reproduced val 1.2242 at step 1,800 |
| `gqa` | resumed from step 1,000 |
| `baseline-s2`, `rmsnorm` | killed after step 100, before the first checkpoint, so they restarted from step 0. The repeated steps 1 and 100 match the first attempt exactly |
| `baseline-s1`, `llama` | ran without interruption |

Two log columns are affected by a resume. The `train_loss` on the first row after a resume averages
only the steps since the resume, not the last 100 steps; for example, `baseline-s1337` logged 1.3063 at
step 1,800 before the kill and 1.2876 after it, with the same val loss. And `elapsed_s` and `tok_per_s`
restart at every resume.

**Thread count does not change results.** Every kernel sums in a fixed order, and training the same run
with 4 and with 12 threads gave byte-identical checkpoints. Running lanes side by side therefore cannot
change any loss. It does change speed, which is why speed is not reported here (see below).

## How to reproduce

From the repository root, on Windows / PowerShell:

```powershell
# 1. build the trainer (run.ps1 expects it in target-agent\)
cargo build -p ferrite-nn --release --example train_char --target-dir target-agent

# 2. all eight runs, one after another (data\django_docs.txt must exist)
powershell -File docs/experiments/01-modern-upgrades/run.ps1 -Steps 2500

#    or in parallel lanes, one per window; each lane takes the next unclaimed run
$env:RAYON_NUM_THREADS = 4; powershell -File docs/experiments/01-modern-upgrades/run.ps1 -Steps 2500

# 3. charts and the results table, from the copied logs
python docs/experiments/01-modern-upgrades/plot.py
```

`-Steps 2500` is required: the script's default is 2,000, and a checkpoint refuses to resume under a
different `--steps`, because the LR schedule would change. A single run is, for example:

```
train_char data\django_docs.txt --steps 2500 --out runs\a01\llama --match-params --llama --kv-heads 2
```

`run.txt` in each run directory records the exact command. `run.ps1` copies each run's `log.csv`,
`run.txt` and `samples.txt` into `01-modern-upgrades/data/` (`runs/` is git-ignored). `plot.py` uses only
the Python standard library.

## Results

Final validation loss at step 2,500 (the full table is printed by `plot.py`):

| run id | variant | params (vs GPT-2) | MLP hidden | final val loss | Δ vs baseline mean | Δ / baseline sd | best val (step) |
|---|---|---:|---:|---:|---:|---:|---:|
| `a01/baseline-s1337` | GPT-2 baseline (seed 1337) | 823,552 (+0.00%) | 512 | 1.2721 | +0.0077 | +0.8 | 1.2702 (2,300) |
| `a01/baseline-s1` | GPT-2 baseline (seed 1) | 823,552 (+0.00%) | 512 | 1.2538 | -0.0105 | -1.1 | 1.2531 (2,400) |
| `a01/baseline-s2` | GPT-2 baseline (seed 2) | 823,552 (+0.00%) | 512 | 1.2671 | +0.0028 | +0.3 | 1.2642 (2,400) |
| `a01/rmsnorm` | +RMSNorm | 822,400 (-0.14%) | 512 | 1.2762 | +0.0118 | +1.3 | 1.2758 (2,400) |
| `a01/rope` | +RoPE | 823,616 (+0.01%) | 528 | 1.1533 | -0.1110 | -11.8 | 1.1492 (2,300) |
| `a01/swiglu` | +SwiGLU | 828,352 (+0.58%) | 344 | 1.1669 | -0.0974 | -10.3 | 1.1624 (2,300) |
| `a01/gqa` | +GQA (2 kv heads) | 823,296 (-0.03%) | 576 | 1.2680 | +0.0036 | +0.4 | 1.2680 (2,500) |
| `a01/llama` | all (Llama-style) | 825,984 (+0.30%) | 400 | 1.0834 | -0.1809 | -19.2 | 1.0777 (2,300) |

Baseline (GPT-2, 3 init seeds), final val loss: 1.27207, 1.25381, 1.26710. Mean **1.26433**, sample
standard deviation **0.00944**, range 1.25381–1.27207 (spread **0.01826**).

![Validation loss curves](01-modern-upgrades/loss-curves.svg)

![Final validation loss per run](01-modern-upgrades/final-loss.svg)

## Analysis

The yardstick is the baseline's own seed-to-seed variation. Three GPT-2 models that differ only in their
initial weights end 0.018 apart (sd 0.0094). A variant run with one seed has at least that much noise of
its own, so a difference smaller than about 0.02 says nothing.

| variant | Δ vs baseline mean | in baseline sd | distance outside the baseline range | verdict |
|---|---:|---:|---:|---|
| RMSNorm | +0.0118 | +1.3 | 0.0041 above the max | not distinguishable from noise |
| RoPE | −0.1110 | −11.8 | 0.1005 below the min | clear improvement |
| SwiGLU | −0.0974 | −10.3 | 0.0869 below the min | clear improvement |
| GQA (2 kv heads) | +0.0036 | +0.4 | inside the range | no measurable change |
| Llama-style (all four + no bias) | −0.1809 | −19.2 | 0.1704 below the min | largest improvement |

- **RoPE** and **SwiGLU** are each about 0.1 nats per character better, about ten baseline standard
  deviations and far outside the seed range. The curves show the gap opening early: at step 1,000, RoPE
  is at 1.375 and SwiGLU at 1.423, while the baselines are at 1.637–1.652. The gap then narrows but
  persists to the end.
- **The Llama-style model** combines all four changes and drops the Linear biases. It is 0.18 better than
  the baseline mean (1.0834 vs 1.2643). It is the lowest curve at every evaluation from step 100 on.
  Its gain is smaller than the RoPE and SwiGLU gains added together (−0.2084). With one seed per run and
  with no-bias never tested alone, this cannot say whether that reflects an interaction between the
  changes or noise.
- **RMSNorm** ended 0.0118 above the baseline mean, just outside the seed range (by 0.004). With three
  baseline seeds and one RMSNorm seed, that is not evidence that it hurts. The fair reading is "no
  measurable effect on loss at this scale". RMSNorm's usual argument is compute (no mean subtraction, no
  bias), and this study does not measure compute.
- **GQA** with 2 key/value heads (half the K/V projections, with the saved parameters moved into the MLP)
  ended 0.0036 above the mean, inside the seed range. Sharing K/V heads cost nothing measurable here, and
  saving that memory is why GQA exists (see below).
- **Overfitting.** The better models also show a larger gap between training and validation loss at
  step 2,500: 0.076–0.089 for the baselines, 0.114 for RoPE, 0.127 for SwiGLU and 0.154 for Llama-style.
  Their validation loss also rose slightly between step 2,300 and 2,500 (by 0.004–0.006), while the
  baselines stayed flat. The training loss is a running mean over the last 100 training batches, not a
  clean evaluation, but the pattern suggests the stronger models start to overfit within the 3.3 passes.

**Samples.** Each checkpoint writes a 300-character sample: temperature 0.8, top-k 20, a fixed sampling
seed, and the first 16 characters of the text as the prompt. These are the first lines after the prompt
at step 2,500 (from `data/<id>.samples.txt`). The baseline (`baseline-s1337`, final val 1.2721):

```text
Sometion doging migrations provides to different called objects the
starticure when you database of the first of a working in the
templates of you're name to installe their some hand installing. The contain
```

The Llama-style model (final val 1.0834):

```text
Sometime a URL pattern to point a particular :class:`~django.db.models.query.QuerySet`. If a
:class:`~django.views.decorators.cache.cache` can be featured in your
``Manager`` clauses. In the password of the view backends to handle behaviors,
```

The Llama-style sample spells more words correctly and reproduces Sphinx cross-references
(`` :class:`~django...` ``) with plausible module paths. Neither sample makes sense. These are single
samples from one sampling seed, so they illustrate the loss difference but do not measure it.

## What this does NOT show

- **One seed per variant.** The baseline has three seeds; each variant has one. The noise estimate comes
  from three numbers, so the standard deviation is itself rough. The RoPE, SwiGLU and Llama-style effects
  are 5–10× the whole baseline min–max spread (0.097–0.181 against 0.018), so they are very unlikely to be noise. Effects of 0.01 (RMSNorm,
  GQA) cannot be resolved either way.
- **A small validation set.** 8 batches = 16,384 characters, from one region of the validation text. The
  same characters are scored every time, which makes curves comparable, but a different or larger
  sample could shift every number by a similar small amount.
- **Tiny scale, characters not tokens.** About 0.82M parameters, a 108-character vocabulary, a 128-character
  context, a single text domain, 2,500 steps. Effects at 100M+ parameters with BPE tokens and long
  contexts may differ in size or sign. RoPE in particular matters more at long contexts, which were not
  tested.
- **Interactions.** Each change was tested alone, plus one model with all of them. Pairs, and no-bias on
  its own, were not run, so the Llama-style result cannot be split into its parts.
- **Untuned hyperparameters.** Every variant used the baseline's learning rate, warm-up, weight decay and
  initialisation. A variant that prefers a different learning rate is at a disadvantage here.
- **Memory and speed.** GQA's purpose is a smaller KV cache at inference: 2 instead of 4 key/value heads
  halves it. A loss-only study cannot show that benefit. Training speed is not reported either: runs
  shared a throttled CPU in up to three concurrent lanes, and the logged `tok_per_s` restarts at each
  resume. The `tok_per_s` and `elapsed_s` columns in the logs therefore cannot be compared between
  variants. A comparable solo speed measurement was not made for this write-up, because the machine was
  busy compiling at the time.

## Next steps

1. **At least 3 seeds per variant**, so that every variant has its own spread and small effects (RMSNorm,
   GQA, no-bias) can be resolved or ruled out. Add the missing single change (`--no-bias`) and the
   RoPE+SwiGLU pair to separate the Llama-style gain.
2. **A larger validation set** (for example, 64+ batches, or the whole 171k-character validation split)
   to reduce evaluation noise.
3. **Solo, back-to-back throughput measurements** per variant on an idle machine (same thread count,
   median of several runs), plus KV-cache memory for GQA at inference.
4. **Repeat at a more realistic scale once the data pipeline exists:** BPE-tokenised TinyStories with
   5–10M-parameter models, where the published claims are closer to applying.
