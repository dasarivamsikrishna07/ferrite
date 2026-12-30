# Experiment log

One entry per experiment, newest last. Every number links to raw logs. Strong claims need several
seeds; single-seed results are labelled as such.

## E01: modern transformer upgrades at 0.82M parameters (2026-12-22 to 24)

- **Write-up:** [experiments/01-modern-upgrades.md](experiments/01-modern-upgrades.md). Raw logs are in `experiments/01-modern-upgrades/data/`.
- **Setup:** character-level, Django docs (1.7 MB), 2,500 steps, batch 16×128, the same data order and LR schedule for every run, and parameter counts matched within 0.6%.
- **Final validation loss:**
  - GPT-2 baseline (3 seeds): 1.2538 / 1.2671 / 1.2721, a spread of about 0.018
  - +RMSNorm 1.2762
  - +GQA 1.2680
  - +RoPE 1.1533
  - +SwiGLU 1.1669
  - all four (Llama-style) **1.0834**
- **Reading:**
  - RoPE, SwiGLU and the combined Llama-style model beat the baseline by far more than its seed spread.
  - RMSNorm and GQA are within noise.
- **Limitations:**
  - one seed per variant
  - validation is 8 fixed batches (16,384 characters)
  - character-level and tiny scale, so the results may not transfer to BPE models at 10M+ parameters
  - tokens/s is not comparable between runs, because they shared the CPU
- **Also found** (write-up, analysis section):
  - The gains are not additive: the Llama-style gain (−0.181) is smaller than RoPE (−0.111) plus SwiGLU (−0.097). With one seed, interaction and noise can't be separated.
  - The stronger variants show the widest train–val gap at step 2,500 (baselines 0.076–0.089, Llama-style 0.154), and their val loss rose slightly after step 2,300. This is a possible early sign of overfitting after 3.3 passes over the text.
- **Provenance gap:** `data/django_docs.txt` is git-ignored. Its SHA-256 is recorded in the write-up, but its origin isn't.
- **Verified 2026-12-24:** the lead independently recomputed the baseline mean (1.26433), sd (0.00944) and every delta from the raw `log.csv` files; all match.
- **Next:** repeat with ≥3 seeds per variant and a larger validation set on the M4 data pipeline.

## E02: M5, 5.36M-parameter Llama-style model on TinyStories V2 (2026-12-25 to 30)

- **Raw logs:** [experiments/02-tinystories-m5/](experiments/02-tinystories-m5/) (`log.csv`, `run.txt`, `samples.txt`).
- **Setup:** 6 layers, width 256, GQA 8/4, RoPE, SwiGLU, RMSNorm, ctx 256, BPE-4096; 6,000 steps of 8,192 tokens (49.2M tokens, ~0.09 epoch); lr 1e-3 cosine to 1e-4; laptop CPU.
- **Result (single seed):** val loss 8.383 -> 2.284 (step 1000) -> 1.808 (4000) -> **1.7102** (6000), perplexity 5.53; still improving at the end.
- **Reading:** the training stack (M4 data pipeline, resume, accumulation) runs a multi-day job end to end, including a stop-and-resume at step 1500 and a 4.5-day laptop sleep. The model writes fluent simple stories.
- **Limitations:** one seed; under one epoch; loss is per BPE-4096 token, so it can't be compared directly with published TinyStories numbers.
