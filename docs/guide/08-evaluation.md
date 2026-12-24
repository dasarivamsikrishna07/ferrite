# 08 — Evaluation: measuring Ember honestly

Training loss tells you whether optimisation is working. It doesn't tell you whether the model is any
*good*, or how it compares with other models. Ember will be evaluated in three ways, each on held-out
data and each next to a named baseline. (This chapter is the evaluation plan: Ember has not been
trained yet, and none of these evaluators exists in the code. The one measured result so far is
[Experiment 01](../experiments/01-modern-upgrades.md), a character-level ablation reported by
validation loss with multiple baseline seeds, in the spirit of this chapter.)

1. **Validation loss / perplexity** on a fixed FineWeb-Edu shard, for Ember **and** for GPT-2 124M on
   the same shard.
2. **HellaSwag** accuracy (commonsense sentence completion), compared with published numbers.
3. **A sample gallery**: fixed prompts, fixed seeds, fixed sampling settings, shown unedited.

> **Status:** no Ember results exist yet. Everything below is the method plus *expected* ranges from
> `compute-research.md`. Results will be added as they are produced, each with the token count at which
> it was measured.

## 1. Validation loss and perplexity

**Definition.** The same cross-entropy as training (chapter 5 §1), computed with no gradient on a
held-out shard of about 10M tokens that is never trained on:

$$\mathcal L_{\text{val}} = -\frac{1}{N}\sum_{i=1}^N \log p_\theta(u_i \mid u_{<i}),\qquad \text{PPL} = e^{\mathcal L_{\text{val}}}.$$

How to read the numbers:

| Val loss (nats/token) | Perplexity | Meaning |
|---|---|---|
| 10.82 | 50,257 | uniform guessing over the vocabulary (initialisation) |
| ~7.5 | ~1,800 | roughly knows token frequencies (unigram level) |
| ~3.3 | ~27 | the GPT-2-small regime on web text |

**Rules that keep it honest:**

- **Same tokenizer, same data, same context length.** Loss per token depends on what a "token" is. A
  model with a different vocabulary isn't comparable on loss, only on per-byte metrics or on downstream
  tasks. This is one reason Ember keeps the GPT-2 tokenizer (chapter 4 §9).
- **Run GPT-2 124M on the same shard.** GPT-2 was trained on WebText, not FineWeb-Edu, so its published
  numbers on other datasets (e.g. 3.12 on OpenWebText, from nanoGPT's README) are not a fair reference.
  Evaluating it on *our* val shard gives a like-for-like baseline. Expect Ember to match or beat GPT-2
  on FineWeb-Edu loss well before it matches it on HellaSwag, partly because Ember is evaluated on the
  distribution it was trained on.
- **Fixed evaluation set and procedure.** The same shard, the same number of tokens and the same
  windowing at every checkpoint, so curves are comparable over time.
- **Report the token count.** "Val loss 3.4" means nothing without "at 1.0B tokens, schedule planned for
  2.5B" (see chapter 5 §4 on how the LR schedule affects mid-run checkpoints).

**Expected range** (compute-research, an estimate): a plain GPT-2 recipe at ~2.5B tokens lands around
**3.35–3.5** on FineWeb-Edu val. For context, llm.c reached a training loss of about 3.29 after 10B
FineWeb tokens, and modded-nanogpt reaches val loss 3.28 in under 330M tokens, but only with many
architecture and optimiser changes (Muon, rotary embeddings, QK-norm, ...)
([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)).

## 2. HellaSwag

**What it is.** [Zellers et al., 2019](https://arxiv.org/abs/1905.07830). Each example has a context (a
sentence or two, from ActivityNet captions or WikiHow) and four possible endings. One is the real
continuation. The other three were machine-generated and filtered adversarially so that they fool
language models of that era while being obviously wrong to humans (humans score about 95%). The
validation set has about 10k examples.

Example (paraphrased in the style of the dataset):

> *A man is standing on a ladder next to a house. He…*
> (A) picks up a paintbrush and starts painting the trim. ✔
> (B) jumps into the swimming pool holding the ladder.
> (C) begins to eat the ladder slowly.
> (D) is shown typing on a laptop underwater.

**How a language model is scored (no fine-tuning, no prompting tricks).** A base model can't "pick an
option", but it can say how likely each ending is:

1. For each of the 4 endings, build the sequence `context + ending` and tokenize it.
2. Run the model and take the log-probability of **each ending token** given everything before it.
3. Score the ending by its **average** log-probability per token (or its sum; see below).
4. The prediction is the highest-scoring ending. Accuracy = fraction correct.

```
context tokens   c1 c2 … cn | ending tokens e1 e2 … em
                             └── score = (1/m) Σ log p(e_j | c, e_<j)
predict argmax over the 4 endings
```

**Sum vs normalised.** Summing log-probabilities penalises long endings, because every extra token
adds a negative number. Normalising by length removes that bias. lm-evaluation-harness reports `acc`
(sum) and `acc_norm` (sum divided by the ending's length in characters, not tokens). Karpathy's build-nanogpt / llm.c
evaluation averages the per-token loss over the ending tokens. **Numbers from different variants are not
interchangeable.** Ember will use the same variant as the llm.c reference numbers it is compared with,
and say so explicitly.

**Why HellaSwag for a 124M model?** Most benchmarks (MMLU, ARC-challenge, ...) sit at random chance for
models this small, so they give no signal. HellaSwag moves smoothly and measurably as small models
improve, which is why llm.c and nanoGPT-style projects use it.

> [code reference: filled in after implementation — HellaSwag evaluator and the exact scoring variant]

## 3. Honest baselines

All from `compute-research.md` §5–6, with sources there.

| Model | Params | Training tokens | HellaSwag |
|---|---|---|---|
| Random guessing | — | — | **25.0%** (4-way) |
| GPT-2 small (OpenAI) | 124M | WebText (~?) | **29.4%** (llm.c's evaluation) |
| llm.c GPT-2 reproduction | 124M | 10B (FineWeb) | **29.9%** |
| JAX/TPU reproduction (third party) | 124M | — | 29.6% |
| GPT-3 Small | 125M | 300B | 33.7% |
| OPT-125M / GPT-Neo-125M / Pythia-160M | 125–160M | 180–300B | ~29.7–31.1% |
| SmolLM-135M | 135M | 600B | **41.2%** |
| SmolLM2-135M | 135M | 2T | 42.1% |

What this table says:

- **The gap between "random" and "GPT-2" is only ~4.4 points.** At this scale, HellaSwag gains are
  small and noisy. With ~10k examples, the standard error of an accuracy near 29% is about
  $\sqrt{0.29\cdot0.71/10042}\approx 0.45$ points. A difference of 0.5 points between two checkpoints is
  therefore within noise. Report results to one decimal place, and do not claim wins smaller than about
  one point.
- **Tokens matter as much as parameters.** Models of the same size go from ~29% (10B tokens) to ~41%
  (600B tokens) only through more and better data. SmolLM and MobileLLM used about 240–800× more tokens
  than Ember can afford.
- **FineWeb-Edu may help HellaSwag less than it helps knowledge benchmarks.** Its dataset card reports
  that raising the educational-score threshold *above 3* "significantly degrades performance on HellaSwag
  and PIQA". The released dataset uses threshold 3, and its reported gains are on MMLU, ARC and
  OpenBookQA, so Ember may gain less on HellaSwag than on those *(an expectation, not a measured
  penalty)*.

## 4. What results at 1–3B tokens would mean

Expected ranges. **These are not results.** The HellaSwag figures at 1B and 2.5B and the val loss at 2.5B
are compute-research estimates. The 100M row and the 1B val-loss range are rough extrapolations made
for this guide.

| Checkpoint | Expected FineWeb-Edu val loss | Expected HellaSwag | How to describe it |
|---|---|---|---|
| 100M tokens (smoke run) | well above 4 | ~25–26% | "the pipeline works end to end" |
| 1B tokens | ~3.5–3.7 | ~27–28% | "a publishable checkpoint, clearly above random" |
| 2.5B tokens (target) | ~3.35–3.5 | ~27–29% | "approaching GPT-2 124M" |
| ≥29.4% at any point | — | — | "matched GPT-2 124M on HellaSwag with a from-scratch Rust engine on free T4s": the headline |

Interpretation rules:

- **Above 25% means real learning; it is not luck.** At ~10k examples, even 26% is about 2 standard
  errors above chance.
- **Matching 29.4% at 2.5B tokens would be a strong result**, because GPT-2's own training used far more
  data, and llm.c needed 10B tokens to reach 29.9%.
- **Falling short is still a valid result if reported honestly.** "27.8% at 2.5B tokens; the gap to
  GPT-2 is consistent with 4× fewer tokens than llm.c" is a defensible finding. Inflating it is not.
- **Never mix in a PyTorch number.** If a PyTorch baseline is trained for comparison, it is labelled as
  such and kept separate from Ember's results.

## 5. The sample gallery

Numbers don't show what the model *does*. A fixed set of ~10 prompts (a story opening, a factual
sentence, a list, code-like text, a question) is sampled at every major checkpoint with a **fixed seed,
temperature 0.8 and top-k 50** (planned settings), and shown unedited, including the bad ones. Expect
fluent, grammatical, locally coherent text, with factual errors and topic drift after a paragraph or so.
That is normal for a 124M model, and the model card will say so.

## 6. Cheap extra evaluations (optional)

From compute-research §5: LAMBADA (last-word prediction), PIQA, ARC-easy, Winogrande, OpenBookQA, all
scored by likelihood the same way as HellaSwag. For ~100M models most sit near chance except PIQA and
ARC-easy. They can be added if time allows, and reported with their chance level next to them.

## 7. What gets published

Per `DESIGN.md`: a Hugging Face model card with the weights, a loss curve plotted against the
GPT-2-124M line at the same evaluation points, the HellaSwag table above with Ember's row filled in,
the exact evaluation procedure, the token count, the hardware and the measured tokens/s, plus an
int8-quantised CPU inference binary and a small demo Space.

> [code reference: filled in after implementation — links to the model card, evaluation logs and plots]
