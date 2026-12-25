# Ember evaluation harness (HumanEval, MBPP)

Functional-correctness evaluation for Ember, the Python code model trained with Ferrite: each
completion is executed against the benchmark's unit tests and scored with pass@k.

> **WARNING: this executes model-generated code.** Run the execution step only inside a
> disposable sandbox (a Kaggle session, a throwaway container or VM), never on a personal laptop.
> The per-program limits (timeout, rlimits, no network where `unshare` allows it, a scrubbed
> environment, a temp directory) only limit accidents; they are not a security boundary.
> `evaluate` refuses to run unless `EMBER_EVAL_SANDBOX=1` is set.

Results are recorded under [results/](results/) and summarised in
[docs/ember/eval.md](../docs/ember/eval.md).

## Validation (2026-12-25, Kaggle; details in docs/ember/eval.md)

| Check | Result |
|---|---|
| canonical solutions | HumanEval 164/164, HumanEval stripped 164/164, MBPP 257/257 |
| empty completions | 0% on all three |
| `Salesforce/codegen-350M-mono`, HumanEval n=20 T=0.2 top-p 0.95 | pass@1 13.41%, pass@10 20.96% (paper: 12.76% / 23.11%) |
| `bigcode/tiny_starcoder_py`, HumanEval stripped prompt, greedy | 9.15% (card: 7.84%) |
| Ferrite GPT-2 124M vs transformers GPT-2, greedy | identical completions on 164/164 HumanEval and 257/257 MBPP; both 0.00% |

## Layout

| Path | What |
|---|---|
| `ember_eval/datasets.py` | `fetch`: download HumanEval (`openai/openai_humaneval`) and MBPP sanitized test split (`google-research-datasets/mbpp`, 257 problems) at a resolved dataset commit, write `humaneval.jsonl`, `humaneval-stripped.jsonl`, `mbpp.jsonl` and `data_manifest.json` (revision, parquet sha256, problems-file sha256) |
| `ember_eval/stops.py` | stop sequences per benchmark and the one truncation rule every generator is cut by |
| `ember_eval/execution.py` | sandboxed execution: one subprocess per sample, timeout, rlimits, network isolation if available |
| `ember_eval/metrics.py` | unbiased pass@k (Chen et al. 2021), refuses k > n |
| `ember_eval/evaluate.py` | `evaluate`: execute a completions file, write the results JSON; `sanity`: canonical / empty completions |
| `ember_eval/hf_generate.py` | `gen-hf`: reference generator for Hugging Face models (transformers) |
| `ferrite-gen/` | Rust driver that generates with a Ferrite model (its own Cargo workspace, like `benchmarks/`) |
| `kaggle/run_eval_cpu.py` | Kaggle CPU session: tests, fetch, sanity, build/check ferrite-gen, tiny-checkpoint plumbing, Ferrite GPT-2 |
| `kaggle/run_eval_ref.py` | Kaggle T4 x2 session: reference models through transformers (smoke mode without a GPU) |
| `kaggle/run_eval_extra.py`, `kaggle/run_eval_rescore.py` | CPU follow-ups: stripped-prompt reference runs; re-execution of saved completions |
| `tests/` | stdlib unit tests (pass@k vs the closed form, truncation, program assembly) |

## Prompts, stops and programs

* **HumanEval:** the prompt is the dataset prompt verbatim (`humaneval`), or `prompt.strip()`
  as bigcode-evaluation-harness does (`humaneval-stripped`; StarCoder-family tokenizers need it). Stops: `\nclass`, `\ndef`, `\n#`,
  `\n@`, `\nprint`, `\nif`, `` \n``` ``, `<|endoftext|>` (the Codex list plus two from
  bigcode-evaluation-harness). Program = prompt + completion + test + `check(entry_point)`.
* **MBPP (sanitized, test split, 257 problems):** zero-shot prompt
  `"""\n{description}\n{first test}\n"""\n` (bigcode-evaluation-harness's format); the model writes
  the whole function. Stops: `\nclass`, `\nassert`, `\n"""`, `\nprint`, `\nif`, `\n<|/`,
  `` \n``` ``, `<|endoftext|>` (no `\ndef`: helper functions are allowed). Program = test imports +
  prompt + completion + all tests.
* Generators may stop early on a stop sequence, but the scored completion is always
  `truncate(raw, stops)`, re-applied by `evaluate`, so Ferrite and transformers runs are cut
  identically. The raw text is kept in the completions file.
* Execution: `python -I -B prog.py` in a fresh temp dir, own process group, a wall-clock timeout
  (20 s default, the smallest round value at which every canonical solution passes; Mbpp/123's reference takes over 5 s with 4 parallel workers; the group is SIGKILLed), on Linux RLIMIT_AS/DATA 4 GiB, RLIMIT_CPU timeout+1 s, RLIMIT_FSIZE 16 MiB,
  no core dumps, `unshare -rn`/`-n` when it works (recorded as `execution.network_isolation`).
  Status: `passed`, `failed` (AssertionError), `error` (other exception), `timeout`.

## Scores

* pass@1 (greedy): `--temperature 0`, one sample; the score is the fraction of problems passed.
* pass@k for n samples: the unbiased estimator `1 - C(n-c, k) / C(n, k)` per problem, averaged.
  Reported only for k <= n (k in {1, 10, 100}). Use n >= 2k for a low-variance pass@k (the Codex
  and CodeGen papers use n = 200).

## How to run

Everything that downloads or executes runs on Kaggle (`kaggle/run_eval_*.py` do all of it). By hand,
inside a sandbox, from `eval/`:

```bash
python -m unittest discover -s tests -t .
python -m ember_eval fetch --out out/data                     # [--humaneval-revision SHA --mbpp-revision SHA]

# Ferrite model (an Ember checkpoint written by ferrite-train)
(cd ferrite-gen && cargo build --release --locked)
ferrite-gen/target/release/ferrite-gen --problems out/data/humaneval.jsonl \
    --ckpt runs/ember/best.safetensors [--tokenizer PATH] \
    --temperature 0 --max-new-tokens 512 --batch 8 --out out/ember-greedy-humaneval.jsonl
#   sampling: --n 20 --temperature 0.2 --top-p 0.95 --seed 0
#   GPT-2 from Hugging Face weights: --hf-gpt2 model.safetensors --tokenizer ../ferrite-tok/testdata/gpt2

# a Hugging Face model through transformers (same problems, stops and truncation)
python -m ember_eval gen-hf --model Salesforce/codegen-350M-mono --problems out/data/humaneval.jsonl \
    --out out/codegen-greedy-humaneval.jsonl --max-new-tokens 512

# score (sandbox only)
EMBER_EVAL_SANDBOX=1 python -m ember_eval evaluate --benchmark humaneval \
    --problems out/data/humaneval.jsonl --data-manifest out/data/data_manifest.json \
    --completions out/ember-greedy-humaneval.jsonl --run-id ember-greedy-humaneval \
    --out results/ember-greedy-humaneval.json --timeout 5

# sanity: canonical solutions must score 1.0, empty completions ~0
python -m ember_eval sanity --kind canonical --problems out/data/humaneval.jsonl --out out/canonical.jsonl
```

## Results JSON (`ember-eval/1`)

Following [docs/BENCHMARK_METHODOLOGY.md](../docs/BENCHMARK_METHODOLOGY.md): `run_id`, `date`,
`code.git_commit`; `dataset` (repo, revision, parquet sha256, problems sha256, count); `model`
(kind, id + revision or checkpoint path + sha256, params, config, tokenizer sha256, dtype);
`generation` (decoding, n, temperature, top-p, top-k, max new tokens, seed and seed rule, batch,
library versions); `generation_timing`; `execution` (timeout, limits, network isolation, python);
`machine` (CPU, threads, GPU, OS for generation and execution); `scores` (pass@k, problem counts,
status counts); `problems` (per problem n, c, pass@k and every sample's status, error line,
finish reason and completion). Fields that are unknown are left empty or null, never guessed.

## Limitations

* Execution limits are best-effort and Linux-only; on other systems only the timeout applies.
  Network isolation depends on `unshare` being permitted in the container (recorded per run).
* `ferrite-gen` runs on the CPU (Ferrite's CUDA path is not wired into inference yet). Rows of a
  batch that already hit a stop sequence keep being decoded until the whole batch stops (their
  extra tokens are discarded); this costs time, not correctness.
* HumanEval and MBPP are public and may be in a code model's training data. Ember's data plan
  (docs/ember/code-data.md) must be decontaminated against both before a score is published.
* MBPP numbers depend on the prompt format; ours is bigcode-evaluation-harness's zero-shot
  docstring prompt, so they are not comparable with 3-shot MBPP numbers from other papers.
