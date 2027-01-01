# Ember release pipeline

Branch `ember-release`. Goal: once training ends, go from the final checkpoint to a ready-to-upload
Hugging Face folder with one command per step. Nothing in this pipeline trains, uploads or
publishes unless `--upload` is passed to the export step, which has never been run.

| Step | Command | What it does |
|---|---|---|
| 1. evaluate | `modal run ember/release/modal_eval.py::run --ckpt /ember-100m-main/best.safetensors --scratch /release-final --label "final step N" --final --out eval/results/<date>-release-final` | copies the checkpoint to a scratch dir (the run dir is only read), INT8 + INT4 quantization, HumanEval / HumanEval-stripped / MBPP greedy pass@1 (sandboxed, no network), val perplexity f32/INT8/INT4, CPU decode speed f32/INT8/INT4, speculative decoding if `--draft` is given. Writes `summary.json` + `summary.md` |
| 2. fetch the files | `modal volume get ember-runs /release-final/model.safetensors /release-final/model-int4.safetensors /release-final/model-int8.safetensors /release-final/tokenizer.json <dir>` | the exact files that were evaluated |
| 3. fill the card | edit `docs/ember/MODEL_CARD.md`: every `{{...}}` from `summary.json` and `main-run.md`; choose the weights licence | |
| 4. export | `python ember/release/export.py --ckpt <dir>/model.safetensors --int4 <dir>/model-int4.safetensors --int8 <dir>/model-int8.safetensors --tokenizer <dir>/tokenizer.json --card docs/ember/MODEL_CARD.md --results eval/results/<date>-release-final --out <upload dir>` | builds the upload folder (below), prints what still blocks an upload |
| 5. publish (owner only) | the same command plus `--upload --repo-id vamsikrishnad07/<name>` | refuses while the card has a placeholder or the results are not `--final` and for another checkpoint; creates the repo **private**; making it public is a manual step on the Hub |

Run step 1 from the repository root in Git Bash with `export MSYS_NO_PATHCONV=1` and the Modal
credentials loaded (`C:\Users\dasari\audit\modal\withmodal.sh modal run ...`). `FERRITE_COMMIT`
picks the source built into the image (default `HEAD`; the dry run used `40e4dbe`, the `main`
the Ember run trains with; the pipeline files are not needed inside the image).

## What step 1 runs

Modal app `ember-release`, CPU-only image (Debian slim, Python 3.12, Rust 1.101.0,
`ferrite-train` and `eval/ferrite-gen` built for `x86-64-v2`; the AVX2/FMA kernels are chosen at
run time). Every container's core count is also its hard limit (`cpu=(n, n)`): Modal's default
limit is the request + 16 cores and it bills `max(request, use)`, and an uncapped rayon pool used
~20 threads in the first smoke test.

| function | containers | size | network | work |
|---|---|---|---|---|
| `prepare` | 1 | 2 cores, 4 GiB | yes (dataset download only) | copy + sha256 check, tokenizer copy, `quantize --bits 8` and `--bits 4`, fetch HumanEval `7dce6050` and MBPP `4bb6404f` and check the problem files' sha256 against the 2026-12-25 ones |
| `gen_shard` | 11 + 11 + 17 | 4 cores, 4 GiB | **blocked** | `ferrite-gen --temperature 0 --max-new-tokens 512 --batch 8` on a round-robin shard of the problems |
| `score` | 1 per benchmark | 4 cores, 8 GiB | **blocked**, and checked: refuses to run if a socket connect succeeds | `ember_eval evaluate`: one subprocess per program, 20 s timeout, rlimits, scrubbed env, temp dir |
| `perplexity` | 3 | 8 cores, 4 GiB | yes | `ferrite-train perplexity --max-tokens 131072` (f32, INT8, INT4 on the same windows) |
| `bench` | 1 | 4 cores, 4 GiB | yes | `bench-decode` f32, INT8, INT4 (batch 1, 32-token prompt, 128 new tokens, median of 3) in one container so they compare; with `--draft` also `bench-decode --draft` on 40 HumanEval prompts |

Generation, perplexity and the bench start together. Greedy decoding gives the same tokens in any
shard split up to floating-point ties between batch compositions (rows are independent in
Ferrite's batched KV cache).

Costs go to the ledger per call (container seconds × CPU+memory rate); `--max-usd` (default 1.5)
stops the run once the measured cost passes it. Image builds are not in the ledger.

## Dry run on the step-2280 checkpoint (2027-01-02)

Checkpoint `ember-runs:/ember-100m-main/best.safetensors`, **step 2280 of 9,540** (val 1.5224, sha256
`c24f08fe…64ea`), copied to `ember-runs:/release-dryrun/`. **These are mid-training numbers, not
Ember's results.** Full output:
[eval/results/2027-01-02-release-dryrun-step2280/summary.md](../../eval/results/2027-01-02-release-dryrun-step2280/summary.md)
(+ `summary.json`); the per-problem results JSONs with every completion are on the volume under
`/release-dryrun/results/` and in `C:\Users\dasari\audit\modal\release-dryrun\vol-results\`.

| | f32 | INT8 | INT4 |
|---|---:|---:|---:|
| HumanEval pass@1, verbatim prompt | 0.00% (0/164) | | |
| HumanEval pass@1, stripped prompt | **1.22% (2/164)** | | |
| MBPP sanitized pass@1 | 0.00% (0/257) | | |
| val perplexity, first 131,072 val tokens | 4.7152 | 4.7153 | 4.7515 (+0.8%) |
| file size | 336.1 MiB | 94.6 MiB | 58.6 MiB |
| CPU decode, batch 1, 4 threads (tokens/s) | 19.2 | 121.2 | 151.1 |

- **HumanEval verbatim** completions are empty (mean 2.0 new tokens, all 164 ended on a stop
  sequence): the prompt ends in a bare newline, this tokenizer attaches indentation to the next
  token, so after a bare `\n` the likeliest continuation is a column-0 token such as a new `def`
  or `#`, which is a stop sequence. The pilot found the same (142/164 empty, pilot.md), as did
  the harness for `tiny_starcoder_py`. The **stripped-prompt** variant is the meaningful HumanEval number
  for Ember and should be the headline on the card.
- **MBPP**: 249 of 257 completions ran to the 512-token limit; the model repeats the function
  (e.g. four copies of `def sort_matrix`) and the truncated tail is a syntax error (254 `error`).
  That is model quality at step 2280, not a harness fault; the stop sequences are
  bigcode-evaluation-harness's.
- **Perplexity** uses consecutive windows from the start of the val split, so it is not the
  trainer's val set: exp(1.5224) = 4.58 there, 4.72 here. Earlier partial runs on the first
  4,096 / 65,536 tokens gave 5.06 / 5.08, so the window choice moves it a lot; compare f32 vs
  INT8 vs INT4 only within one run (same `tokens_fnv1a64`). INT8 is lossless to 4 decimals,
  INT4 costs +0.8%.
- **Decode speed** varies between Modal containers: an earlier run on the same files measured
  f32 30.7, INT8 212.1, INT4 197.6 tokens/s. Both runs show quantized decoding 5–8× faster than
  f32 on 4 threads. Speculative decoding was skipped: there is no draft model with the Ember
  tokenizer (`--draft` runs it when there is one).
- **Sandbox**: both scoring containers ran with `block_network=True`, and the function's own
  probe (connect to 1.1.1.1:80 and huggingface.co:443) failed before any program ran.
- **Export** (`export.py`, no `--upload`) on the downloaded step-2280 files built the folder
  (model, INT4, INT8, tokenizer, config.json, card, eval/, SHA256SUMS; 491 MiB) in
  `C:\Users\dasari\audit\modal\release-dryrun\upload-dryrun\`; `model.safetensors` kept the
  checkpoint's sha256, and it listed every card placeholder plus "results are not marked final" as
  upload blockers.

### Time and cost

| | |
|---|---|
| end to end on Modal (default settings, all three benchmarks) | **5.0 min** (299 s): prepare 12 s, generation + scoring done at 3.4 min, the f32 perplexity (270 s on 8 cores) is the last to finish |
| image build (first run for a commit) | about 1.5 min (Rust builds 18 s + 14 s on Modal's builder) |
| download the four files to the laptop | about 1.5 min (491 MiB) |
| export | seconds |
| Modal cost of this run | in-function time $0.31 (ledger); **billing report $0.52** — the gap was each container's 60 s default idle window, now cut with `scaledown_window=2` (checked with a small smoke run afterwards) |
| all of this task (3 smoke runs + 2 dry runs) | ledger $0.50; billing report **$0.91** before the last smoke run's hour was reported |

So after training ends: ~7 min to results, then filling the card by hand.

## What blocks the release

1. **Training is not finished**: step 2310 of 9,540 on the volume (24%). Everything above is a
   dry run; rerun step 1 with `--final` on the final `best.safetensors`.
2. **Weights licence not chosen** (`{{MODEL_LICENSE}}` in the card). Ferrite's code is MIT; the
   weights are trained on The Stack-derived data whose Terms of Use ask that original licences
   and attribution be respected. Common choices for models trained on The Stack are
   `bigcode-openrail-m` (StarCoder) or a permissive licence with a use notice. The owner's call.
3. **Card placeholders** (`{{...}}`): final step, val loss, sha256, tokens, GPU-hours, segment rows,
   scores, perplexities, decode speeds, repo id. `export.py --upload` refuses until they are gone.
4. **Repo name**: Hugging Face account `vamsikrishnad07`; `vamsikrishnad07/ember-100m`,
   `/ember`, `/ember-100m-python`, `/ember-code-100m` were all free on 2027-01-02. The token in the
   `.env` is fine-grained with `repo.write` on the user namespace, so it can create the repo.
5. **Metadata in the weights**: `model.safetensors` records `ferrite_train.data_dir` =
   `/kaggle/input/datasets/vamsikrishna00007/ember-starcoder-py-tok16k` (the private Kaggle
   dataset's path, with the Kaggle username), and the quantized files record their source path on
   the Modal volume. Harmless, but public once uploaded; stripping it would change the sha256.
6. **No `transformers` support**: the card says so. A converter to a Llama `transformers` layout
   would let people use the model without building Ferrite; not needed for the release.
7. **No draft model** for speculative decoding with the Ember tokenizer; skipped, not blocking.
