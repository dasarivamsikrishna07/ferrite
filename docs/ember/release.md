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

{{DRYRUN}}

## What blocks the release

{{BLOCKERS}}
