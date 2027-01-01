# Ember on Modal: a GPU runner for Ferrite on the free credit

Date: 2026-12-30. Branch `ember-modal`. Code: [`ember/modal/app.py`](../../ember/modal/app.py),
[`ember/modal/pull_kaggle.py`](../../ember/modal/pull_kaggle.py),
[`ember/modal/smoke-100m.conf`](../../ember/modal/smoke-100m.conf). Every number below comes from a
log in `C:\Users\dasari\audit\modal\` (`check-t4.log`, `bench-t4.log`, `bench-a10g.log`,
`train-a10g-part1.log`, `train-a10g-part2.log`, `train-100m-a10g.log`, `ledger.csv`,
`billing-2026-12-30.json`). The source built on Modal was `main` at `a14d91e`.

## Summary

| | |
|---|---|
| What | Modal app `ember-ferrite`: CUDA 13.0.2 devel image + Rust 1.101.0 + Ferrite from a `git archive` of one commit, built during the image build. Functions `build_check`, `bench_suite`, `train` (resumes automatically) and a no-container `fetch_run` |
| CUDA check | **289 passed, 0 failed, 1 ignored** on a Modal T4 (driver 620.70.10), the same 289 the Kaggle M8 run passed. 99 s of test time |
| 100M fp16, best GPU | **A10G: 26,278 tokens/s** (batch 16) = 2.1x the Modal T4 (12,478 at batch 8) |
| Tokens per dollar, 100M | **A10G 82.4M tokens/$**, T4 64.3M tokens/$ (GPU + 2 CPU cores + 8 GiB, the container this app requests). L4 not measured: Modal never scheduled one (two tries, 16 and 7 min) |
| Real training | 30M pilot config, 200 steps on an A10G, stopped at 100 and **resumed from the volume** to 200 (val 9.81 → 5.15); 100M, 200 steps, steady 26.0-26.2k tokens/s, peak host RSS 3,859 MiB |
| Spent | **$0.1171** measured by `modal billing report` (all covered by the free credit; billed $0.00). Ledger total $0.1171 |
| Projection | **$23 buys about 1.9B tokens of 100M training on an A10G** at the measured steady rate, about 1.5B at the rate of the eval-heavy smoke run (see [Projection](#projection)) |

## Prices used (read 2026-12-30)

From <https://modal.com/pricing> and, identically, `modal billing rates` (CLI 1.7.1). Copy in
`C:\Users\dasari\audit\modal\prices-2026-12-30.txt`.

| Resource | Price | Per hour |
|---|---|---|
| T4 | $0.000150 / s | $0.54 |
| L4 | $0.000206 / s | $0.74 |
| A10G (shown as "A10" on the page) | $0.000275 / s | $0.99 |
| CPU | $0.0000131 / physical core / s | $0.0473 |
| Memory | $0.00000222 / GiB / s | $0.008 |
| Volumes | $0.09 / GiB / month, first 1 TiB / month free | |

Starter plan: $30 of compute per month included. The GPU functions request 2 cores and 8 GiB, which
the billing report charges as requested (`max(request, use)`): 2 x $0.0473 + 8 x $0.008 =
**$0.158/h on top of the GPU**, so an A10G container costs $1.148/h and a T4 container $0.698/h.
The `train` peak RSS was 2,127 MiB (30M) and 3,859 MiB (100M), so 8 GiB has headroom; cutting to
1 core / 6 GiB would save about $0.06/h but is untested.

## How it works

- **Image** (`app.py`): `nvidia/cuda:13.0.2-devel-ubuntu24.04` + Python 3.12 (Modal's
  `add_python`), `build-essential`, rustup with toolchain **1.101.0** (what passed on Kaggle), then
  the source tarball produced locally by `git archive <FERRITE_COMMIT>` (default `main`, resolved to
  a SHA; the working tree is never uploaded). The image build runs `cargo build -p ferrite-train
  --release --locked --features cuda --bin ferrite-train --example bench_train_step` and
  `cargo test --no-run` for the four CUDA crates, with `RUSTFLAGS="-D warnings"`. Linking uses the
  toolkit's `lib64/stubs/libcuda.so` (ferrite-cuda's `build.rs` finds it); at run time Modal's GPU
  host provides the driver's `libcuda.so.1`, and `libcublas`/`libnvrtc` come from the image via the
  rpath. NVRTC emits PTX that the host driver (CUDA driver API 13.x per Modal's docs; `nvidia-smi`
  reported 620.70.10) JIT-compiles. A new commit rebuilds only the source layers; the build itself
  took about 45 s on Modal's builder.
- **Volumes**: `ember-data` (token shards, `/data/<name>`) and `ember-runs` (`/runs/<run>`: the
  ferrite-train run dir plus `config.conf` and one `train-<utc>.log` per launch; `/runs/_checks`).
- **`train`** copies `/data/<name>` to local disk, runs `ferrite-train train --config
  /runs/<run>/config.conf --data ... --out /runs/<run> [extra flags]`, commits the volume every 5
  minutes and at the end. **Resume** is ferrite-train's own: if `<out>/ckpt.safetensors` exists it
  continues from it after checking the trajectory settings and the dataset fingerprint
  (`ferrite-train/src/trainer.rs`, "Resume"; bit-identical, tested by `resume_is_bit_identical`).
  So relaunching the same `--run-name` continues the run; a changed config file under an existing
  run name is refused. The function has one automatic retry (preemption), so a launch's worst case
  is 2 x its timeout.
- **Budget guard**: every local entry point estimates the launch's worst case (timeout x the
  container's $/s) and refuses to start if the ledger total plus that exceeds `MODAL_BUDGET_USD`
  (25 in the ai-projects `.env`). After the call it appends the wall time and estimated cost to
  `EMBER_MODAL_LEDGER` (default `~/audit/modal/ledger.csv`). The wall time includes container
  start, so the estimate is a little high per call, but it does not see image builds; reconcile
  with `modal billing report --for today --show-resources` (done once, below).

## Commands

Credentials: the commands need `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` (and `MODAL_PROFILE`) in
the environment. They were loaded from the ai-projects `.env` only for each command by
`C:\Users\dasari\audit\modal\withmodal.sh` (it exports those keys plus `MODAL_BUDGET_USD`, prints
nothing). Run from the repo root. In **Git Bash, set `MSYS_NO_PATHCONV=1`**: otherwise a volume path
like `/ember-smol-tok16k` is rewritten to `C:/Users/.../Git/ember-smol-tok16k` (this happened once
and was deleted). PowerShell has no such problem.

```bash
export MSYS_NO_PATHCONV=1
W=/c/Users/dasari/audit/modal/withmodal.sh

# one-time: volumes and the pilot shards (33 MB)
$W modal volume create ember-data
$W modal volume create ember-runs
$W modal volume put ember-data C:/Users/dasari/audit/data/ember/ember-smol-tok16k /ember-smol-tok16k

# build + nvidia-smi + the four CUDA test suites (T4: 121 s wall, $0.023)
$W modal run ember/modal/app.py::check --gpu T4

# bench_train_step, fp16, one container for all cases
$W modal run ember/modal/app.py::bench --gpu A10G --cases "30m:16,100m:8,100m:12,100m:16"

# train / resume (same --run-name continues from ckpt.safetensors on the volume)
$W modal run ember/modal/app.py::train_run --config ember/pilot/pilot-30m.conf \
    --run-name pilot30m-a10g-s200 --gpu A10G --hours 0.25 \
    --extra "--steps 200 --stop_after 100 --eval_interval 50 --ckpt_interval 50 --log_interval 10"
$W modal run ember/modal/app.py::train_run --config ember/pilot/pilot-30m.conf \
    --run-name pilot30m-a10g-s200 --gpu A10G --hours 0.25 \
    --extra "--steps 200 --eval_interval 50 --ckpt_interval 50 --log_interval 10"
$W modal run ember/modal/app.py::train_run --config ember/modal/smoke-100m.conf \
    --run-name smoke100m-a10g --gpu A10G --hours 0.25

# logs (and --best / --ckpt weights) straight from the volume, no container
$W modal run ember/modal/app.py::fetch_run --run-name pilot30m-a10g-s200 \
    --out C:/Users/dasari/audit/modal/runs/pilot30m-a10g-s200 --best

# after every session: nothing left running
$W modal app list
$W modal billing report --for today --show-resources
```

For multi-hour runs add `--spawn` and use `modal run --detach ...train_run ... --spawn`: the call is
started with `Function.spawn` and the client returns at once, so a dropped local connection cannot
cancel it (a `.remote()` call was cancelled by one even with `--detach`; see
[main-run.md](main-run.md)). The ledger then gets a zero-second row: reconcile with `modal billing report`.

`--hours` is the function timeout (1 min to 24 h). For a long run pick it so `2 x hours x $/h`
fits the guard, and relaunch with the same `--run-name` to continue past 24 h.

### Moving the starcoder shards (designed, not run)

`ember/modal/pull_kaggle.py` (separate app `ember-data-pull`, CPU only, 2 cores / 4 GiB, 3 h
timeout) downloads a Kaggle dataset inside Modal with the `kaggle` CLI, finds the directory holding
`manifest.json`, copies it to `/data/<dest>` via a `.partial` directory, and commits the volume. It
needs a Modal Secret named `kaggle`, which was **not created**. To create it without putting the
token on the command line, write a one-line file and delete it afterwards (PowerShell):

```powershell
# kaggle.env holds only: KAGGLE_API_TOKEN=<token>   (or KAGGLE_USERNAME=... and KAGGLE_KEY=...)
modal secret create kaggle --from-dotenv C:\Users\dasari\audit\modal\kaggle.env
Remove-Item C:\Users\dasari\audit\modal\kaggle.env
```

Do not point `--from-dotenv` at the ai-projects `.env`: it would copy every key in it, Modal tokens
included, into the secret. Then:

```bash
$W modal run ember/modal/pull_kaggle.py --dataset vamsikrishna00007/ember-starcoder-py-tok16k \
    --dest ember-starcoder-py-tok16k
```

At the CPU rate above a 3-hour pull costs at most $0.35; Modal's pricing page lists no ingress
charge.

## Measurements

### CUDA test suites (Modal T4, `check`)

`nvidia-smi`: Tesla T4, driver 620.70.10, compute 7.5, 15,360 MiB. `nvcc` 13.0 (V13.0.88), rustc
1.101.0. Test binaries were prebuilt in the image, so the times are run time only:

| crate | time | |
|---|---|---|
| ferrite-cuda (`--test-threads=1`) | 13 s | |
| ferrite-core | 22 s | |
| ferrite-nn | 44 s | |
| ferrite-train | 20 s | |
| **total** | **99 s** | **289 passed, 0 failed, 1 ignored** (Kaggle M8: 289 passed) |

### `bench_train_step`, fp16, 10 steps (`bench`)

| GPU | preset | batch | step ms (median) | tokens/s | TFLOP/s (6N) | GPU MiB | tokens/$ GPU only | tokens/$ container |
|---|---|---|---|---|---|---|---|---|
| Kaggle T4 (M8, docs) | 30m | 16 | 304.1 | 26,943 | 5.09 | 10,580 | (free) | |
| Kaggle T4 (M8, docs) | 100m | 8 | 356.1 | 11,502 | 6.08 | 10,988 | (free) | |
| Modal T4 | 30m | 16 | 283.4 | 28,911 | 5.46 | 10,466 | 192.7M | 149.1M |
| Modal T4 | 100m | 8 | 328.3 | 12,478 | 6.60 | 10,874 | 83.2M | 64.3M |
| Modal T4 | 100m | 12 | 530.7 | 11,577 | 6.12 | 14,922 | 77.2M | 59.7M |
| Modal A10G | 30m | 16 | 146.5 | 55,932 | 10.57 | 10,599 | 203.4M | 175.4M |
| Modal A10G | 100m | 8 | 168.8 | 24,269 | 12.83 | 11,007 | 88.3M | 76.1M |
| Modal A10G | 100m | 12 | 236.0 | 26,032 | 13.76 | 15,631 | 94.7M | 81.6M |
| Modal A10G | 100m | 16 | 311.7 | **26,278** | 13.89 | 20,295 | 95.6M | **82.4M** |

No overflow steps in any case (loss scale stayed 65,536). "Container" = GPU + 2 cores + 8 GiB.
`nvidia-smi` names the A10G "NVIDIA A10" (23,028 MiB). The Modal T4 is about 8% faster than
Kaggle's on 100M at batch 8 (12,478 vs 11,502 tokens/s). The A10G is 1.64x the T4's container
price and 2.1x its 100M speed, so it gives the most tokens per dollar of the two measured. **L4 is
unmeasured**: both attempts sat at `tasks=0` (no container scheduled) until stopped, so no L4 time
was billed. `app.py` defaults to A10G.

### Bigger GPUs at the main-run shape (`bench`, 2027-01-02)

The Ember main-run shape: `100m` at ctx 1024, fp16, 262,144 tokens per optimizer step (the
config's 4 x 64), 1 warmup + 3 timed steps per case, one container per GPU, commit 40e4dbe:

    modal run ember/modal/app.py::bench --gpu <GPU> --steps 3 \
        --cases "100m:4:1024:64,100m:8:1024:32,100m:16:1024:16"

Prices from `modal billing rates` / <https://modal.com/pricing>, read 2027-01-02: L40S $1.99/h,
A100 (40 GB) $2.19/h, A100-80GB $2.69/h, H100 $4.29/h (A10G still $0.99/h). "Container" adds
the 2 cores + 8 GiB ($0.158/h).

| GPU | batch x accum | step ms | tokens/s | GPU MiB | tokens/$ container |
|---|---|---|---|---|---|
| A10G | 4 x 64 | 13,494 | 19,426 | 14,766 | 60.9M |
| A10G | 8 x 32, 16 x 16 | OOM | | | |
| **L40S** | **4 x 64** | 6,861 | **38,209** | 14,966 | **64.0M** |
| L40S | 8 x 32 | 6,970 | 37,610 | 27,948 | 63.0M |
| L40S | 16 x 16 | OOM (46 GB) | | | |
| A100 40GB | 4 x 64 | 8,309 | 31,550 | 14,954 | 48.4M |
| A100 40GB | 8 x 32 | 7,733 | 33,899 | 27,936 | 52.0M |
| A100 40GB | 16 x 16 | OOM | | | |
| A100-80GB | 4 x 64 | 8,017 | 32,697 | 14,954 | 41.3M |
| A100-80GB | 8 x 32 | 7,279 | 36,013 | 27,936 | 45.5M |
| A100-80GB | 16 x 16 | 7,129 | 36,772 | 53,828 | 46.5M |
| H100 | 4 x 64 | 6,085 | 43,082 | 15,112 | 34.9M |
| H100 | 8 x 32 | 5,148 | 50,917 | 28,094 | 41.2M |
| H100 | 16 x 16 | 5,017 | 52,250 | 53,986 | 42.3M |

The A10G bench (19,426) is 1.9% above the real segment-1 trainer rate (19,069). **The L40S is the
only GPU that is both faster (2.0x) and cheaper per token (+5%) than the A10G**, and at the
config's 4 x 64, so it resumes the main run with no trajectory change. Larger micro-batches only
pay off on the H100/A100 (HBM bandwidth-bound kernels at batch 4) and still lose to the L40S on
cost; they also change `batch_size`/`grad_accum`, which are trajectory keys, so ferrite-train
refuses to resume the main run with them. The full CUDA suites pass on the L40S (sm_89, `check`:
82 test-result lines, 0 failed); kernels are NVRTC-compiled for the device's own
`compute_XY`, so no arch list needs changing. The five benches plus the L40S check cost $0.36.

### Real training on the pilot shards (`train`, A10G)

`pilot30m-a10g-s200`: `ember/pilot/pilot-30m.conf` with `--steps 200 --eval_interval 50
--ckpt_interval 50 --log_interval 10`. Launch 1 added `--stop_after 100` (ferrite-train's "stop as
if killed"); launch 2 started a new container, logged `resumed from
/runs/pilot30m-a10g-s200/ckpt.safetensors at step 100`, and finished.

| step | val loss | train loss | tokens/s (log row) |
|---|---|---|---|
| 0 | 9.8092 | | |
| 50 | 6.7301 | 6.9681 | 23,011 (eval row) |
| 100 | 5.7931 | 5.8848 | 22,884 (eval row) |
| resume | | | |
| 150 | 5.3615 | 5.2942 | 22,823 (eval row) |
| 200 | **5.1500** | 5.0412 | 22,807 (eval row) |

Rows without an eval ran at 55.3-56.0k tokens/s, matching the bench (55,932). Launch walls: 36.8 s
and 30.5 s for the training function (3.3 s / 0.8 s of that copying the shards to local disk).

`smoke100m-a10g` (`ember/modal/smoke-100m.conf`: the 100m preset shape, batch 16, 200 steps, eval
every 100 with 20 batches, checkpoint every 100): val 9.8452 → 5.7079 (step 100) → **5.1819**
(step 200); non-eval rows **25,971-26,203 tokens/s**; 20,830 tokens/s over the whole run including
3 evaluations, 2 checkpoints and 2 CPU samples; 96.8 s function wall; peak RSS 3,859 MiB.

## Cost ledger

`C:\Users\dasari\audit\modal\ledger.csv` (estimates from wall time x container rate):

| launch | GPU | wall s | est. $ |
|---|---|---|---|
| build_check | T4 | 121 | 0.0234 |
| bench_suite (3 cases) | T4 | 43 | 0.0083 |
| bench_suite | L4 | (never scheduled) | 0 |
| bench_suite (4 cases) | A10G | 29 | 0.0093 |
| train pilot30m part 1 | A10G | 46 | 0.0146 |
| train pilot30m part 2 (resume) | A10G | 37 | 0.0118 |
| train smoke100m | A10G | 106 | 0.0337 |
| bench_suite retry | L4 | (never scheduled) | 0 |
| reconcile with billing report (image build CPU) | | | 0.0160 |
| **total** | | | **$0.1171** |

`modal billing report --for today --show-resources` (2026-12-30): **$0.1171** over 6 apps: T4
$0.0198, A10G $0.0553, CPU $0.0357 (of which ~$0.029 is the first image build), memory $0.0063,
egress $0.00002. `modal billing summary`: metered $0.12, credits -$0.12, billed $0.00. Fetching the
126 MB `best.safetensors` adds egress at $0.04/GiB if past the allowance (under $0.01).

## Projection

Assumptions: the 100M shape (88.1M params, ctx 512) in fp16 on one A10G at batch 16, the container
this app requests ($1.148/h), $23 of credit for GPU containers.

| throughput basis | tokens/s | tokens per $ | tokens for $23 | A10G hours |
|---|---|---|---|---|
| bench / non-eval training rows | 26,100-26,278 | 81.8-82.4M | **1.88-1.89B** | 20.0 |
| whole smoke run (eval every 100 steps, CPU samples) | 20,830 | 65.3M | 1.50B | 20.0 |

A real run evaluates far less often than the smoke run (the pilot used every 250 steps; at the
pilot's 24,264 / 26,288 whole-run to non-eval ratio the A10G would do ~24,250 tokens/s, ~1.75B
tokens for $23), so plan on **about 1.7-1.9B tokens**, minus a few cents per image rebuild and
container start. For comparison, the same $23 on Modal T4s buys 1.48B tokens at the bench rate.
Chinchilla's ~20 tokens/param for 88M params is ~1.8B tokens, so $23 of A10G time is about one
compute-optimal pass for the 100M model, if the starcoder shards hold that many tokens.

Not measured, may change the answer: L4 (could not get one), more CPU/memory trimming, batch 16
with `grad_accum` > 1, and multi-hour stability (preemption + resume was exercised only via
`stop_after` and a new launch, not a real preemption).

## Modal resources left

- Volumes `ember-data` (`/ember-smol-tok16k`, 6 files, 33 MB) and `ember-runs`
  (`pilot30m-a10g-s200/`, `smoke100m-a10g/`, `_checks/`), within the free 1 TiB.
- No secrets. No running or deployed apps (`modal app list`: all `stopped`).
