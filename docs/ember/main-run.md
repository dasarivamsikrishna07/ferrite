# Ember main run: 100M, ctx 1024, 2.5B tokens of starcoderdata Python

Started 2026-12-30. Branch `ember-main`. Config: [`ember/main/ember-100m.conf`](../../ember/main/ember-100m.conf).
Run name **`ember-100m-main`** (Modal volume `ember-runs`, `/ember-100m-main/`). Ferrite source built
for every segment so far: `main` at `14dc62f`. Every number below comes from a log in
`C:\Users\dasari\audit\modal\runs\ember-100m-main\` or `C:\Users\dasari\audit\modal\ledger.csv`.

## Config

| Key | Value | Why |
|---|---|---|
| shape | 12 layers, width 768, 12 query / 4 KV heads (GQA), RMSNorm, RoPE, SwiGLU, no bias, tied embeddings, vocab 16,384 | the `bench_train_step --preset 100m` shape; **88,099,584 params** (trainer's count) |
| `ctx_len` | **1024** | the pilot found 512 too short: HumanEval prompts average 136 tokens, so prompt + 512 new tokens overflowed 512 and `ferrite-gen` re-prefilled every step (pilot.md) |
| `batch_size × grad_accum × ctx_len` | **4 × 64 × 1024 = 262,144 tokens/step** | see [Micro-batch](#micro-batch-what-fits-at-ctx-1024). 0.26M is the low end of the 0.25–0.5M target; at this model size the smaller batch gives twice the optimizer steps for the same tokens |
| `steps` | **9,540** → **2,500,853,760 tokens** (0.859 epoch of the 2,910,738,080-token train split) | ~2.5B target, fixed now so the cosine is right for the whole run; no token is seen twice |
| `lr`, `min_lr`, `warmup` | **6e-4 → 6e-5**, linear warmup 300 steps (78.6M tokens, 3.1%), cosine over all 9,540 | 6e-4 is GPT-3 Small's peak (125M, 0.5M-token batch) and what the 100M smoke run used without trouble; our batch is half that, which argues for no higher. 1e-3 was stable for the 30M pilot, but a bigger model wants a lower LR and a divergence here costs real money, so the conservative end of 6e-4–1e-3 was chosen. min_lr = peak/10 as in the pilot |
| `weight_decay`, `clip` | 0.1, 1.0 | standard; as in the pilot |
| `precision` | fp16 GEMMs, f32 master weights/moments, dynamic loss scale 2^16, ×2 after 2,000 clean steps, ÷2 + skip on overflow | M8; defaults, as in the pilot (one overflow in 7,350 steps there) |
| `eval_interval`, `eval_iters` | 1,000 (config); **100 × 4 × 1024 = 409,600 fixed val tokens** | the val set is drawn once from `(data_seed, eval_iters, batch_size)`, so `eval_iters` must stay 100 for val losses to be comparable across segments. `eval_interval` is not a trajectory key; segment 1 ran with `--eval_interval 190` for a denser health check |
| `ckpt_interval` | 40 (≈ 9.3 min on an A10G at ~14 s/step) | at most ~10 min lost on preemption; on a T4 (~2× slower) use `--ckpt_interval 20`. Each checkpoint also writes a 64-token CPU sample (prompt `def`) |
| `log_interval` | 10 | |
| `seed`, `data_seed` | 1337, 0 | defaults |

### Trajectory keys and devices

`ferrite-train/src/config.rs` `TRAJECTORY_KEYS`: the model shape keys, `lr`, `min_lr`, `warmup`,
`weight_decay`, `clip`, **`batch_size`, `grad_accum`**, `steps`, `seed`, `data_seed`,
`debug_nan_at`, plus `precision`, `loss_scale_init`, `loss_scale_growth` for an fp16 run. A
checkpoint resumes only under identical values, and `ember/modal/app.py` additionally refuses a
config file that differs from the run's stored `config.conf`. `device`, `eval_interval`,
`eval_iters`, `ckpt_interval`, `log_interval`, `sample_*` and `stop_after` are **not** trajectory
keys and may change per segment (`eval_iters` should not, see above).

So micro-batch and accumulation cannot be traded per device (8 × 32 on one GPU and 4 × 64 on
another would be refused, even though the sampler would feed both the same windows). One
combination that fits the T4 is used everywhere: **4 × 64**.

### Micro-batch: what fits at ctx 1024

`bench_train_step --preset 100m --ctx 1024 --precision fp16` (10 steps, batch × 1, Modal;
`bench-t4-ctx1024.log`, `bench-a10g-ctx1024.log`):

| GPU | batch | result | tokens/s | GPU MiB used |
|---|---|---|---|---|
| T4 (14,926 MiB usable) | 4 | ok | 9,740 | 14,572 |
| T4 | 6 | OOM (288 MiB matmul) | | |
| T4 | 8 | OOM (384 MiB softmax) | | |
| A10G (22,609 MiB usable) | 4 | ok | 18,905 | 14,704 |
| A10G | 8 | OOM (384 MiB softmax) | | |
| A10G | 12 | OOM (576 MiB softmax) | | |

For comparison at ctx 512 the A10G ran batch 16 in 20,295 MiB at 26,278 tokens/s. Attention
materialises the full `B × heads × T × T` score and probability tensors for every layer, so at
equal tokens per micro-batch doubling the context doubles that memory: batch 4 is the largest that
fits **even on the A10G**, and throughput drops from 26.3k to 18.9k tokens/s (−28%). This is
expected of non-fused attention, not a bug; a fused (flash-style) attention kernel would be the
fix if the speed matters.

The real trainer was then checked on a Modal T4 with this exact config (run `ember-100m-t4fit`,
4 steps, eval and checkpoint every 2 steps, `t4fit.log`): no OOM, val 9.8539 at step 0 (identical
to the A10G run, as the fixed val set should be), checkpoint + CPU sample written, peak host RSS
3,145 MiB. So Kaggle T4 segments can resume this run.

## Compute this needs (planning, from the measured rates)

At the A10G's measured ~19.0k tokens/s in training, 2.5B tokens is ~36.6 A10G-hours ≈ **$42** at
the container's $1.148/h — more than one month's $30 Modal Starter credit. At the T4's bench rate
(9,740 tokens/s; the trainer rate on a T4 is not yet measured without checkpoint overhead) it is
~71 T4-hours, i.e. ~2.4 weeks of Kaggle's 30 GPU-hours/week. The run is designed to be split across
both.

## Segment log

Costs are from `modal billing report --for today --resolution h` (`billing-2026-12-30-h.json`),
summed per app. Wall = container time from the launch logs (approximate where a launch was cut).

| segment | platform | GPU | steps (kept) | tokens (kept) | wall | $ | notes |
|---|---|---|---|---|---|---|---|
| 1a | Modal | A10G | 0 → 40 | 10,485,760 | 596 s | 0.1916 | `--stop_after 40`, rate check; build `14dc62f` |
| 1b | Modal | A10G | 40 → 400 | 94,371,840 | ~5,020 s | 1.6129 | local client lost DNS (`getaddrinfo failed`) at ~step 405; Modal stopped the ephemeral app. Checkpoint 400 intact |
| 1c | Modal | A10G | 400 → 560 | 41,943,040 | ~2,350 s | 0.7625 | relaunched with `modal run --detach`; the client dropped again and the input was **cancelled** anyway (14:07:22 UTC) at ~step 575. Build `d522b0c` |
| 1d | Modal | A10G | 560 → 760 | 52,428,800 | ~3,680 s (3 containers) | 1.1933 | `--spawn` (new, see below). **Two real preemptions** (at ~585 and ~625); Modal restarted the function, it resumed from 560 and 600. Build `625619f` |
| **total seg. 1** | | | **760** | **199,229,440** | | **3.7603** (+ $0.1234 benches, T4 fit test, image builds, fetches = **$3.8837** for this task) | |

Builds: `14dc62f` → `d522b0c` → `625619f` were all `main` at launch time; between them only
inference/quantization code, config-string quoting and docs changed (`git diff --stat`), no training
code. The run resumed across them without a trajectory error, and step 570 came out identical
(train 1.97634, val 1.93819) in the cancelled 1c launch and both 1d resumes. The config-quoting
change (`ab017e7`) means samples from step 440 on use the prompt `"def "` with its trailing space;
before that it was trimmed to `def`.

Training-loop time for the 760 kept steps: 10,523 s (`elapsed_s`), i.e. 13.85 s/step including
evals and checkpoints. About 65 steps were recomputed after the three interruptions (each lost at
most one 40-step checkpoint interval, ~9 min).

### `--spawn`

`ember/modal/app.py train_run --spawn`, used with `modal run --detach`, starts the function with
`Function.spawn` and returns at once, so a dropped local connection can no longer cancel it (the
`.remote()` call did, even with `--detach`). The ledger gets a zero-second `SPAWNED` row and the
cost has to be reconciled from `modal billing report`; follow the run with `modal app logs <app>`
or `fetch_run`. The ledger was reconciled on 2026-12-30 15:25 UTC (row `billing-reconcile`, +$1.2498);
the ledger total is now $4.551, equal to the billing report's $4.5507 for the day.

## Health check (segment 1, steps 0–760)

| step | tokens | lr | train loss | **val loss** | grad norm |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | | | **9.8539** | |
| 40 | 10.5M | 8.0e-5 | 7.3386 | | 2.07 |
| 190 | 49.8M | 3.8e-4 | 4.1131 | **4.0029** | 1.50 |
| 300 | 78.6M | 6.0e-4 (peak) | 2.8983 | | 0.79 |
| 380 | 99.6M | 6.0e-4 | 2.3770 | **2.2879** | 0.77 |
| 570 | 149.4M | 5.99e-4 | 1.9763 | **1.9382** | 0.35 |
| 760 | 199.2M | 5.97e-4 | 1.8446 | **1.8092** | 0.38 |

- **Loss:** no train-loss rise larger than 0.05 between consecutive 10-step rows in all 76 rows;
  the largest grad norm after warmup was 1.54 (step 310), and 0.30–0.55 from step 450 on. The val
  loss is below the train loss throughout (one pass over unseen data, no repetition).
- **fp16:** loss scale **65,536 at every row**, no overflow, **no skipped steps** (no growth either:
  growth needs 2,000 clean steps).
- **Throughput (A10G):** non-eval rows median **19,069 tokens/s** (18,046–19,444); rows with an
  eval 17,881–18,271. That is the bench's 18,905 tokens/s for batch 4 ctx 1024 — gradient
  accumulation costs nothing measurable. Peak host RSS 3,869–3,875 MiB.
- **Samples** (64 tokens, T = 0.8, top-k 40, every 40 steps, `samples.txt`): noise at step 40,
  Python-shaped code with imports by 200–400, and by 720 a function with a `:param:/:return:`
  docstring and `return list(d)`. The step-760 sample begins with Cyrillic text after `def `: the
  trailing-space prompt is out of distribution for this tokenizer (spaces attach to the next
  token), so samples from `def ` are noisier than from `def`.
- **Versus the pilot at equal tokens:** not a like-for-like comparison. The pilot (30M, ctx 512,
  8,192-token batch, the-stack-smol) reached val 3.17 at 10.2M tokens and 2.41 at 60M; Ember had
  val 4.00 at 49.8M tokens. Ember takes 32× fewer optimizer steps per token (262k-token batch) and
  was still in a 78.6M-token warmup, so it is behind per token early on, and ahead per step (val
  4.00 at step 190 vs the pilot's 5.00 at step 250). The val sets differ (starcoderdata vs smol),
  so absolute values are not comparable either.

**Verdict: healthy.** Nothing suggests divergence or fp16 trouble; resume worked through a client
stop, a cancellation and two real preemptions.

## State on the volume

`ember-runs:/ember-100m-main/`: `ckpt.safetensors` at **step 760** (of 9,540; 199,229,440 of
2,500,853,760 tokens, 8.0%), `best.safetensors` (val 1.8092, step 760), `log.csv` (rows 0–760),
`samples.txt`, `run.txt`, `config.conf`, one `train-<utc>.log` per launch. The test run
`ember-100m-t4fit/` (4 steps) is also on the volume and is not part of the run.

## Remaining compute

8,780 steps / 2,301,624,320 tokens. At the measured 19,069 tokens/s that is ~33.5 A10G-hours
(~$38 at $1.148/h, more than the remaining Modal credit). Kaggle 2×T4 with the data-parallel
trainer (`--devices cuda:0,cuda:1`, on `main` since `a5cb82c`; `devices` is not a trajectory key
and `grad_accum = 64` is a multiple of 2) is the main path: the bench numbers above give 9,740
tokens/s on one T4 at batch 4 ctx 1024, so at the measured 1.66–1.80× DDP scaling (100M, ctx 512)
expect roughly 16–17.5k tokens/s — **an estimate, not measured at ctx 1024** — or ~37–40 h,
about 1.3 weeks of Kaggle's 30 h/week. Use `--ckpt_interval 30` there (~8 min at ~16 s/step).

## Resuming

Modal (from this branch until `--spawn` is on main; run from the worktree root):

```bash
export MSYS_NO_PATHCONV=1
W=C:/Users/dasari/audit/modal/withmodal.sh
$W modal run --detach ember/modal/app.py::train_run --config ember/main/ember-100m.conf \
    --run-name ember-100m-main --gpu A10G --data ember-starcoder-py-tok16k \
    --hours 3 --spawn --extra "--stop_after 1520"     # stop_after: absolute step, a multiple of 40
$W modal app logs <app id printed by modal run>        # follow
$W modal container list; $W modal app list            # afterwards: nothing running
$W modal billing report --for today --resolution h --json   # reconcile the SPAWNED row
```

Kaggle 2×T4: copy the run out of the volume, publish it as a private dataset, resume into
`/kaggle/working/run`, bring the result back:

```bash
$W modal volume get ember-runs /ember-100m-main/ckpt.safetensors  C:/Users/dasari/audit/kaggle/ember-100m-main/
$W modal volume get ember-runs /ember-100m-main/log.csv          C:/Users/dasari/audit/kaggle/ember-100m-main/
$W modal volume get ember-runs /ember-100m-main/samples.txt      C:/Users/dasari/audit/kaggle/ember-100m-main/
$W modal volume get ember-runs /ember-100m-main/best.safetensors C:/Users/dasari/audit/kaggle/ember-100m-main/
$W modal volume get ember-runs /ember-100m-main/run.txt          C:/Users/dasari/audit/kaggle/ember-100m-main/
# + dataset-metadata.json, then: kaggle datasets create -p C:/Users/dasari/audit/kaggle/ember-100m-main  (private)
# kernel (T4 x2): build ferrite-train --features cuda from main, then
#   mkdir -p /kaggle/working/run && cp /kaggle/input/<ckpt dataset>/* /kaggle/working/run/
#   ferrite-train train --config ember/main/ember-100m.conf \
#       --data /kaggle/input/ember-starcoder-py-tok16k --out /kaggle/working/run \
#       --devices cuda:0,cuda:1 --ckpt_interval 30 --stop_after <step that ends within ~11 h>
# afterwards: kaggle kernels output <kernel> -p <dir>, then put it back on the volume:
$W modal volume put --force ember-runs <dir>/ckpt.safetensors /ember-100m-main/ckpt.safetensors
#   (and log.csv, samples.txt, best.safetensors the same way)
```

ferrite-train checks the trajectory and the dataset fingerprint (the Kaggle dataset holds the same
`manifest.json` as the volume), so a wrong config or dataset fails loudly instead of training a
different run. Keep `eval_iters = 100` (it is in the config file) so the val set stays the same.

## Segment 2: Kaggle 2×T4, steps 760 → 2310

Source: branch `ember-seg2` at `23905e0` (`main` `5d48140` + `sample_prompt = "def"`; `sample_prompt`
is not a trajectory key, so the checkpoint resumed). Kaggle kernel `ember-main` (private), datasets
`ember-main-src` (git archive), `ember-100m-main-ckpt` (the run dir, published from the Modal
volume by a Modal CPU function, not through the laptop) and `ember-starcoder-py-tok16k`.
Rust 1.101.0, driver 580.178.04 / CUDA 13.0, two Tesla T4 (PCI 00:04.0, 00:05.0), all-reduce over
p2p. Logs: `C:\Users\dasari\audit\kaggle\ember-main\out-smoke\`, `...\out-seg2\`.

- **Resume checks:** the copied `ckpt.safetensors` had the volume's sha256 (`292a5205…`); ferrite-train
  accepted the trajectory and dataset fingerprint ("resumed from … at step 760") in both sessions.
  The smoke session (`--stop_after 780`) and the long session produced the **same** rows 770
  (train 1.85742) and 780 (train 1.84011): two independent 2×T4 resumes from 760 agree. Val at 780
  (smoke, `--eval_interval 20`): 1.7941, continuous with 1.8092 at 760.
- **Throughput (measured, 2×T4, ctx 1024, batch 4 × 64 accum):** steps 770–1130 non-eval rows median
  **15,954 tokens/s** (15,189–16,645), i.e. 1.64× the single-T4 bench (9,740). All-reduce 74.8 ms/step.
  From ~2.5 h into the session (step ~1150) throughput fell to a median **9,365 tokens/s**
  (7,087–9,771, steps 1300–2330). `nvidia-smi` sampled each minute shows both GPUs at 91–100 % for
  the first 2.5 h and then **idle (0 %) in 8–21 of every 30 minutes**, both GPUs together, power
  31–46 W while idle, temperatures 69–80 °C. So the GPUs were waiting on the host, not throttled.
  The cause was not determined; the shards were read from `/kaggle/input` (Modal copies them to
  local disk first). The next segment's script copies them to `/tmp/data` and logs `vmstat`
  (untested).
- **Session:** `--stop_after 3180` was not reached; the 11 h deadline (`timeout`) stopped training
  at step ~2339 after 39,527 s; the last checkpoint is **step 2310**. Kaggle GPU quota: 1.46 h used
  before, 12.60 h after the two sessions (smoke 0.13 h).
- **fp16:** no overflow, no skipped step; loss scale grew 65,536 → 131,072 at step 2000 (2,000 clean
  steps).

| step | tokens | lr | train loss | **val loss** | grad norm |
|---:|---:|---:|---:|---:|---:|
| 780 | 204.5M | 5.96e-4 | 1.8401 | **1.7941** (smoke) | 0.49 |
| 1140 | 298.8M | 5.89e-4 | 1.7153 | **1.6735** | 0.23 |
| 1520 | 398.5M | 5.77e-4 | 1.6415 | **1.6056** | 0.20 |
| 1900 | 498.1M | 5.61e-4 | 1.5977 | **1.5587** | 0.18 |
| 2280 | 597.7M | 5.41e-4 | 1.5466 | **1.5224** | 0.18 |

Largest train-loss rise between 10-step rows: 0.024; largest grad norm 0.88 (step 830).

State: `ember-runs:/ember-100m-main/` holds step **2310** (605,552,640 of 2,500,853,760 tokens, 24.2%):
`ckpt.safetensors` sha256 `3fb955ea…d07009`, `best.safetensors` (val 1.5224, step 2280)
`c24f08fe…64ea`, `log.csv` (rows to 2330; the resume trims rows after 2310), `samples.txt`,
`config.conf` (now this branch's config, `"def"`), `train-kaggle-seg2-20261230.log`. Backups:
`bak-760/` and `bak-2310/`. The Kaggle dataset `ember-100m-main-ckpt` has a version at step 2310.
Modal cost of the transfers: ~$0.06 (billing report).

## Segment 3: Kaggle 2×T4, steps 2310 → 4530

Source: `main` at `40e4dbe` (archived from branch `ember-seg3`), same kernel and datasets as segment 2.
Logs: `C:\Users\dasari\audit\kaggle\ember-main\out-seg3-smoke\`, `...\out-seg3\`.

### The segment-2 stall

- **What the segment-2 logs actually show.** The slow phase was about 11.4 s of host time added to
  every step, not minutes-long pauses. Steps 1400–2330 took a median 27.8 s (10-step rows of 278 s;
  the longest row was 370 s), against 16.4 s in the fast phase. 41.6 % of the 60 s `nvidia-smi` samples
  from 21:00 on read 0 %, which matches 1 − 16.4/27.8 = 0.41. The "8–21 idle minutes in every 30" came
  from sampling: two ~28–30 s steps fit in one 60 s sample interval, so the sample phase drifted
  slowly through the idle part of each step and produced long runs of 0 %. A 20-minute run of 0 %
  samples (21:19–21:38) overlaps rows that each took ~290 s. The idle time did not line up with
  checkpoints or evals. Checkpoint rows cost ~8 s per 30 steps in the fast phase (visible as every
  third row at ~15.2k instead of ~15.95k tok/s).
- **Likely cause.** `env.log` shows that `/kaggle/input/datasets/.../ember-starcoder-py-tok16k` is a
  **`fuse.gcsfuse`** mount, i.e. Cloud Storage over the network. The trainer reads every window
  synchronously at the start of a step: 256 reads of 2 KB (`ShardReader::read`, seek + `read_exact`),
  one after another, on the thread that drives the GPUs. The 6.1 GB of shards fit in the page cache
  after the start-up sha256 check. The slowdown began ~2.5 h in (step ~1140) and got worse over
  ~40 min. By then ~13 checkpoints of 1.06 GB had been written to `/kaggle/working`, which is a loop
  device, so every write passes through the page cache. That matches shard pages being pushed out of
  the cache, after which each window becomes a network read (~45 ms each × 256 ≈ 11.4 s per step).
  This was not reproduced in a controlled test; the fix below is consistent with it.
- **Ruled out in segment 3** (`mon.log` every 60 s, `vmstat -t 60`, `nvidia-smi` every 7 s):
  CPU steal 0 (vmstat `st` 0 throughout, us 43 / sy 5 / id 52 / wa 0.2); no swap (none configured);
  `/kaggle/working` at 7 % of its 20 GB. The page cache was full the whole session (MemFree ~4.7–5.9 GB,
  Cached ~21.5–23.7 GB out of 32 GB). GPU clock-event reason 0x4 (SW power cap) in 9,906 of 10,216
  busy samples: the T4s sit at their 70 W cap, the same as in the fast phase of segment 2.

### What changed (script only, no Rust change)

`run_main.py` copies the dataset to **`/dev/shm/data`** (tmpfs, 14 GB; the copy took 24 s) and
trains from there. tmpfs pages are never evicted (no swap), so shard reads can no longer miss the
cache, whatever the checkpoint writes do. If `/dev/shm` is too small it falls back to
`/tmp/data`. The script also checks `best.safetensors` against its sha256 alongside `ckpt`, and
logs `mon.log`, `vmstat.log` and `smi.csv` (7 s, with SM clock, pstate and clock-event reasons).
`ckpt_interval` stays at 30.

Evidence that it worked: the trainer's `/proc/<pid>/io` `read_bytes` stayed at **158.8 MB** (all of it
at start-up) from 18:13 to 04:11 UTC, while `rchar` grew 9.03 → 10.19 GB. So ~1.2 GB of window reads
were served from RAM with no block I/O. Throughput stayed flat for 10 h (below). Only 3.2 % of the 7 s
GPU-0 samples during training read < 10 %.

### Session

- **Smoke** (`--stop_after 2340`, 660 s): the checkpoint matched `3fb955ea…` and `best` matched
  `c24f08fe…`. It resumed at 2310 and reproduced segment 2's rows **2320 (train 1.54982) and 2330
  (1.55890)** exactly, at 16,214 / 15,449 tok/s where segment 2 ran at 9,448 / 9,692.
- **Long session** (kernel version 4, `--stop_after 4530 --eval_interval 380`, 11 h deadline): it
  reached **4530** by `stop_after` after 35,942 s of training (36,038 s for the whole script). The
  final checkpoint was written and the trainer exited with 0. Checks: the same two sha256s on input,
  trajectory and dataset fingerprint accepted ("resumed from … at step 2310").
- **Throughput:** 16,215 tok/s over the whole session including evals and checkpoints (16.16 s/step).
  Median of the non-eval rows per window: 2320–2800 **16,540**, 2800–3400 16,524, 3400–4000 16,517,
  4000–4530 16,502 (min 15,574, max 16,857). There was no slow phase. That is 1.70× the single-T4 bench
  and 1.04× segment 2's fast phase. All-reduce 74.8 ms/step.
- **fp16:** no overflow, no skipped step. The loss scale grew 131,072 → 262,144 at step 4000.

| step | tokens | lr | train loss | **val loss** | grad norm |
|---:|---:|---:|---:|---:|---:|
| 2660 | 697.3M | 5.18e-4 | 1.5208 | **1.4948** | 0.19 |
| 3040 | 796.9M | 4.91e-4 | 1.4769 | **1.4715** | 0.16 |
| 3420 | 896.5M | 4.62e-4 | 1.4832 | **1.4521** | 0.17 |
| 3800 | 996.1M | 4.30e-4 | 1.4624 | **1.4350** | 0.16 |
| 4180 | 1,095.8M | 3.97e-4 | 1.4433 | **1.4200** | 0.16 |
| 4530 | 1,187.5M | 3.66e-4 | 1.4309 | (no eval) | 0.16 |

Largest train-loss rise between 10-step rows: 0.027. Largest grad norm 0.23.

Output (`out-seg3\run\`): `ckpt.safetensors` at **step 4530** (1,187,512,320 of 2,500,853,760 tokens,
47.5 %), sha256 `44605894580bcccfa0d676f7fe256ace951905cea7384abcf9ae4558ad264e64`. The kernel logged
it and the laptop copy matches. `best.safetensors` (val 1.4200, step 4180) is
`e81ed9f7f0cbe5fc683cf37d972cbfb8070d5c3ecdf7207fcf5d4a2b1dff19c0`, which also matches.
`log.csv` ends at row 4530. Moving the checkpoint onto the Modal volume is left to the `ember-orch`
orchestrator and is not part of this segment.

## From segment 3 on: the orchestrator

From the end of Kaggle segment 3 the remaining segments are chained by the deployed Modal app
`ember-orch` (Kaggle 2×T4 ↔ Modal L40S, $12.60 training cap, laptop off):
[orchestrator.md](orchestrator.md). `ember/kaggle/ember-main/` holds the Kaggle driver it patches
and pushes (a copy of segment 3's `run_main.py` and `kernel-metadata.json`).
