# Ember main run: the laptop-off orchestrator

`ember/modal/orchestrator.py` (Modal app **`ember-orch`**) finishes the main run without the
laptop. A scheduled CPU function (`tick`, cron `*/10 * * * *`, 1 core / 2 GiB, `max_containers=1`)
advances a state machine (`ember/modal/orch_core.py`, tests in `ember/modal/test_orch_core.py`)
whose state lives on the `ember-runs` volume:

- `ember-runs:/orchestrator/state.json` — the phase and everything it needs (rewritten atomically)
- `ember-runs:/orchestrator/events.jsonl` — append-only log of every transition and check
- `ember-runs:/orchestrator/PAUSE`, `.../STOP` — flag files (see below)

Training itself is `ember-ferrite.train` (the same function as `train_run`), deployed with
`FERRITE_COMMIT=40e4dbe` (the Ferrite source Kaggle segment 3 runs; no crate changed since) and
spawned by the tick with `with_options(gpu="L40S", timeout=..., retries=0)`.

## The plan it follows

1. **WAIT_KAGGLE** — poll `kaggle kernels status vamsikrishna00007/ember-main`. ERROR/CANCEL halts.
2. **PULL_KAGGLE** — `kaggle kernels output`, then refuse unless: `sha256.log` says the session
   started from the expected checkpoint sha; the downloaded `ckpt`/`best` match the end-of-session
   shas; the checkpoint's `ferrite_train.trajectory` and dataset fingerprint equal the run's; the
   step advanced and is not past `stop_after`; `log.csv` has a row at the step, only finite losses,
   and no train loss above 3.0 in the segment; `config.conf` equals `ember/main/ember-100m.conf`.
   Then `bak-<oldstep>/` is written (or an existing one with the same ckpt sha reused), the files are
   copied in as `.orch-*.partial` and renamed (ckpt last), and the volume shas are checked again.
   If the run dir already holds the Kaggle result (the local watcher copied it first), nothing is
   copied. If it holds neither the start nor the end checkpoint, it waits 3 ticks, then halts.
3. **LAUNCH_MODAL → TRAINING** — L40S, `--stop_after S --ckpt_interval 80 --eval_interval 380`,
   S = min(9540, step + min(3000, affordable steps)) rounded down to a multiple of 80 (ferrite-train
   only checkpoints on `step % ckpt_interval == 0`). Affordable = ($12.60 − spent − $0.60 reserve)
   at $2.149/h, 7.2 s/step, 600 s start-up. From step 4530 that is **S = 7200** (2,670 steps,
   est. 5.5 h, **$11.83**). The function timeout is capped so one attempt cannot cost more than
   the budget left even if no tick ever runs again (21,046 s at $0 spent). The state is written as
   LAUNCHING *before* the spawn; a tick that finds LAUNCHING halts rather than spawning again.
   Every tick: spend = wall time since spawn × $2.149/h (queueing counted, so an over-estimate);
   if spend by the next tick would pass $12.60, the call is cancelled (≤ 80 steps lost).
4. **VERIFY_MODAL** — same trajectory, step advanced and ≤ S, log sane.
5. **PUSH_KAGGLE** — `bak-<step>/`, new version of the dataset `ember-100m-main-ckpt` from the run
   dir (the `ckpt_to_kaggle.py` file set), wait for `ready`, then push the kernel with
   `ember/kaggle/ember-main/run_main.py` patched: `CKPT_SHA`/`BEST_SHA` = the new files,
   `STOP_AFTER` = min(9540, step + 2,432) rounded down to a multiple of 120 (the 11.5 h reach at
   15,400 tok/s; multiple of Kaggle's ckpt interval 30 and of 40), `DEADLINE_H = 11.0`. A failed push
   (quota) halts. A COMPLETE status seen within 30 min of the push and before RUNNING is ignored
   (it is the previous session's), and the pull also checks `sha256.log`'s start sha.
6. Back to 2. After a Kaggle segment: L40S again if the budget still pays for ≥ 160 steps, otherwise
   another Kaggle session. **DONE** at step 9540. Eval/release stays manual; nothing is ever
   published to Hugging Face.

Expected course: segment 3 ends ~05:30 UTC 2027-01-02 at ~4530 → L40S to ~7200 (~11:30 UTC) →
Kaggle 7200 → 9540 (~11 h, if the 2×T4 holds ~15k tok/s; otherwise it stops at the deadline and the
budget being spent, a further Kaggle session is pushed — the week's quota should have ~8 h left).

Never two trainings: a Modal launch refuses while the kernel is RUNNING/QUEUED, a Kaggle push
refuses while a Modal call is recorded as running or the kernel is RUNNING/QUEUED, and a Modal call
counts as ended only on a result or an explicit terminal call-graph status (a client error is
retried next tick, never read as "finished"). Transient errors are retried; 18 in a row (3 h)
halt, except in TRAINING where the spend guard keeps running.

## Commands (laptop, any time; they only touch the volume)

```bash
export MSYS_NO_PATHCONV=1
W="bash C:/Users/dasari/audit/modal/withmodal.sh"
P=C:/Users/dasari/AppData/Local/pipx/pipx/venvs/modal/Scripts/python.exe   # modal's Python
$W $P ember/modal/orchestrator.py status [-n 30]   # phase, step, spend, flags, last events
$W $P ember/modal/orchestrator.py pause "reason"   # no new actions; the spend guard still runs
$W $P ember/modal/orchestrator.py resume
$W $P ember/modal/orchestrator.py stop             # halt; a running L40S call is left to
                                                   # finish (its checkpoint stays), nothing after
$W $P ember/modal/orchestrator.py stop --cancel    # halt and cancel a running L40S call now
$W $P ember/modal/orchestrator.py sync-ledger      # copy its spend into ~/audit/modal/ledger.csv
$W $P ember/modal/orchestrator.py dryrun [--download]   # reads only
$W modal app logs ember-orch                       # tick output
$W modal app stop ember-orch                       # remove the schedule entirely
```

After a HALT: read the reason (`status`), fix the cause, edit `state.json` (`modal volume get` /
`put --force`) to the phase to resume from, and remove `STOP` if set.

## Cost

Training: at most **$12.60** (cap), planned $11.83. Ticks: ~5–15 s of 1 core every 10 min,
≈ $0.03/day; a pull or dataset push is a few minutes of the same. Worst case with every guard
failing at once (ticks stop for good mid-segment): one L40S attempt bounded by its timeout,
still ≤ the budget left.
