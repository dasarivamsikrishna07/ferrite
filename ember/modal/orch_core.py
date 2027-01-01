"""Ember main-run orchestrator: the state machine, with no Modal or Kaggle imports.

`orchestrator.py` runs `tick(ops)` from a scheduled Modal CPU function every 10 minutes and gives it
real `ops` (Kaggle CLI, Modal function calls, the ember-runs volume mounted at `ops.root`);
`test_orch_core.py` gives it fakes. Everything the machine knows lives in
`<root>/orchestrator/state.json` (rewritten atomically) and `<root>/orchestrator/events.jsonl`
(append-only), so a tick can die anywhere and the next one picks up from the last written phase.

Phases (one segment after another, never two trainings at once):

    WAIT_KAGGLE -> PULL_KAGGLE -> (LAUNCH_MODAL -> LAUNCHING -> TRAINING -> VERIFY_MODAL)
                -> PUSH_KAGGLE -> PUSHING_KERNEL -> WAIT_KAGGLE -> ... -> DONE
    any phase -> HALTED(reason)   (needs a person; nothing happens until state.json is edited)

Safety rules it keeps:
  * a launch is written to state (LAUNCHING) before the spawn, and a tick that finds LAUNCHING
    halts instead of spawning again (an orphan is possible, a double launch is not);
  * Modal spend = wall time since spawn x the L40S container price (counts queueing too, so it is
    an over-estimate); a call is cancelled when spend by the *next* tick would pass BUDGET_USD;
  * every overwrite of the run dir is preceded by a bak-<step>/ copy of the files it replaces;
  * any sha256 / step / trajectory mismatch halts; nothing is retried blindly.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import struct
import time

# ---- the run ----
RUN = "ember-100m-main"
DATA = "ember-starcoder-py-tok16k"
TARGET_STEP = 9540
TOKENS_PER_STEP = 4 * 64 * 1024
KERNEL = "vamsikrishna00007/ember-main"
CKPT_DS = "vamsikrishna00007/ember-100m-main-ckpt"
RUN_FILES = ["ckpt.safetensors", "best.safetensors", "log.csv", "samples.txt", "run.txt",
             "config.conf"]

# ---- Modal L40S (prices as ember/modal/app.py: GPU + 2 cores + 8 GiB) ----
L40S_USD_PER_S = 0.000553 + 2 * 0.0000131 + 8 * 0.00000222      # $2.149/h
BUDGET_USD = 12.60          # everything this orchestrator may spend on training, in total
RESERVE_USD = 0.60          # kept back when planning: tick overhead + one poll interval of slack
TICK_S = 600                # the schedule; the spend guard looks one tick ahead
SEC_PER_STEP_L40S = 7.2     # bench 6.861 s (docs/ember/modal.md) + evals/checkpoints
STARTUP_S = 600             # container start + copying the shards to local disk
L40S_MAX_STEPS = 3000
L40S_MIN_STEPS = 160        # not worth a launch below this
L40S_CKPT_INTERVAL = 80     # stop_after must be a multiple (ferrite-train saves on done % ckpt_interval == 0)
EVAL_INTERVAL = 380

# ---- Kaggle 2xT4 ----
KAGGLE_TOK_S = 15400
KAGGLE_HOURS = 11.5
KAGGLE_CKPT_INTERVAL = 30   # run_main.py's --ckpt_interval; STOP_AFTER a multiple of lcm(30, 40)
KAGGLE_STOP_MULT = 120
KAGGLE_DEADLINE_H = 11.0
PUSH_GRACE_S = 1800         # after a push, a COMPLETE status seen before RUNNING is the old session
DATASET_READY_WAIT_S = 3 * 3600

ORCH = "orchestrator"
MAX_ERRORS = 18            # consecutive failed ticks (3 h) before halting


class Halt(Exception):
    """Stop the machine: something needs a person."""


# ---------------------------------------------------------------- helpers
def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def st_meta(p) -> dict:
    """safetensors __metadata__ (header JSON only, the tensors are not read)."""
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 64 << 20:
            raise Halt(f"{p}: bad safetensors header length {n}")
        return json.loads(f.read(n)).get("__metadata__", {})


def ckpt_info(p) -> dict:
    m = st_meta(p)
    try:
        step = int(m["step"])
    except (KeyError, ValueError):
        raise Halt(f"{p}: no step in checkpoint metadata")
    return {"step": step, "trajectory": m.get("ferrite_train.trajectory", ""),
            "dataset": m.get("ferrite_train.dataset", ""),
            "loss_scaler": m.get("ferrite_train.loss_scaler", "")}


def check_log(text: str, upto: int, frm: int) -> dict:
    """log.csv sanity up to the checkpoint step: finite losses, a row at the step, no blow-up."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or "train_loss" not in rows[0]:
        raise Halt("log.csv: no header/rows")
    kept = [r for r in rows if int(r["step"]) <= upto]
    steps = [int(r["step"]) for r in kept]
    if upto not in steps:
        raise Halt(f"log.csv: no row at checkpoint step {upto} (last {steps[-1:]})")
    last_train = None
    for r in kept:
        for k in ("train_loss", "val_loss", "grad_norm"):
            v = r.get(k, "")
            if v == "":
                continue
            x = float(v)
            if not math.isfinite(x):
                raise Halt(f"log.csv: {k} = {v} at step {r['step']}")
        if r.get("train_loss"):
            last_train = float(r["train_loss"])
    seg = [float(r["train_loss"]) for r in kept if int(r["step"]) > frm and r.get("train_loss")]
    if last_train is None or last_train > 3.0:
        raise Halt(f"log.csv: last train loss {last_train} (expected < 3.0 this late in the run)")
    if seg and max(seg) > 3.0:
        raise Halt(f"log.csv: train loss reached {max(seg)} in this segment")
    vals = [(int(r["step"]), float(r["val_loss"])) for r in kept if r.get("val_loss")]
    return {"rows": len(kept), "last_train": last_train, "last_val": vals[-1] if vals else None}


def l40s_plan(step: int, spent: float) -> dict | None:
    """stop_after / timeout for the next L40S segment, or None if the budget cannot pay for one."""
    left = BUDGET_USD - spent - RESERVE_USD
    usable_s = left / L40S_USD_PER_S
    n = int((usable_s - STARTUP_S) / SEC_PER_STEP_L40S)
    n = min(n, L40S_MAX_STEPS, TARGET_STEP - step)
    stop = step + n
    if stop < TARGET_STEP:
        stop -= stop % L40S_CKPT_INTERVAL
    if stop - step < min(L40S_MIN_STEPS, TARGET_STEP - step) or stop <= step:
        return None
    est_s = STARTUP_S + (stop - step) * SEC_PER_STEP_L40S
    # one attempt (retries=0) can never cost more than the budget left, even if no tick runs
    timeout = int(min(est_s * 1.25 + 600, (BUDGET_USD - spent) / L40S_USD_PER_S - 60, 24 * 3600))
    return {"start": step, "stop_after": stop, "est_s": int(est_s),
            "est_usd": round(est_s * L40S_USD_PER_S, 2), "timeout_s": timeout}


def kaggle_stop(step: int) -> int:
    n = int(KAGGLE_HOURS * 3600 * KAGGLE_TOK_S / TOKENS_PER_STEP)
    stop = step + n
    if stop >= TARGET_STEP:
        return TARGET_STEP
    return stop - stop % KAGGLE_STOP_MULT


def patch_run_main(src: str, ckpt_sha: str, best_sha: str, stop: int) -> str:
    vals = {"STOP_AFTER": str(stop), "EVAL_INTERVAL": str(EVAL_INTERVAL),
            "DEADLINE_H": str(KAGGLE_DEADLINE_H), "CKPT_SHA": f'"{ckpt_sha}"',
            "BEST_SHA": f'"{best_sha}"'}
    for k, v in vals.items():
        src, n = re.subn(rf"^{k} = .*$", f"{k} = {v}", src, flags=re.M)
        if n != 1:
            raise Halt(f"run_main.py template: {k} found {n} times")
    return src


def parse_sha_log(text: str) -> dict:
    """run_main.py's sha256.log -> {'start': {name: (got, expected, ok)}, 'end': {name: sha}}."""
    start, end = {}, {}
    for line in text.splitlines():
        m = re.match(r"^(\S+) sha256 ([0-9a-f]{64}) expected ([0-9a-f]{64}): (OK|MISMATCH)$", line)
        if m:
            start[m.group(1)] = (m.group(2), m.group(3), m.group(4) == "OK")
            continue
        m = re.match(r"^([0-9a-f]{64})  (\S+)  \(end of session\)$", line)
        if m:
            end[m.group(2)] = m.group(1)
    return {"start": start, "end": end}


def classify_kaggle(text: str) -> str:
    t = text.upper()
    for s in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if s in t:
            return s
    return "UNKNOWN"


# ---------------------------------------------------------------- state store
class Store:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.d = self.root / ORCH
        self.run = self.root / RUN

    def exists(self) -> bool:
        return (self.d / "state.json").exists()

    def load(self) -> dict:
        return json.loads((self.d / "state.json").read_text())

    def save(self, st: dict):
        self.d.mkdir(parents=True, exist_ok=True)
        tmp = self.d / ".state.json.tmp"
        tmp.write_text(json.dumps(st, indent=1, sort_keys=True))
        os.replace(tmp, self.d / "state.json")

    def event(self, now: float, kind: str, **kw):
        self.d.mkdir(parents=True, exist_ok=True)
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "kind": kind, **kw}
        with open(self.d / "events.jsonl", "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        print("EVENT", json.dumps(rec, sort_keys=True), flush=True)

    def flag(self, name: str) -> str | None:
        p = self.d / name
        return p.read_text().strip() if p.exists() else None


def initial_state(start_step: int, ckpt_sha: str, best_sha: str, seg: int) -> dict:
    return {"phase": "WAIT_KAGGLE", "seg": seg,
            "current": {"step": start_step, "ckpt_sha": ckpt_sha, "best_sha": best_sha},
            "kaggle": {"expect_ckpt_sha": ckpt_sha, "expect_best_sha": best_sha,
                       "start_step": start_step, "pushed_at": None, "seen_running": True,
                       "last_status": None},
            "train": None, "push": None, "spend_usd": 0.0, "overhead_usd": 0.0,
            "spend_log": [], "halt_reason": None}


# ---------------------------------------------------------------- run-dir operations
def backup(store: Store, ops, now, step: int, ckpt_sha: str) -> str:
    """bak-<step>/ holding the run files; reuse one that already has this ckpt."""
    r = store.run
    b = r / f"bak-{step}"
    if (b / "ckpt.safetensors").exists():
        if sha256(b / "ckpt.safetensors") == ckpt_sha:
            return b.name
        b = r / f"bak-{step}-{int(now)}"
    tmp = r / f".{b.name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    for f in RUN_FILES:
        if (r / f).exists():
            shutil.copy2(r / f, tmp / f)
    if sha256(tmp / "ckpt.safetensors") != ckpt_sha:
        raise Halt(f"backup {b.name}: copied ckpt sha differs from {ckpt_sha[:12]}")
    os.replace(tmp, b)
    ops.commit()
    store.event(now, "backup", dir=b.name, step=step, ckpt_sha=ckpt_sha)
    return b.name


def canonical(store: Store) -> dict:
    c = store.run / "ckpt.safetensors"
    info = ckpt_info(c)
    info["ckpt_sha"] = sha256(c)
    info["best_sha"] = sha256(store.run / "best.safetensors")
    return info


# ---------------------------------------------------------------- phases
def _spend(st, now):
    t = st["train"]
    return st["spend_usd"] + (now - t["spawned_at"]) * L40S_USD_PER_S


def ph_wait_kaggle(st, store, ops, now, paused):
    k = st["kaggle"]
    raw = ops.kaggle_status(KERNEL)
    s = classify_kaggle(raw)
    if s != k.get("last_status"):
        store.event(now, "kaggle_status", status=s, raw=raw[-300:])
        k["last_status"] = s
    if s in ("RUNNING", "QUEUED"):
        k["seen_running"] = True
        return
    if paused or s == "UNKNOWN":
        return
    if s == "COMPLETE":
        if not k.get("seen_running") and now - (k.get("pushed_at") or 0) < PUSH_GRACE_S:
            return  # the status of the previous session; ours has not started yet
        st["phase"] = "PULL_KAGGLE"
        return
    raise Halt(f"Kaggle kernel {KERNEL} ended {s}: {raw[-300:]}")


def ph_pull_kaggle(st, store, ops, now, paused):
    if paused:
        return
    k = st["kaggle"]
    out = pathlib.Path(ops.tmpdir()) / "kaggle-out"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ops.kaggle_output(KERNEL, str(out))
    rd = out / "run"
    shalog = out / "sha256.log"
    if not shalog.exists() or not (rd / "ckpt.safetensors").exists():
        raise Halt("Kaggle output has no sha256.log or run/ckpt.safetensors")
    sl = parse_sha_log(shalog.read_text())
    got, want, ok = sl["start"].get("ckpt.safetensors", (None, None, False))
    if want != k["expect_ckpt_sha"] or not ok:
        raise Halt(f"Kaggle session did not start from {k['expect_ckpt_sha'][:12]} "
                   f"(sha256.log: got {str(got)[:12]} expected {str(want)[:12]} ok={ok})")
    end = sl["end"]
    for n in ("ckpt.safetensors", "best.safetensors"):
        if n not in end:
            raise Halt(f"sha256.log has no end-of-session sha for {n}")
        g = sha256(rd / n)
        if g != end[n]:
            raise Halt(f"downloaded {n} sha {g[:12]} != end-of-session {end[n][:12]}")
    new = ckpt_info(rd / "ckpt.safetensors")
    cur = canonical(store)
    if new["trajectory"] != cur["trajectory"] or new["dataset"] != cur["dataset"]:
        raise Halt("Kaggle checkpoint trajectory/dataset differs from the run's")
    if new["step"] <= k["start_step"]:
        raise Halt(f"Kaggle session made no progress (step {new['step']}, "
                   f"started {k['start_step']})")
    if new["step"] > k.get("stop_after", TARGET_STEP):
        raise Halt(f"Kaggle checkpoint step {new['step']} past its stop_after")
    log = check_log((rd / "log.csv").read_text(), new["step"], k["start_step"])
    if end["ckpt.safetensors"] == cur["ckpt_sha"]:
        store.event(now, "pull_already_installed", step=new["step"], ckpt_sha=cur["ckpt_sha"])
    else:
        if cur["ckpt_sha"] != k["expect_ckpt_sha"]:
            # maybe another copier (the local watcher) is half-way through: give it 3 ticks
            k["foreign_tries"] = k.get("foreign_tries", 0) + 1
            store.event(now, "pull_run_dir_foreign", ckpt_sha=cur["ckpt_sha"],
                        tries=k["foreign_tries"])
            if k["foreign_tries"] <= 3:
                return
            raise Halt(f"run dir ckpt {cur['ckpt_sha'][:12]} is neither the session's start "
                       f"{k['expect_ckpt_sha'][:12]} nor its end: someone else changed it")
        conf = (store.run / "config.conf").read_text()
        if conf != ops.expected_config():
            raise Halt("run dir config.conf differs from ember/main/ember-100m.conf")
        backup(store, ops, now, cur["step"], cur["ckpt_sha"])
        r = store.run
        names = [n for n in ("log.csv", "samples.txt", "run.txt", "best.safetensors",
                             "ckpt.safetensors") if (rd / n).exists()]
        for n in names:
            shutil.copy2(rd / n, r / f".orch-{n}.partial")
        for n in names:  # ckpt last
            os.replace(r / f".orch-{n}.partial", r / n)
        if (out / "train.log").exists():
            shutil.copy2(out / "train.log", r / f"train-kaggle-seg{st['seg']}.log")
        ops.commit()
        store.event(now, "pull_installed", seg=st["seg"], step=new["step"],
                    ckpt_sha=end["ckpt.safetensors"], best_sha=end["best.safetensors"], log=log)
    ops.reload()
    now_c = canonical(store)
    if now_c["ckpt_sha"] != end["ckpt.safetensors"] or now_c["best_sha"] != end["best.safetensors"]:
        raise Halt("after install the run dir shas differ from the Kaggle session's")
    st["current"] = {"step": now_c["step"], "ckpt_sha": now_c["ckpt_sha"],
                     "best_sha": now_c["best_sha"]}
    st["seg"] += 1
    st["phase"] = next_after_kaggle(st)


def next_after_kaggle(st) -> str:
    if st["current"]["step"] >= TARGET_STEP:
        return "DONE"
    if l40s_plan(st["current"]["step"], st["spend_usd"] + st["overhead_usd"]):
        return "LAUNCH_MODAL"
    return "PUSH_KAGGLE"


def ph_launch_modal(st, store, ops, now, paused):
    if paused:
        return
    cur = st["current"]
    plan = l40s_plan(cur["step"], st["spend_usd"] + st["overhead_usd"])
    if not plan:
        st["phase"] = "PUSH_KAGGLE"
        store.event(now, "budget_no_l40s", spend=st["spend_usd"])
        return
    s = classify_kaggle(ops.kaggle_status(KERNEL))
    if s in ("RUNNING", "QUEUED"):
        raise Halt(f"Kaggle kernel is {s} while a Modal launch is due: two trainings")
    c = canonical(store)
    if c["ckpt_sha"] != cur["ckpt_sha"] or c["step"] != cur["step"]:
        raise Halt(f"run dir ckpt (step {c['step']}) is not the expected step {cur['step']}")
    conf = (store.run / "config.conf").read_text()
    if conf != ops.expected_config():
        raise Halt("run dir config.conf differs from ember/main/ember-100m.conf")
    backup(store, ops, now, c["step"], c["ckpt_sha"])
    extra = ["--stop_after", str(plan["stop_after"]), "--ckpt_interval", str(L40S_CKPT_INTERVAL),
             "--eval_interval", str(EVAL_INTERVAL)]
    st["train"] = {**plan, "extra": extra, "gpu": "L40S", "call_id": None, "intent_at": now,
                   "spawned_at": None, "seg": st["seg"], "start_ckpt_sha": c["ckpt_sha"],
                   "trajectory_sha": hashlib.sha256(c["trajectory"].encode()).hexdigest()}
    st["phase"] = "LAUNCHING"
    ops.save_state(st)  # durable before the spawn: a tick that dies here halts next time
    try:
        call_id = ops.spawn_train(conf, RUN, DATA, extra, "L40S", plan["timeout_s"])
    except Exception as e:  # noqa: BLE001 -- a failed spawn created no call
        raise Halt(f"spawn failed: {type(e).__name__}: {e}")
    t = ops.now()
    st["train"].update(call_id=call_id, spawned_at=t)
    st["phase"] = "TRAINING"
    store.event(now, "l40s_launched", call_id=call_id, **plan)


def ph_training(st, store, ops, now, paused):
    t = st["train"]
    elapsed = now - t["spawned_at"]
    nxt = _spend(st, now) + TICK_S * L40S_USD_PER_S
    over = "budget" if nxt > BUDGET_USD else \
        "overdue" if elapsed > 2 * t["timeout_s"] + 1800 else None
    try:
        state, info = ops.call_poll(t["call_id"])
    except Exception:
        if over:  # cannot see the call, but the guard still holds
            ops.call_cancel(t["call_id"])
            store.event(now, "l40s_cancelled", why=over + " (poll failed)",
                        elapsed_s=int(elapsed))
        raise
    if state == "running":
        if not over:
            return
        ops.call_cancel(t["call_id"])
        store.event(now, "l40s_cancelled", why=over, elapsed_s=int(elapsed),
                    spend_est=round(_spend(st, now), 3))
        t["cancelled_at"] = now
        state, info = "cancelled", over
    cost = elapsed * L40S_USD_PER_S
    st["spend_usd"] = round(st["spend_usd"] + cost, 4)
    st["spend_log"].append({"seg": t["seg"], "call_id": t["call_id"], "seconds": int(elapsed),
                            "usd": round(cost, 4), "end": state})
    store.event(now, "l40s_ended", state=state, info=str(info)[-600:], seconds=int(elapsed),
                usd=round(cost, 4), spend_total=st["spend_usd"])
    t["ended_at"] = now
    t["end_state"] = state
    st["phase"] = "VERIFY_MODAL"


def ph_verify_modal(st, store, ops, now, paused):
    t = st["train"]
    if t.get("cancelled_at") and now - t["cancelled_at"] < 120:
        return  # let the cancelled container's last commit land
    ops.reload()
    c = canonical(store)
    if hashlib.sha256(c["trajectory"].encode()).hexdigest() != t["trajectory_sha"]:
        raise Halt("checkpoint trajectory changed during the L40S segment")
    if c["step"] <= t["start"]:
        raise Halt(f"L40S segment made no progress (step {c['step']}, end {t['end_state']})")
    if c["step"] > t["stop_after"]:
        raise Halt(f"checkpoint step {c['step']} is past stop_after {t['stop_after']}")
    log = check_log((store.run / "log.csv").read_text(), c["step"], t["start"])
    st["current"] = {"step": c["step"], "ckpt_sha": c["ckpt_sha"], "best_sha": c["best_sha"]}
    store.event(now, "l40s_verified", step=c["step"], ckpt_sha=c["ckpt_sha"],
                best_sha=c["best_sha"], log=log, planned=t["stop_after"])
    st["seg"] += 1
    st["phase"] = "DONE" if c["step"] >= TARGET_STEP else "PUSH_KAGGLE"


def ph_push_kaggle(st, store, ops, now, paused):
    if paused:
        return
    cur = st["current"]
    p = st.get("push") or {}
    if p.get("ckpt_sha") != cur["ckpt_sha"]:
        p = {"ckpt_sha": cur["ckpt_sha"], "best_sha": cur["best_sha"], "step": cur["step"],
             "dataset_versioned_at": None, "dataset_ready": False}
        st["push"] = p
    if st.get("train") and st["train"].get("call_id") and not st["train"].get("end_state"):
        raise Halt("a Modal training call is still recorded as running")
    c = canonical(store)
    if c["ckpt_sha"] != cur["ckpt_sha"]:
        raise Halt("run dir ckpt changed since it was verified")
    if not p["dataset_versioned_at"]:
        s = classify_kaggle(ops.kaggle_status(KERNEL))
        if s in ("RUNNING", "QUEUED"):
            raise Halt(f"Kaggle kernel already {s}: refusing to start another session")
        backup(store, ops, now, c["step"], c["ckpt_sha"])
        ok, text = ops.kaggle_dataset_version(str(store.run), RUN_FILES, CKPT_DS,
                                              f"step {c['step']} {c['ckpt_sha'][:12]}")
        store.event(now, "dataset_version", ok=ok, out=text[-500:], step=c["step"])
        if not ok:
            raise Halt(f"kaggle datasets version failed: {text[-300:]}")
        p["dataset_versioned_at"] = now
        ops.save_state(st)
    if not p["dataset_ready"]:
        s = ops.kaggle_dataset_status(CKPT_DS)
        if "ready" not in s.lower():
            if "error" in s.lower() or now - p["dataset_versioned_at"] > DATASET_READY_WAIT_S:
                raise Halt(f"dataset {CKPT_DS} not ready: {s[-300:]}")
            return
        p["dataset_ready"] = True
        store.event(now, "dataset_ready", status=s[-100:])
    stop = kaggle_stop(cur["step"])
    src = patch_run_main(ops.run_main_template(), cur["ckpt_sha"], cur["best_sha"], stop)
    st["phase"] = "PUSHING_KERNEL"
    st["kaggle"] = {"expect_ckpt_sha": cur["ckpt_sha"], "expect_best_sha": cur["best_sha"],
                    "start_step": cur["step"], "stop_after": stop, "pushed_at": None,
                    "seen_running": False, "last_status": None}
    st["kaggle"]["push_attempt_at"] = now
    ops.save_state(st)
    ok, text = ops.kaggle_push_kernel(src)
    store.event(now, "kernel_push", ok=ok, out=text[-500:], stop_after=stop, start=cur["step"])
    if not ok:
        # maybe it went through anyway: PUSHING_KERNEL adopts a RUNNING/QUEUED kernel, or halts
        # after PUSH_GRACE_S (quota, bad metadata, ...)
        return
    st["kaggle"]["pushed_at"] = ops.now()
    st["phase"] = "WAIT_KAGGLE"


def ph_pushing_kernel(st, store, ops, now, paused):
    s = classify_kaggle(ops.kaggle_status(KERNEL))
    if s in ("RUNNING", "QUEUED"):
        st["kaggle"]["pushed_at"] = now
        st["kaggle"]["seen_running"] = True
        st["phase"] = "WAIT_KAGGLE"
        store.event(now, "kernel_push_adopted", status=s)
        return
    if now - (st["kaggle"].get("push_attempt_at") or 0) < PUSH_GRACE_S:
        return
    raise Halt(f"kernel push failed or was interrupted and the kernel is {s} "
               f"(quota?): check Kaggle")


def ph_launching(st, store, ops, now, paused):
    raise Halt("a Modal launch was interrupted before its call id was saved: check "
               "`modal app logs ember-ferrite` for an orphan train call")


PHASES = {"WAIT_KAGGLE": ph_wait_kaggle, "PULL_KAGGLE": ph_pull_kaggle,
          "LAUNCH_MODAL": ph_launch_modal, "LAUNCHING": ph_launching,
          "TRAINING": ph_training, "VERIFY_MODAL": ph_verify_modal,
          "PUSH_KAGGLE": ph_push_kaggle, "PUSHING_KERNEL": ph_pushing_kernel}


def tick(ops, max_steps: int = 8) -> dict:
    """One scheduled run: advance through as many phases as can be done now."""
    store = Store(ops.root)
    ops.reload()
    if not store.exists():
        print("no state.json: run `orchestrator.py init` first", flush=True)
        return {}
    st = store.load()
    t0 = ops.now()
    ops.save_state = lambda s: (store.save(s), ops.commit())
    for _ in range(max_steps):
        now = ops.now()
        stop = store.flag("STOP")
        paused = store.flag("PAUSE") is not None or stop is not None
        ph = st["phase"]
        if ph in ("DONE", "HALTED"):
            break
        if stop is not None and ph != "TRAINING":
            st["phase"], st["halt_reason"] = "HALTED", f"STOP flag: {stop}"
            store.event(now, "halted", reason=st["halt_reason"], at=ph)
            break
        if stop is not None and "cancel" in stop and ph == "TRAINING":
            ops.call_cancel(st["train"]["call_id"])
            st["train"]["cancelled_at"] = now
            store.event(now, "l40s_cancelled", why="STOP flag")
        try:
            PHASES[ph](st, store, ops, now, paused)
            st["errors"] = 0
        except Halt as e:
            st["phase"], st["halt_reason"] = "HALTED", str(e)
            store.event(now, "halted", reason=str(e), at=ph)
        except Exception as e:  # noqa: BLE001 -- transient (network, API): retry next tick
            st["errors"] = st.get("errors", 0) + 1
            store.event(now, "error", at=ph, n=st["errors"], err=f"{type(e).__name__}: {e}"[-500:])
            if st["errors"] >= MAX_ERRORS and ph != "TRAINING":
                st["phase"] = "HALTED"
                st["halt_reason"] = f"{st['errors']} consecutive errors in {ph}: {e}"
                store.event(now, "halted", reason=st["halt_reason"], at=ph)
            store.save(st)
            ops.commit()
            break
        store.save(st)
        ops.commit()
        if st["phase"] == ph:
            break
    st["overhead_usd"] = round(st.get("overhead_usd", 0.0) + (ops.now() - t0 + 5) * ops.tick_usd_per_s, 5)
    st["last_tick"] = ops.now()
    store.save(st)
    ops.commit()
    return st
