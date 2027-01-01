"""Ember main run, laptop off: a deployed Modal app that chains the remaining training segments
between Kaggle 2xT4 (kernel vamsikrishna00007/ember-main) and Modal L40S (ember-ferrite `train`).

The state machine is `orch_core.py` (tested by `test_orch_core.py`); this file wires it to
Modal and Kaggle and holds the local commands. See docs/ember/orchestrator.md.

Deploy (from the repo root, once; ember-ferrite must be deployed first, it owns `train`):

    export MSYS_NO_PATHCONV=1; W="bash C:/Users/dasari/audit/modal/withmodal.sh"
    FERRITE_COMMIT=40e4dbe $W modal deploy ember/modal/app.py
    $W modal deploy ember/modal/orchestrator.py
    $W python ember/modal/orchestrator.py dryrun [--download]   # reads only, no writes
    $W python ember/modal/orchestrator.py init                  # state.json: waiting for segment 3

Local commands (read/write the ember-runs volume directly; no container, no cost):

    python ember/modal/orchestrator.py status [-n 20]   phase, step, spend, flags, last events
    python ember/modal/orchestrator.py pause [reason]   no new actions (the spend guard still runs)
    python ember/modal/orchestrator.py resume
    python ember/modal/orchestrator.py stop [--cancel]  halt; --cancel also cancels a running L40S call
    python ember/modal/orchestrator.py sync-ledger      append the orchestrator's spend to the ledger
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
if modal.is_local():
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, "/root")
import orch_core as oc  # noqa: E402

APP = "ember-orch"
TRAIN_APP, TRAIN_FN = "ember-ferrite", "train"
FILES = "/root/orch_files"
TICK_CPU, TICK_MEM = 1.0, 2048
TICK_USD_PER_S = TICK_CPU * 0.0000131 + TICK_MEM / 1024 * 0.00000222

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("kaggle==2.2.6")
    .add_local_file(HERE / "orch_core.py", "/root/orch_core.py")
    .add_local_file(REPO / "ember" / "main" / "ember-100m.conf", f"{FILES}/ember-100m.conf")
    .add_local_file(REPO / "ember" / "kaggle" / "ember-main" / "run_main.py", f"{FILES}/run_main.py")
    .add_local_file(REPO / "ember" / "kaggle" / "ember-main" / "kernel-metadata.json",
                    f"{FILES}/kernel-metadata.json")
)
app = modal.App(APP, image=image)
runs = modal.Volume.from_name("ember-runs")
FN_KW = dict(cpu=TICK_CPU, memory=TICK_MEM, volumes={"/runs": runs}, max_containers=1,
             secrets=[modal.Secret.from_name("kaggle")])


# ---------------------------------------------------------------- container side
def _kg(*args, timeout=3000) -> tuple[int, str]:
    env = dict(os.environ, KAGGLE_USERNAME="vamsikrishna00007")
    try:
        p = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env,
                           timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, f"kaggle {args[:2]} timed out after {timeout}s"


class ModalOps:
    root = "/runs"
    tick_usd_per_s = TICK_USD_PER_S

    def now(self):
        return time.time()

    def commit(self):
        runs.commit()

    def reload(self):
        runs.reload()

    def tmpdir(self):
        return "/tmp"

    def expected_config(self):
        return pathlib.Path(f"{FILES}/ember-100m.conf").read_text()

    def run_main_template(self):
        return pathlib.Path(f"{FILES}/run_main.py").read_text()

    # kaggle
    def kaggle_status(self, kernel):
        code, out = _kg("kernels", "status", kernel, timeout=120)
        if code != 0:
            raise RuntimeError(f"kaggle kernels status exit {code}: {out[-300:]}")
        return out

    def kaggle_output(self, kernel, dest):
        code, out = _kg("kernels", "output", kernel, "-p", dest, "-q")
        if code != 0:
            raise RuntimeError(f"kaggle kernels output exit {code}: {out[-300:]}")

    def kaggle_dataset_version(self, src, files, ds, msg):
        d = pathlib.Path("/tmp/ds")
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        for f in files:
            shutil.copy2(pathlib.Path(src) / f, d / f)
        (d / "dataset-metadata.json").write_text(json.dumps(
            {"title": ds.split("/")[1], "id": ds, "isPrivate": True,
             "licenses": [{"name": "other"}]}))
        code, out = _kg("datasets", "version", "-p", str(d), "-m", msg)
        return code == 0 and "error" not in out.lower(), out

    def kaggle_dataset_status(self, ds):
        code, out = _kg("datasets", "status", ds, timeout=120)
        return out if code == 0 else f"status-call-failed {out}"

    def kaggle_push_kernel(self, src):
        d = pathlib.Path("/tmp/kernel")
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        (d / "run_main.py").write_text(src)
        shutil.copy2(f"{FILES}/kernel-metadata.json", d / "kernel-metadata.json")
        code, out = _kg("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4",
                        timeout=600)
        ok = code == 0 and "successfully pushed" in out.lower() and "error" not in out.lower()
        return ok, out

    # modal
    def spawn_train(self, conf, run, data, extra, gpu, timeout_s):
        f = modal.Function.from_name(TRAIN_APP, TRAIN_FN).with_options(gpu=gpu, timeout=timeout_s,
                                                                   retries=0)
        return f.spawn(conf, run, data, extra).object_id

    def call_poll(self, call_id):
        fc = modal.FunctionCall.from_id(call_id)
        try:
            r = fc.get(timeout=0)
            return "done", {k: r.get(k) for k in ("exit", "wall_s", "log", "log_csv_tail",
                                                   "val_rows")}
        except TimeoutError:
            return "running", None
        except Exception as e:  # noqa: BLE001 -- failed, or a transient client error?
            err = f"{type(e).__name__}: {e}"
        # only an explicit terminal status from the call graph counts as ended
        graph = fc.get_call_graph()
        status = str(graph[0].status) if graph else "NONE"
        if any(s in status for s in ("SUCCESS", "FAILURE", "TERMINATED", "TIMEOUT",
                                     "INIT_FAILURE")):
            return "failed", f"{status}: {err}"
        raise RuntimeError(f"call {call_id}: get() raised {err} but status is {status}")

    def call_cancel(self, call_id):
        modal.FunctionCall.from_id(call_id).cancel()


@app.function(schedule=modal.Cron("*/10 * * * *"), timeout=3600, **FN_KW)
def tick():
    st = oc.tick(ModalOps())
    if st:
        print(f"phase {st['phase']} step {st['current']['step']} spend ${st['spend_usd']:.2f} "
              f"(+${st.get('overhead_usd', 0):.3f} ticks)", flush=True)


@app.function(timeout=1800, **FN_KW)
def dry_run(download: bool = False) -> str:
    """Everything a tick reads, nothing it writes: no state, no commit, no spawn, no push."""
    ops = ModalOps()
    out = []
    w = out.append
    ops.reload()
    store = oc.Store(ops.root)
    w(f"state.json: {store.load() if store.exists() else 'absent'}")
    for fl in ("PAUSE", "STOP"):
        w(f"flag {fl}: {store.flag(fl)}")
    raw = ops.kaggle_status(oc.KERNEL)
    w(f"kaggle kernels status: {raw!r} -> {oc.classify_kaggle(raw)}")
    w(f"kaggle datasets status {oc.CKPT_DS}: {ops.kaggle_dataset_status(oc.CKPT_DS)!r}")
    t = time.time()
    c = oc.canonical(store)
    w(f"run dir ckpt: step {c['step']} sha {c['ckpt_sha']} best {c['best_sha']} "
      f"({time.time() - t:.0f}s to hash)")
    w(f"run dir trajectory sha {oc.hashlib.sha256(c['trajectory'].encode()).hexdigest()[:16]}, "
      f"dataset {c['dataset'][:16]}, loss scaler {c['loss_scaler']}")
    w(f"config.conf == ember/main/ember-100m.conf: "
      f"{(store.run / 'config.conf').read_text() == ops.expected_config()}")
    w("bak dirs: " + ", ".join(sorted(p.name for p in store.run.iterdir()
                                     if p.name.startswith("bak-"))))
    lg = oc.check_log((store.run / "log.csv").read_text(), c["step"], c["step"] - 400)
    w(f"log.csv check to step {c['step']}: {lg}")
    for s in (c["step"], 4530):
        w(f"L40S plan from step {s}, spend $0: {oc.l40s_plan(s, 0.0)}")
    w(f"Kaggle stop_after from 7200: {oc.kaggle_stop(7200)}; from 6000: {oc.kaggle_stop(6000)}")
    pm = oc.patch_run_main(ops.run_main_template(), "c" * 64, "d" * 64, 9540)
    w("run_main.py patch: " + " | ".join(line for line in pm.splitlines()
                                          if line.split(" = ")[0] in
                                          ("STOP_AFTER", "EVAL_INTERVAL", "DEADLINE_H")))
    f = modal.Function.from_name(TRAIN_APP, TRAIN_FN)
    f.hydrate()
    f.with_options(gpu="L40S", timeout=3600, retries=0)
    w(f"{TRAIN_APP}.{TRAIN_FN}: found ({f.object_id}), with_options(gpu=L40S, retries=0) ok; not spawned")
    if download:
        d = pathlib.Path("/tmp/dry-out")
        t = time.time()
        ops.kaggle_output(oc.KERNEL, str(d))
        w(f"kernels output: {sorted(p.name for p in d.iterdir())} in {time.time() - t:.0f}s")
        if (d / "sha256.log").exists():
            sl = oc.parse_sha_log((d / "sha256.log").read_text())
            w(f"sha256.log: {sl}")
            for n, e in sl["end"].items():
                g = oc.sha256(d / "run" / n)
                w(f"  {n}: downloaded {g[:16]} end-of-session {e[:16]} "
                  f"{'OK' if g == e else 'MISMATCH'}")
            ci = oc.ckpt_info(d / "run" / "ckpt.safetensors")
            w(f"  output ckpt step {ci['step']}, trajectory == run's: "
              f"{ci['trajectory'] == c['trajectory']}, dataset == run's: "
              f"{ci['dataset'] == c['dataset']}")
            try:
                w(f"  log check: {oc.check_log((d / 'run' / 'log.csv').read_text(), ci['step'], ci['step'] - 400)}")
            except oc.Halt as e:
                w(f"  log check HALT: {e}")
    w("DRY RUN: nothing written")
    text = "\n".join(out)
    print(text, flush=True)
    return text


# ---------------------------------------------------------------- local side
def _vol():
    return modal.Volume.from_name("ember-runs")


def _read(path: str) -> bytes | None:
    try:
        return b"".join(_vol().read_file(path))
    except Exception:  # noqa: BLE001 -- not found
        return None


def _put(path: str, data: bytes):
    with _vol().batch_upload(force=True) as b:
        b.put_file(io.BytesIO(data), path)


def _ledger() -> pathlib.Path:
    return pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER",
                                       pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))


def cmd_status(n: int = 15):
    raw = _read(f"/{oc.ORCH}/state.json")
    if raw is None:
        print("no state.json (not initialised)")
        return
    st = json.loads(raw)
    t = st.get("train") or {}
    print(f"phase   {st['phase']}" + (f"  ({st['halt_reason']})" if st.get("halt_reason") else ""))
    print(f"step    {st['current']['step']} / {oc.TARGET_STEP}  ckpt {st['current']['ckpt_sha'][:12]}"
          f"  segment {st['seg']}")
    spend = st["spend_usd"]
    if st["phase"] == "TRAINING" and t.get("spawned_at"):
        run_s = time.time() - t["spawned_at"]
        spend += run_s * oc.L40S_USD_PER_S
        print(f"L40S    call {t['call_id']} running {run_s / 3600:.2f} h, {t['start']} -> "
              f"stop_after {t['stop_after']} (est {t['est_s'] / 3600:.1f} h, ${t['est_usd']})")
    print(f"spend   ${spend:.2f} training (cap ${oc.BUDGET_USD:.2f}) + "
          f"${st.get('overhead_usd', 0):.3f} ticks")
    k = st.get("kaggle") or {}
    print(f"kaggle  last status {k.get('last_status')}, session start step {k.get('start_step')}"
          f", stop_after {k.get('stop_after', '(segment 3: 4530)')}")
    if st.get("last_tick"):
        print(f"tick    last {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime(st['last_tick']))}")
    for fl in ("PAUSE", "STOP"):
        v = _read(f"/{oc.ORCH}/{fl}")
        if v is not None:
            print(f"FLAG    {fl}: {v.decode().strip()}")
    ev = (_read(f"/{oc.ORCH}/events.jsonl") or b"").decode().splitlines()
    print(f"events  ({len(ev)} total, last {n}):")
    for e in ev[-n:]:
        print("  " + e[:400])


def cmd_init(force: bool = False):
    if _read(f"/{oc.ORCH}/state.json") is not None and not force:
        sys.exit("state.json exists; use --force to overwrite")
    # segment 3 on Kaggle started from step 2310 (docs/ember/main-run.md, run_main.py CKPT_SHA)
    st = oc.initial_state(
        2310, "3fb955ea5ba465b28865bf959c11cb49eb0d8ddb0f145f572763ed38a7d07009",
        "c24f08feb429cccf98320843023bb7654cc900a91ae824b7afc650254beb64ea", 3)
    st["kaggle"]["stop_after"] = 4530
    _put(f"/{oc.ORCH}/state.json", json.dumps(st, indent=1, sort_keys=True).encode())
    ev = _read(f"/{oc.ORCH}/events.jsonl") or b""
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": "init",
           "phase": st["phase"], "step": 2310}
    _put(f"/{oc.ORCH}/events.jsonl", ev + (json.dumps(rec) + "\n").encode())
    print("initialised: WAIT_KAGGLE for segment 3 (start step 2310)")


def cmd_flag(name: str, text: str):
    _put(f"/{oc.ORCH}/{name}", (text or "set") .encode())
    print(f"{name} set")


def cmd_resume():
    try:
        _vol().remove_file(f"/{oc.ORCH}/PAUSE")
        print("PAUSE removed")
    except Exception as e:  # noqa: BLE001
        print(f"no PAUSE flag ({type(e).__name__})")


def cmd_stop(cancel: bool):
    cmd_flag("STOP", "cancel" if cancel else "stop")
    if cancel:
        st = json.loads(_read(f"/{oc.ORCH}/state.json") or b"{}")
        t = st.get("train") or {}
        if st.get("phase") == "TRAINING" and t.get("call_id"):
            modal.FunctionCall.from_id(t["call_id"]).cancel()
            print(f"cancelled {t['call_id']}")


def cmd_dryrun(download: bool):
    t = time.time()
    try:
        print(modal.Function.from_name(APP, "dry_run").remote(download))
    finally:
        _ledger_row("ember-orch/dry_run", time.time() - t, TICK_USD_PER_S,
                    f"dry run download={download}")


def _ledger_row(appname: str, seconds: float, rate: float, note: str, usd: float | None = None):
    p = _ledger()
    with open(p, "a", newline="") as f:
        csv.writer(f).writerow([_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                                appname, "cpu" if "L40S" not in note else "L40S",
                                f"{seconds:.0f}",
                                f"{usd if usd is not None else seconds * rate:.4f}", note])


def cmd_sync_ledger():
    st = json.loads(_read(f"/{oc.ORCH}/state.json") or b"{}")
    have = _ledger().read_text() if _ledger().exists() else ""
    for s in st.get("spend_log", []):
        tag = f"orch-call={s['call_id']}"
        if tag not in have:
            _ledger_row("ember-orch/train", s["seconds"], oc.L40S_USD_PER_S,
                        f"L40S seg{s['seg']} {s['end']} {tag} (wall since spawn; reconcile)",
                        s["usd"])
            print("added", tag)
    done = sum(float(r["estimated_usd"] or 0) for r in csv.DictReader(io.StringIO(have))
               if r.get("app") == "ember-orch/tick")
    delta = st.get("overhead_usd", 0) - done
    if delta > 0.0005:
        _ledger_row("ember-orch/tick", delta / TICK_USD_PER_S, TICK_USD_PER_S,
                    "scheduled ticks (estimate)", delta)
        print(f"added tick overhead ${delta:.4f}")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="orchestrator.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("-n", type=int, default=15)
    s = sub.add_parser("init")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("pause")
    s.add_argument("reason", nargs="?", default="paused by hand")
    sub.add_parser("resume")
    s = sub.add_parser("stop")
    s.add_argument("--cancel", action="store_true")
    s = sub.add_parser("dryrun")
    s.add_argument("--download", action="store_true")
    sub.add_parser("sync-ledger")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        cmd_status(a.n)
    elif a.cmd == "init":
        cmd_init(a.force)
    elif a.cmd == "pause":
        cmd_flag("PAUSE", a.reason)
    elif a.cmd == "resume":
        cmd_resume()
    elif a.cmd == "stop":
        cmd_stop(a.cancel)
    elif a.cmd == "dryrun":
        cmd_dryrun(a.download)
    elif a.cmd == "sync-ledger":
        cmd_sync_ledger()


if __name__ == "__main__":
    main(sys.argv[1:])
