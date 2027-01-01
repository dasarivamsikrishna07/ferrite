"""Unit tests for orch_core with fake Kaggle / Modal / volume (python -m pytest ember/modal)."""
from __future__ import annotations

import json
import pathlib
import struct
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import orch_core as oc  # noqa: E402

TRAJ = "n_layer=12\nbatch_size=4\ngrad_accum=64\nsteps=9540"
CONF = "batch_size = 4\ngrad_accum = 64\nsteps = 9540\n"
TEMPLATE = ('STOP_AFTER = 4530\nEVAL_INTERVAL = 380\nDEADLINE_H = 11.0\n'
            'CKPT_SHA = "aa"\nBEST_SHA = "bb"\nprint("hi")\n')


def write_st(p: pathlib.Path, step: int, traj=TRAJ, tag=""):
    meta = {"step": str(step), "ferrite_train.trajectory": traj,
            "ferrite_train.dataset": "f4e2", "ferrite_train.loss_scaler": "x"}
    h = json.dumps({"__metadata__": meta}).encode()
    p.write_bytes(struct.pack("<Q", len(h)) + h + f"weights-{step}-{tag}".encode())


def write_log(p: pathlib.Path, upto: int, bad_at=None):
    rows = ["step,lr,train_loss,val_loss,grad_norm,tokens_per_s,elapsed_s,loss_scale",
            "0,2e-6,,9.85,,,8.4,65536"]
    for s in range(10, upto + 31, 10):
        loss = "nan" if s == bad_at else f"{1.6 - s * 1e-5:.5f}"
        val = f"{1.55 - s * 1e-5:.5f}" if s % 380 == 0 else ""
        rows.append(f"{s},5e-4,{loss},{val},0.18,15000,{s * 16.0},131072")
    p.write_text("\n".join(rows) + "\n")


def make_run(root: pathlib.Path, step: int):
    r = root / oc.RUN
    r.mkdir(parents=True, exist_ok=True)
    write_st(r / "ckpt.safetensors", step)
    write_st(r / "best.safetensors", step, tag="best")
    write_log(r / "log.csv", step)
    for n in ("samples.txt", "run.txt"):
        (r / n).write_text(n)
    (r / "config.conf").write_text(CONF)
    return r


class FakeOps:
    def __init__(self, root: pathlib.Path):
        self.root = str(root)
        self.t = 1_000_000.0
        self.kstatus = ["RUNNING"]
        self.kaggle_out_step = 4530
        self.kaggle_out_start_sha = None
        self.kaggle_out_bad_sha = False
        self.kaggle_out_nan = False
        self.spawned = []
        self.cancelled = []
        self.poll = []  # queue of (state, info); last repeats
        self.on_train_done = None
        self.datasets = []
        self.pushes = []
        self.push_ok = True
        self.ds_status = "ready"
        self.commits = 0
        self.tick_usd_per_s = 0.0000153
        self._tmp = root.parent / "tmp"
        self._tmp.mkdir(exist_ok=True)

    # clock / volume
    def now(self):
        return self.t

    def commit(self):
        self.commits += 1

    def reload(self):
        pass

    def tmpdir(self):
        return str(self._tmp)

    def expected_config(self):
        return CONF

    def run_main_template(self):
        return TEMPLATE

    # kaggle
    def kaggle_status(self, kernel):
        s = self.kstatus[0] if len(self.kstatus) == 1 else self.kstatus.pop(0)
        return f'{kernel} has status "KernelWorkerStatus.{s}"'

    def kaggle_output(self, kernel, dest):
        d = pathlib.Path(dest)
        rd = d / "run"
        rd.mkdir(parents=True)
        write_st(rd / "ckpt.safetensors", self.kaggle_out_step)
        write_st(rd / "best.safetensors", self.kaggle_out_step - 30, tag="best")
        write_log(rd / "log.csv", self.kaggle_out_step,
                  bad_at=self.kaggle_out_step - 100 if self.kaggle_out_nan else None)
        (rd / "samples.txt").write_text("s")
        (rd / "run.txt").write_text("r")
        (d / "train.log").write_text("train")
        start = self.kaggle_out_start_sha or oc.sha256(pathlib.Path(self.root) / oc.RUN /
                                                       "ckpt.safetensors")
        e_ck = oc.sha256(rd / "ckpt.safetensors")
        if self.kaggle_out_bad_sha:
            e_ck = "0" * 64
        (d / "sha256.log").write_text(
            f"ckpt.safetensors sha256 {start} expected {start}: OK\n"
            f"best.safetensors sha256 {'b' * 64} expected {'b' * 64}: OK\n"
            f"{e_ck}  ckpt.safetensors  (end of session)\n"
            f"{oc.sha256(rd / 'best.safetensors')}  best.safetensors  (end of session)\n")

    def kaggle_dataset_version(self, src, files, ds, msg):
        self.datasets.append((src, msg, oc.sha256(pathlib.Path(src) / "ckpt.safetensors")))
        return True, "Dataset version is being created"

    def kaggle_dataset_status(self, ds):
        return self.ds_status

    def kaggle_push_kernel(self, src):
        self.pushes.append(src)
        if self.push_ok:
            self.kstatus = ["QUEUED", "RUNNING"]
        return self.push_ok, "Kernel version 7 successfully pushed" if self.push_ok else "quota"

    # modal
    def spawn_train(self, conf, run, data, extra, gpu, timeout_s):
        self.spawned.append({"extra": extra, "gpu": gpu, "timeout_s": timeout_s})
        return f"fc-{len(self.spawned)}"

    def call_poll(self, call_id):
        s = self.poll[0] if len(self.poll) == 1 else self.poll.pop(0)
        if s[0] != "running" and self.on_train_done:
            self.on_train_done()
            self.on_train_done = None
        return s

    def call_cancel(self, call_id):
        self.cancelled.append(call_id)


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "vol"
    make_run(root, 2310)
    ops = FakeOps(root)
    c = oc.canonical(oc.Store(root))
    oc.Store(root).save(oc.initial_state(2310, c["ckpt_sha"], c["best_sha"], 3))
    return root, ops


def state(root):
    return oc.Store(root).load()


def events(root):
    p = root / oc.ORCH / "events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def finish_l40s(root, step):
    def f():
        r = root / oc.RUN
        write_st(r / "ckpt.safetensors", step)
        write_st(r / "best.safetensors", step - 40, tag="best")
        write_log(r / "log.csv", step)
    return f


# ---------------------------------------------------------------- plans
def test_l40s_plan_budget_and_rounding():
    p = oc.l40s_plan(4530, 0.0)
    assert p["stop_after"] % 80 == 0 and p["stop_after"] > 4530
    assert p["stop_after"] - 4530 <= oc.L40S_MAX_STEPS
    assert p["est_usd"] <= oc.BUDGET_USD - oc.RESERVE_USD
    assert oc.l40s_plan(4530, 12.0) is None            # budget gone
    assert oc.l40s_plan(9500, 0.0)["stop_after"] == 9540  # final step, not a multiple of 80


def test_kaggle_stop():
    assert oc.kaggle_stop(6000) % 120 == 0 and 6000 < oc.kaggle_stop(6000) <= 6000 + 2432
    assert oc.kaggle_stop(8000) == 9540


def test_patch_run_main():
    out = oc.patch_run_main(TEMPLATE, "c" * 64, "d" * 64, 9480)
    assert 'CKPT_SHA = "' + "c" * 64 in out and "STOP_AFTER = 9480" in out
    with pytest.raises(oc.Halt):
        oc.patch_run_main("nothing", "c", "d", 1)


def test_check_log_nan_halts(tmp_path):
    write_log(tmp_path / "l.csv", 4530, bad_at=4400)
    with pytest.raises(oc.Halt):
        oc.check_log((tmp_path / "l.csv").read_text(), 4530, 2310)


def test_no_state_no_action(tmp_path):
    root = tmp_path / "v"
    make_run(root, 2310)
    ops = FakeOps(root)
    assert oc.tick(ops) == {}
    assert not ops.spawned


# ---------------------------------------------------------------- full chain
def test_full_chain(env):
    root, ops = env
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE" and not ops.spawned
    ops.kstatus = ["COMPLETE"]
    ops.poll = [("running", None)]
    oc.tick(ops)
    st = state(root)
    # pulled, backed up, installed, launched in one tick
    assert (root / oc.RUN / "bak-2310" / "ckpt.safetensors").exists()
    assert oc.ckpt_info(root / oc.RUN / "ckpt.safetensors")["step"] == 4530
    assert st["phase"] == "TRAINING" and len(ops.spawned) == 1
    assert (root / oc.RUN / "bak-4530" / "ckpt.safetensors").exists()
    sp = ops.spawned[0]
    stop = int(sp["extra"][sp["extra"].index("--stop_after") + 1])
    assert sp["gpu"] == "L40S" and stop % 80 == 0 and stop == st["train"]["stop_after"]
    # still running, under budget
    ops.t += 600
    oc.tick(ops)
    assert state(root)["phase"] == "TRAINING" and not ops.cancelled
    # finished
    ops.t += 3 * 3600
    ops.poll = [("done", {"exit": 0})]
    ops.on_train_done = finish_l40s(root, stop)
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "WAIT_KAGGLE", st
    assert st["spend_usd"] > 0
    assert ops.datasets and ops.datasets[0][2] == oc.sha256(root / oc.RUN / "ckpt.safetensors")
    assert len(ops.pushes) == 1 and f"STOP_AFTER = {oc.kaggle_stop(stop)}" in ops.pushes[0]
    assert st["kaggle"]["start_step"] == stop and (root / oc.RUN / f"bak-{stop}").exists()
    # kaggle runs; the old COMPLETE status does not count
    oc.tick(ops)
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE"
    ops.kstatus = ["COMPLETE"]
    ops.kaggle_out_step = 9540
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "DONE" and st["current"]["step"] == 9540
    assert len(ops.spawned) == 1  # never two launches
    n = len(ops.pushes)
    oc.tick(ops)
    assert len(ops.pushes) == n and len(ops.spawned) == 1


def test_kaggle_error_halts(env):
    root, ops = env
    ops.kstatus = ["ERROR"]
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "HALTED" and "ERROR" in st["halt_reason"]
    assert not ops.spawned and not (root / oc.RUN / "bak-2310").exists()


def test_bad_download_sha_halts_nothing_written(env):
    root, ops = env
    before = oc.sha256(root / oc.RUN / "ckpt.safetensors")
    ops.kstatus = ["COMPLETE"]
    ops.kaggle_out_bad_sha = True
    oc.tick(ops)
    assert state(root)["phase"] == "HALTED"
    assert oc.sha256(root / oc.RUN / "ckpt.safetensors") == before and not ops.spawned


def test_wrong_start_sha_halts(env):
    root, ops = env
    ops.kstatus = ["COMPLETE"]
    ops.kaggle_out_start_sha = "e" * 64
    oc.tick(ops)
    assert state(root)["phase"] == "HALTED" and not ops.spawned


def test_nan_in_kaggle_log_halts(env):
    root, ops = env
    ops.kstatus = ["COMPLETE"]
    ops.kaggle_out_nan = True
    oc.tick(ops)
    assert state(root)["phase"] == "HALTED" and not ops.spawned


def test_already_installed_by_watcher_is_idempotent(env):
    root, ops = env
    # the watcher copies the Kaggle output in first
    tmp = root.parent / "w"
    ops.kaggle_output(oc.KERNEL, str(tmp))
    for n in ("ckpt.safetensors", "best.safetensors", "log.csv"):
        (root / oc.RUN / n).write_bytes((tmp / "run" / n).read_bytes())
    ops.kaggle_out_start_sha = state(root)["kaggle"]["expect_ckpt_sha"]
    ops.kstatus = ["COMPLETE"]
    ops.poll = [("running", None)]
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "TRAINING" and st["current"]["step"] == 4530
    assert any(e["kind"] == "pull_already_installed" for e in events(root))


def test_budget_guard_cancels(env):
    root, ops = env
    ops.kstatus = ["COMPLETE"]
    ops.poll = [("running", None)]
    oc.tick(ops)
    assert state(root)["phase"] == "TRAINING"
    ops.t += 6 * 3600  # 6 h x $2.149 > $12.60
    oc.tick(ops)
    assert ops.cancelled == ["fc-1"]
    st = state(root)
    assert st["phase"] == "VERIFY_MODAL"
    assert st["spend_usd"] <= oc.BUDGET_USD + 1e-9 or st["spend_usd"] < 13.0
    # progress was checkpointed before the cancel
    finish_l40s(root, 4530 + 80 * 30)()
    ops.t += 600
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "WAIT_KAGGLE" and st["current"]["step"] == 4530 + 2400
    # no budget left: the next Kaggle result goes straight to Kaggle again
    ops.kstatus = ["RUNNING"]
    oc.tick(ops)
    ops.kstatus = ["COMPLETE"]
    ops.kaggle_out_step = 9000
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "WAIT_KAGGLE" and len(ops.spawned) == 1 and len(ops.pushes) == 2


def test_guard_holds_on_spend_at_plan():
    """the plan never expects more than the cap, and the cancel line is before the cap."""
    p = oc.l40s_plan(4530, 0.0)
    assert p["est_usd"] + oc.TICK_S * oc.L40S_USD_PER_S < oc.BUDGET_USD
    assert p["timeout_s"] * oc.L40S_USD_PER_S <= oc.BUDGET_USD
    assert p["timeout_s"] > p["est_s"]
    q = oc.l40s_plan(4530, 5.0)
    assert 5.0 + q["timeout_s"] * oc.L40S_USD_PER_S <= oc.BUDGET_USD


def test_interrupted_launch_halts_not_relaunches(env):
    root, ops = env
    st = state(root)
    st["phase"] = "LAUNCHING"
    oc.Store(root).save(st)
    oc.tick(ops)
    assert state(root)["phase"] == "HALTED" and not ops.spawned


def test_spawn_failure_halts(env):
    root, ops = env
    ops.kstatus = ["COMPLETE"]

    def boom(*a):
        raise RuntimeError("no L40S")
    ops.spawn_train = boom
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "HALTED" and "spawn failed" in st["halt_reason"]


def test_no_progress_l40s_halts(env):
    root, ops = env
    ops.kstatus = ["COMPLETE"]
    ops.poll = [("failed", "image build error")]
    oc.tick(ops)  # launch
    ops.t += 600
    oc.tick(ops)  # ended, verify: still 4530
    st = state(root)
    assert st["phase"] == "HALTED" and "no progress" in st["halt_reason"]
    assert not ops.pushes


def test_pause_blocks_actions_but_not_guard(env):
    root, ops = env
    (root / oc.ORCH / "PAUSE").write_text("user")
    ops.kstatus = ["COMPLETE"]
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE" and not ops.spawned
    (root / oc.ORCH / "PAUSE").unlink()
    ops.poll = [("running", None)]
    oc.tick(ops)
    assert state(root)["phase"] == "TRAINING"
    (root / oc.ORCH / "PAUSE").write_text("user")
    ops.t += 6 * 3600
    oc.tick(ops)
    assert ops.cancelled == ["fc-1"]  # guard still enforced while paused


def test_stop_flag_halts(env):
    root, ops = env
    (root / oc.ORCH / "STOP").write_text("user")
    ops.kstatus = ["COMPLETE"]
    oc.tick(ops)
    assert state(root)["phase"] == "HALTED" and not ops.spawned


def test_push_failure_halts(env):
    root, ops = env
    st = state(root)
    st["phase"] = "PUSH_KAGGLE"
    oc.Store(root).save(st)
    ops.kstatus = ["COMPLETE"]
    ops.push_ok = False
    oc.tick(ops)
    assert state(root)["phase"] == "PUSHING_KERNEL" and len(ops.pushes) == 1
    ops.t += 600
    oc.tick(ops)
    assert state(root)["phase"] == "PUSHING_KERNEL" and len(ops.pushes) == 1  # no re-push
    ops.t += oc.PUSH_GRACE_S
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "HALTED" and "push failed" in st["halt_reason"]
    assert len(ops.pushes) == 1


def test_push_reported_failed_but_running_is_adopted(env):
    root, ops = env
    st = state(root)
    st["phase"] = "PUSH_KAGGLE"
    oc.Store(root).save(st)
    ops.kstatus = ["COMPLETE"]
    ops.push_ok = False
    oc.tick(ops)
    ops.kstatus = ["RUNNING"]
    ops.t += 600
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE" and len(ops.pushes) == 1


def test_dataset_not_ready_waits_then_pushes(env):
    root, ops = env
    st = state(root)
    st["phase"] = "PUSH_KAGGLE"
    oc.Store(root).save(st)
    ops.kstatus = ["COMPLETE"]
    ops.ds_status = "pending"
    oc.tick(ops)
    assert state(root)["phase"] == "PUSH_KAGGLE" and len(ops.datasets) == 1 and not ops.pushes
    ops.t += 600
    oc.tick(ops)
    assert len(ops.datasets) == 1  # not uploaded twice
    ops.ds_status = "ready"
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE" and len(ops.pushes) == 1


def test_interrupted_kernel_push_adopts_running(env):
    root, ops = env
    st = state(root)
    st["phase"] = "PUSHING_KERNEL"
    oc.Store(root).save(st)
    ops.kstatus = ["RUNNING"]
    oc.tick(ops)
    assert state(root)["phase"] == "WAIT_KAGGLE" and not ops.pushes


def test_transient_error_retries(env):
    root, ops = env

    def flaky(kernel):
        raise ConnectionError("dns")
    ops.kaggle_status = flaky
    oc.tick(ops)
    st = state(root)
    assert st["phase"] == "WAIT_KAGGLE" and st["errors"] == 1
