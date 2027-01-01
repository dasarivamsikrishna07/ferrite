"""Ember on Modal: build Ferrite with CUDA and train / benchmark on a Modal GPU.

The image is the CUDA 13.0 devel image (NVRTC, cuBLAS and the libcuda link stub; the driver's
libcuda.so.1 is provided by the Modal GPU host), a pinned Rust toolchain, and the Ferrite source
from a `git archive` of one commit -- never the working tree. `ferrite-train`, `bench_train_step`
and the CUDA test binaries are compiled while the image builds (on Modal's CPU builders), so GPU
time is spent only on running them.

Volumes:
    ember-data   token shards, one directory per dataset (e.g. /ember-smol-tok16k)
    ember-runs   one directory per run: ferrite-train's run dir (ckpt/best/log.csv/samples.txt)
                 plus config.conf and one train-<utc>.log per launch

Entry points (run from this directory or give the path; see docs/ember/modal.md):

    modal run ember/modal/app.py::check  --gpu T4
    modal run ember/modal/app.py::bench  --gpu A10G --cases "30m:16,100m:16,100m:8:1024"
    modal run ember/modal/app.py::train_run --config ember/pilot/pilot-30m.conf \
        --run-name pilot30m --gpu A10G --data ember-smol-tok16k --hours 1 [--extra "--steps 200"]
    modal run ember/modal/app.py::fetch_run --run-name pilot30m [--best]
    (Kaggle -> ember-data: ember/modal/pull_kaggle.py, needs the Modal Secret "kaggle")

Environment (local side):
    FERRITE_COMMIT      commit/branch to build (default: main); resolved to a full SHA
    FERRITE_REPO        Ferrite git repository (default: the repo holding this file)
    MODAL_BUDGET_USD    hard cap; a launch whose worst case (timeout x rate) would push the
                        ledger total past it is refused (default 25)
    EMBER_MODAL_LEDGER  CSV ledger of every launch (default ~/audit/modal/ledger.csv)

`train_run` resumes automatically: ferrite-train continues from <run>/ckpt.safetensors when it
exists (same trajectory settings and dataset fingerprint, checked by ferrite-train), so relaunching
the same --run-name after a timeout or preemption continues the run bit-identically.
"""

from __future__ import annotations

import csv
import datetime as _dt
import os
import pathlib
import subprocess
import sys
import time

import modal

# ---- prices (https://modal.com/pricing and `modal billing rates`: T4/L4/A10G read 2026-12-30,
# L40S/A100/A100-80GB/H100 read 2027-01-02 -- $1.99, $2.19, $2.69, $4.29 per hour) ----
GPU_USD_PER_S = {"T4": 0.000150, "L4": 0.000206, "A10G": 0.000275, "L40S": 0.000553,
                 "A100": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192}
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
CPU_CORES = 2.0  # requested per GPU container (billed as max(request, use))
MEM_MIB = 8192
# 100M fp16, bench_train_step on Modal 2026-12-30 (docs/ember/modal.md): A10G 26,278 tok/s at
# batch 16 = 82.4M tokens/$ with the CPU and memory above, T4 12,478 tok/s = 64.3M tokens/$.
# L4 could not be measured (no L4 container was scheduled in two tries of 16 and 7 minutes).
DEFAULT_GPU = "A10G"

CUDA_IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"
RUST_TOOLCHAIN = "1.101.0"  # what built and passed the CUDA suites on Kaggle (M8)
SRC = "/opt/ferrite"
FT = f"{SRC}/target/release/ferrite-train"
BENCH = f"{SRC}/target/release/examples/bench_train_step"
CUDA_TEST_CRATES = ["ferrite-cuda", "ferrite-core", "ferrite-nn", "ferrite-train"]

HERE = pathlib.Path(__file__).resolve().parent


def usd_per_s(gpu: str | None) -> float:
    g = GPU_USD_PER_S[gpu] if gpu else 0.0
    return g + CPU_CORES * CPU_USD_PER_CORE_S + MEM_MIB / 1024 * MEM_USD_PER_GIB_S


# ---- source archive (local side only) ----
def _source_archive() -> tuple[str, str]:
    repo = os.environ.get("FERRITE_REPO") or subprocess.check_output(
        ["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip()
    rev = os.environ.get("FERRITE_COMMIT", "main")
    sha = subprocess.check_output(["git", "-C", repo, "rev-parse", "--verify", f"{rev}^{{commit}}"],
                                  text=True).strip()
    cache = pathlib.Path.home() / ".cache" / "ember-modal"
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / f"ferrite-{sha}.tar"
    if not tar.exists():
        tmp = tar.with_suffix(".tmp")
        subprocess.check_call(["git", "-C", repo, "archive", "--format=tar", "-o", str(tmp), sha])
        tmp.replace(tar)
    return str(tar), sha


if modal.is_local():
    SRC_TAR, SRC_SHA = _source_archive()
else:
    SRC_TAR, SRC_SHA = "", os.environ.get("FERRITE_SHA", "")

_build_env = {"RUSTFLAGS": "-D warnings", "CARGO_TERM_COLOR": "never"}
image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "pkg-config")
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
        f"--default-toolchain {RUST_TOOLCHAIN}"
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin",
        **_build_env,
    })
)
if SRC_TAR:
    image = image.add_local_file(SRC_TAR, "/opt/ferrite-src.tar", copy=True)
image = image.run_commands(
    f"mkdir -p {SRC} && tar -xf /opt/ferrite-src.tar -C {SRC} && rm /opt/ferrite-src.tar",
    f"echo {SRC_SHA} > {SRC}/COMMIT",
    f"cd {SRC} && rustc --version && cargo build -p ferrite-train --release --locked "
    "--features cuda --bin ferrite-train --example bench_train_step",
    *[f"cd {SRC} && cargo test -p {c} --release --locked --features cuda --no-run"
      for c in CUDA_TEST_CRATES],
).env({"FERRITE_SHA": SRC_SHA})

app = modal.App("ember-ferrite", image=image)
data_vol = modal.Volume.from_name("ember-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("ember-runs", create_if_missing=True)
VOLS = {"/data": data_vol, "/runs": runs_vol}
GPU_KW = dict(gpu=DEFAULT_GPU, cpu=CPU_CORES, memory=MEM_MIB, volumes=VOLS)


def _sh(cmd: str, log: list[str], timeout: int | None = None) -> int:
    t = time.time()
    log.append(f"$ {cmd}")
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = f"{e.stdout or ''}{e.stderr or ''}\nTIMEOUT", 124
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
    log.append(out.rstrip())
    log.append(f"[exit {code}, {time.time() - t:.0f}s]")
    print("\n".join(log[-3:]), flush=True)
    return code


# ---- remote functions ----
@app.function(timeout=1200, **GPU_KW)
def build_check(full: bool = True) -> str:
    """nvidia-smi, toolchain, and the CUDA test suites (binaries prebuilt in the image)."""
    log: list[str] = []
    _sh(f"cat {SRC}/COMMIT; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,compute_cap,"
        "memory.total --format=csv; nproc; free -g; nvcc --version | tail -2; rustc --version", log)
    crates = CUDA_TEST_CRATES if full else CUDA_TEST_CRATES[:1]
    for c in crates:
        extra = " --test-threads=1" if c == "ferrite-cuda" else ""
        _sh(f"cd {SRC} && cargo test -p {c} --release --locked --features cuda --no-fail-fast "
            f"-- {extra} 2>&1 | grep -E '^(test result|test .*FAILED|failures:|error)' ", log,
            timeout=900)
    text = "\n".join(log)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = pathlib.Path("/runs/_checks")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"build_check-{stamp}.log").write_text(text)
    runs_vol.commit()
    return text


@app.function(timeout=1200, **GPU_KW)
def bench_suite(cases: list[str], precision: str = "fp16", steps: int = 10) -> list[str]:
    """`bench_train_step` for each "preset:batch[:ctx[:accum]]" case; returns the BENCH lines.

    accum defaults to the preset's; `steps` timed steps after 1 warmup step when accum > 8
    (each step is then already long), otherwise after bench_train_step's default 3."""
    out: list[str] = []
    log: list[str] = []
    _sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader", log)
    out.append("GPU " + log[1])
    for case in cases:
        preset, _, rest = case.partition(":")
        batch, _, rest = rest.partition(":")
        ctx, _, accum = rest.partition(":")
        b = (f" --batch {batch}" if batch else "") + (f" --ctx {ctx}" if ctx else "")
        if accum:
            b += f" --accum {accum}" + (" --warmup 1" if int(accum) > 8 else "")
        _sh(f"set -o pipefail; {BENCH} --preset {preset} --device cuda --precision {precision}"
            f" --steps {steps}{b} 2>&1 | tail -3", log, timeout=600)
        bench = [line for line in log[-2].splitlines() if line.startswith("BENCH")]
        out.append(bench[0] if bench else f"FAILED {case}: {log[-2][-500:]}")
    return out


@app.function(timeout=3600, retries=modal.Retries(max_retries=1), **GPU_KW)
def train(config_text: str, run_name: str, data: str, extra: list[str]) -> dict:
    """Train (or resume) /runs/<run_name> on /data/<data>; commits the volume every 5 min."""
    import resource
    import shutil
    import threading

    run = pathlib.Path("/runs") / run_name
    run.mkdir(parents=True, exist_ok=True)
    conf = run / "config.conf"
    if conf.exists() and conf.read_text() != config_text:
        raise ValueError(f"{conf} differs from the config given: use a new run name")
    conf.write_text(config_text)
    # shards on local disk: the sampler reads random windows
    local = pathlib.Path("/tmp/data") / data
    t = time.time()
    shutil.copytree(pathlib.Path("/data") / data, local, dirs_exist_ok=True)
    print(f"copied /data/{data} to local disk in {time.time() - t:.1f}s", flush=True)

    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            try:
                runs_vol.commit()
            except Exception as e:  # keep training; the final commit is checked
                print(f"volume commit failed: {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    logf = run / f"train-{stamp}.log"
    cmd = [FT, "train", "--config", str(conf), "--data", str(local), "--out", str(run), *extra]
    t = time.time()
    with open(logf, "w") as f:
        f.write(f"# commit {SRC_SHA}\n# {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line, end="", flush=True)
        code = p.wait()
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        f.write(f"# exit {code}, wall {time.time() - t:.1f}s, peak RSS {rss:.0f} MiB\n")
    stop.set()
    runs_vol.commit()
    csvp = run / "log.csv"
    rows = csvp.read_text().splitlines() if csvp.exists() else []
    return {"exit": code, "wall_s": time.time() - t, "peak_rss_mib": round(rss), "log": logf.name,
            "log_csv_head": rows[:1], "log_csv_tail": rows[-5:],
            "val_rows": [r for r in rows[1:] if r.split(",")[3:4] not in ([""], [])][-5:]}


# ---- local side: budget guard + ledger ----
def _ledger_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER",
                                       pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))


def _ledger_total() -> float:
    p = _ledger_path()
    if not p.exists():
        return 0.0
    with open(p, newline="") as f:
        return sum(float(r["estimated_usd"] or 0) for r in csv.DictReader(f))


def _guard(gpu: str | None, timeout_s: int):
    budget = float(os.environ.get("MODAL_BUDGET_USD", "25"))
    worst = timeout_s * usd_per_s(gpu)
    spent = _ledger_total()
    if spent + worst > budget:
        sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} ({gpu}, {timeout_s}s) "
                 f"> MODAL_BUDGET_USD ${budget:.2f}")
    print(f"budget: ledger ${spent:.2f}, this launch at most ${worst:.2f} ({gpu or 'cpu'} "
          f"{timeout_s}s at ${usd_per_s(gpu) * 3600:.3f}/h), cap ${budget:.2f}", flush=True)


def _record(fn: str, gpu: str | None, seconds: float, note: str):
    p = _ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "app", "gpu", "seconds", "estimated_usd", "note"])
        w.writerow([_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                    f"ember-ferrite/{fn}", gpu or "cpu", f"{seconds:.0f}",
                    f"{seconds * usd_per_s(gpu):.4f}", note])


def _timed(fn, gpu, timeout_s, note, call):
    _guard(gpu, timeout_s)
    t = time.time()
    try:
        return call()
    finally:
        # wall time of the call, which includes queueing and container start (billed from start)
        _record(fn, gpu, time.time() - t, f"{note} commit={SRC_SHA[:7]}")


def _gpu(gpu: str) -> str:
    if gpu not in GPU_USD_PER_S:
        sys.exit(f"gpu must be one of {sorted(GPU_USD_PER_S)}")
    return gpu


@app.local_entrypoint()
def check(gpu: str = DEFAULT_GPU, quick: bool = False):
    f = build_check.with_options(gpu=_gpu(gpu))
    print(_timed("build_check", gpu, 1200, f"quick={quick}", lambda: f.remote(full=not quick)))


@app.local_entrypoint()
def bench(gpu: str = DEFAULT_GPU, cases: str = "30m:16,100m:8", precision: str = "fp16",
          steps: int = 10):
    f = bench_suite.with_options(gpu=_gpu(gpu))
    lines = _timed("bench_suite", gpu, 1200, f"{cases} {precision}",
                   lambda: f.remote(cases.split(","), precision, steps))
    for line in lines:
        print(line)
        if line.startswith("BENCH"):
            kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
            tps = float(kv["tokens_per_s"])
            gpu_only = tps / GPU_USD_PER_S[gpu]
            all_in = tps / usd_per_s(gpu)
            print(f"  -> {kv['preset']} b{kv['batch']} ctx{kv['ctx']}: {tps:,.0f} tok/s, "
                  f"{gpu_only / 1e6:.1f}M tok/$ (GPU price), {all_in / 1e6:.1f}M tok/$ "
                  f"(GPU+{CPU_CORES:g} cores+{MEM_MIB // 1024} GiB)")


@app.local_entrypoint()
def train_run(config: str, run_name: str, gpu: str = DEFAULT_GPU,
              data: str = "ember-smol-tok16k", hours: float = 1.0, extra: str = "",
              spawn: bool = False):
    """--spawn (use with `modal run --detach`): start the call and return at once, so a dropped
    local connection cannot cancel it. The ledger then gets a zero-second row; reconcile the cost
    with `modal billing report` and follow the run with `modal app logs` / fetch_run."""
    timeout_s = int(hours * 3600)
    if not 60 <= timeout_s <= 24 * 3600:
        sys.exit("--hours must be between 1/60 and 24")
    text = pathlib.Path(config).read_text()
    f = train.with_options(gpu=_gpu(gpu), timeout=timeout_s)
    if spawn:
        _guard(gpu, timeout_s * 2)
        call = f.spawn(text, run_name, data, extra.split())
        _record("train", gpu, 0, f"SPAWNED call={call.object_id} run={run_name} {extra} "
                f"timeout={timeout_s}s (cost not measured here: reconcile) commit={SRC_SHA[:7]}")
        print(f"spawned {call.object_id}; follow with `modal app logs` or fetch_run")
        return
    r = _timed("train", gpu, timeout_s * 2,  # x2: one retry on preemption/failure
               f"run={run_name} {extra}".strip(),
               lambda: f.remote(text, run_name, data, extra.split()))
    for k, v in r.items():
        print(f"{k}: {v}")


@app.local_entrypoint()
def fetch_run(run_name: str, out: str = "", best: bool = False, ckpt: bool = False):
    """Copy a run's logs (and optionally best/ckpt weights) from ember-runs; no container."""
    dest = pathlib.Path(out or f"runs/{run_name}")
    dest.mkdir(parents=True, exist_ok=True)
    skip = set() if ckpt else {"ckpt.safetensors"}
    if not best:
        skip.add("best.safetensors")
    for e in runs_vol.listdir(run_name):
        name = pathlib.PurePosixPath(e.path).name
        if name in skip or name.endswith(".tmp"):
            continue
        with open(dest / name, "wb") as fh:
            for chunk in runs_vol.read_file(e.path):
                fh.write(chunk)
        print(f"{e.path} -> {dest / name}")
