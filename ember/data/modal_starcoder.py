"""Build the Ember starcoderdata corpus on a Modal CPU container and publish it to Kaggle.

Runs docs/ember/pipeline/starcoder/run_ember_databig.py (the same script as the Kaggle kernel)
with a ferrite-train built into the image (CPU build, no CUDA):

    modal run --detach ember/data/modal_starcoder.py::build     # -> volume ember-data
    modal run ember/data/modal_starcoder.py::publish            # -> private Kaggle dataset

`build` needs the Modal Secret "hf" (HF_TOKEN, read only in the container and never printed);
`publish` needs "kaggle" (KAGGLE_API_TOKEN, KAGGLE_USERNAME). Outputs on volume ember-data:
    /ember-starcoder-py-tok16k        ferrite dataset dir (manifest, tokenizer, u16 shards, stats)
    /ember-starcoder-py-tok16k-logs   prep.log, tokenize.log, inspect.log, ...

Environment (local side): FERRITE_COMMIT (default main), MODAL_DATA_BUDGET_USD (default 3; a
launch whose worst case, timeout x rate, would push this script's ledger rows past it is refused),
EMBER_MODAL_LEDGER (default ~/audit/modal/ledger.csv).
"""

from __future__ import annotations

import csv
import datetime as _dt
import os
import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
PIPE = REPO_ROOT / "docs" / "ember" / "pipeline" / "starcoder"
RUST_TOOLCHAIN = "1.101.0"
SRC = "/opt/ferrite"
FT = f"{SRC}/target/release/ferrite-train"
# modal.com/pricing, 2026-12-30 (same rates as ember/modal/app.py)
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
BUILD_CPU, BUILD_MEM_MIB, BUILD_TIMEOUT = 8.0, 32768, 3 * 3600
PUB_CPU, PUB_MEM_MIB, PUB_TIMEOUT = 2.0, 4096, 2 * 3600
SMOL = ("bigcode/the-stack-smol", "4a6938ce94446f324c6629e7de00ac591710044b", "data/python/data.json",
        "9c40af895077d72688e050ef9dac823f729fd7c3bc6240d615e6d88e24054d12")
DS_NAME = "ember-starcoder-py-tok16k"
KAGGLE_ID = f"vamsikrishna00007/{DS_NAME}"


def rate(cpu: float, mem_mib: int) -> float:
    return cpu * CPU_USD_PER_CORE_S + mem_mib / 1024 * MEM_USD_PER_GIB_S


def _source_archive() -> tuple[str, str]:
    rev = os.environ.get("FERRITE_COMMIT", "main")
    sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{rev}^{{commit}}"],
                                  text=True).strip()
    cache = pathlib.Path.home() / ".cache" / "ember-modal"
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / f"ferrite-{sha}.tar"
    if not tar.exists():
        tmp = tar.with_suffix(".tmp")
        subprocess.check_call(["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(tmp), sha])
        tmp.replace(tar)
    return str(tar), sha


if modal.is_local():
    SRC_TAR, SRC_SHA = _source_archive()
else:
    SRC_TAR, SRC_SHA = "", os.environ.get("FERRITE_SHA", "")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "pkg-config")
    .pip_install("pyarrow==23.0.1", "numpy==2.1.3", "kaggle")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
                  f"--default-toolchain {RUST_TOOLCHAIN}")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_TERM_COLOR": "never"})
)
if SRC_TAR:
    image = image.add_local_file(SRC_TAR, "/opt/ferrite-src.tar", copy=True)
image = image.run_commands(
    f"mkdir -p {SRC} && tar -xf /opt/ferrite-src.tar -C {SRC} && rm /opt/ferrite-src.tar",
    f"echo {SRC_SHA} > {SRC}/COMMIT",
    # .cargo/config.toml asks for target-cpu=native; the image builder's CPU is not the runner's
    # (the first run died with SIGILL), so build for baseline x86-64-v2 instead
    f"cd {SRC} && rustc --version && RUSTFLAGS='-C target-cpu=x86-64-v2' "
    "cargo build -p ferrite-train --release --locked --bin ferrite-train",
).env({"FERRITE_SHA": SRC_SHA})
if modal.is_local():
    image = (image.add_local_file(str(PIPE / "run_ember_databig.py"), "/opt/pipe/run_ember_databig.py")
             .add_local_file(str(PIPE / "starcoderdata_python_files.json"), "/opt/pipe/files.json"))

app = modal.App("ember-data-starcoder", image=image)
data_vol = modal.Volume.from_name("ember-data", create_if_missing=True)


def _ledger(name: str, secs: float, usd: float, note: str) -> None:
    path = pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER", pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "app", "gpu", "seconds", "estimated_usd", "note"])
        w.writerow([_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), name, "cpu",
                    round(secs), f"{usd:.4f}", note])


def _budget_ok(worst: float) -> None:
    path = pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER", pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))
    spent = 0.0
    if path.exists():
        for row in csv.DictReader(open(path)):
            if row["app"].startswith("ember-data-starcoder"):
                spent += float(row["estimated_usd"] or 0)
    cap = float(os.environ.get("MODAL_DATA_BUDGET_USD", "3"))
    if spent + worst > cap:
        raise SystemExit(f"refused: data spend so far ${spent:.4f} + worst case ${worst:.4f} > cap ${cap}")
    print(f"budget: spent ${spent:.4f}, this launch worst case ${worst:.4f}, cap ${cap}", flush=True)


def _download(url: str, dest: str, token: str, sha: str) -> None:
    import hashlib
    import urllib.request
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(8 << 20):
            f.write(chunk)
            h.update(chunk)
    if h.hexdigest() != sha:
        raise SystemExit(f"sha256 mismatch for {os.path.basename(dest)}: {h.hexdigest()}")
    print(f"{os.path.basename(dest)}: sha256 {sha} OK", flush=True)


@app.function(cpu=BUILD_CPU, memory=BUILD_MEM_MIB, timeout=BUILD_TIMEOUT, volumes={"/data": data_vol},
              secrets=[modal.Secret.from_name("hf")])
def build_remote() -> str:
    out, logs = f"/data/{DS_NAME}", f"/data/{DS_NAME}-logs"
    subprocess.run(["bash", "-lc", f"rm -rf {out} {logs}; mkdir -p {out} {logs} /tmp/work /tmp/scratch /tmp/bg; "
                    "nproc; free -g; df -h /tmp | tail -1; cat /opt/ferrite/COMMIT"], check=True)
    import shutil
    if subprocess.run([FT, "--help"], capture_output=True).returncode not in (0, 1, 2):
        raise SystemExit("ferrite-train does not run on this CPU")
    free = shutil.disk_usage("/tmp").free
    print(f"/tmp free: {free / 1e9:.1f} GB", flush=True)
    if free < 40e9:
        raise SystemExit("need >= 40 GB of scratch on /tmp")
    token = os.environ["HF_TOKEN"]
    r, rev, path, sha = SMOL
    _download(f"https://huggingface.co/datasets/{r}/resolve/{rev}/{path}", "/tmp/bg/data.json", token, sha)
    tok = "/data/ember-smol-tok16k/tokenizer.json"
    env = dict(os.environ, EMBER_WORK="/tmp/work", EMBER_TMP="/tmp/scratch", EMBER_OUT=out, EMBER_LOGS=logs,
               EMBER_FT=FT, EMBER_TOKENIZER=tok, EMBER_BG="/tmp/bg/data.json", EMBER_PROCS=str(int(BUILD_CPU)),
               EMBER_FILES="/opt/pipe/files.json")
    os.environ.pop("HF_TOKEN", None)
    t = time.time()
    p = subprocess.run(["python", "-I", "/opt/pipe/run_ember_databig.py"], env=env)
    del env
    data_vol.commit()
    return f"pipeline exit {p.returncode} in {time.time() - t:.0f}s"


@app.function(cpu=PUB_CPU, memory=PUB_MEM_MIB, timeout=PUB_TIMEOUT, volumes={"/data": data_vol},
              secrets=[modal.Secret.from_name("kaggle")])
def publish_remote(notes: str) -> str:
    import json
    d = f"/data/{DS_NAME}"
    src = json.load(open(f"{d}/source_files.json"))
    meta = {"title": DS_NAME, "id": KAGGLE_ID, "licenses": [{"name": "other"}],
            "subtitle": "Ember: starcoderdata python, ember-code-16k u16 ferrite shards",
            "description": notes + "\n\n" + "\n".join(f"- {f['name']} sha256 {f['sha256']}" for f in src["files"])}
    json.dump(meta, open(f"{d}/dataset-metadata.json", "w"), indent=1)
    p = subprocess.run(["bash", "-lc", f"kaggle datasets create -p {d} -r skip 2>&1 | tail -5; "
                        f"sleep 60; kaggle datasets status {KAGGLE_ID} 2>&1 | tail -2"],
                       capture_output=True, text=True)
    data_vol.commit()
    return p.stdout[-3000:]


@app.local_entrypoint()
def build():
    worst = BUILD_TIMEOUT * rate(BUILD_CPU, BUILD_MEM_MIB)
    _budget_ok(worst)
    t = time.time()
    try:
        print(build_remote.remote(), flush=True)
    finally:
        secs = time.time() - t
        _ledger("ember-data-starcoder/build", secs, secs * rate(BUILD_CPU, BUILD_MEM_MIB),
                f"cpu={BUILD_CPU} mem={BUILD_MEM_MIB} commit={SRC_SHA[:7]} (wall time incl. queue)")


@app.local_entrypoint()
def publish(notes: str = ""):
    worst = PUB_TIMEOUT * rate(PUB_CPU, PUB_MEM_MIB)
    _budget_ok(worst)
    t = time.time()
    try:
        print(publish_remote.remote(notes), flush=True)
    finally:
        secs = time.time() - t
        _ledger("ember-data-starcoder/publish", secs, secs * rate(PUB_CPU, PUB_MEM_MIB),
                f"cpu={PUB_CPU} mem={PUB_MEM_MIB} -> {KAGGLE_ID}")
