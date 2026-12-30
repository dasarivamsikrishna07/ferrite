"""Pull a (private) Kaggle dataset of Ember token shards into the `ember-data` Modal Volume.

CPU only: the transfer runs Kaggle -> Modal inside Modal, so nothing goes through the laptop.
It is a separate app from app.py so that app.py runs without the Kaggle secret existing.

One-time setup (the token is read from your shell, not written anywhere):

    modal secret create kaggle KAGGLE_API_TOKEN="$KAGGLE_API_TOKEN"
    # or, with a legacy kaggle.json key:
    modal secret create kaggle KAGGLE_USERNAME="$KAGGLE_USERNAME" KAGGLE_KEY="$KAGGLE_KEY"

Then:

    modal run ember/modal/pull_kaggle.py --dataset vamsikrishna00007/ember-starcoder-py-tok16k \
        --dest ember-starcoder-py-tok16k

The shards land in /data/<dest> (the directory holding manifest.json), which `train_run --data
<dest>` in app.py reads. Status: designed and syntax-checked, not run yet (2026-12-30).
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

CPU_CORES, MEM_MIB = 2.0, 4096
USD_PER_S = CPU_CORES * 0.0000131 + MEM_MIB / 1024 * 0.00000222  # modal.com/pricing, 2026-12-30

app = modal.App("ember-data-pull",
                image=modal.Image.debian_slim(python_version="3.12").pip_install("kaggle"))
data_vol = modal.Volume.from_name("ember-data", create_if_missing=True)


@app.function(timeout=3 * 3600, cpu=CPU_CORES, memory=MEM_MIB, volumes={"/data": data_vol},
              secrets=[modal.Secret.from_name("kaggle")])
def pull(dataset: str, dest: str) -> str:
    target = pathlib.Path("/data") / dest
    if (target / "manifest.json").exists():
        return f"/data/{dest} already has manifest.json; remove it first to pull again"
    # download to the container's disk, then copy the shard directory into the volume
    tmp = pathlib.Path("/tmp/pull")
    tmp.mkdir(parents=True, exist_ok=True)
    t = time.time()
    subprocess.check_call(["kaggle", "datasets", "download", "-d", dataset, "-p", str(tmp),
                           "--unzip"])
    man = sorted(tmp.rglob("manifest.json"))
    if not man:
        raise RuntimeError(f"no manifest.json in {dataset}")
    src = man[0].parent
    import shutil
    partial = pathlib.Path("/data") / f".{dest}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(src, partial)
    partial.rename(target)
    data_vol.commit()
    files = sorted(p.name for p in target.iterdir())
    size = sum(p.stat().st_size for p in target.iterdir())
    return (f"/data/{dest}: {len(files)} files, {size / 1e9:.2f} GB in {time.time() - t:.0f}s: "
            f"{files[:10]}")


@app.local_entrypoint()
def main(dataset: str, dest: str, hours: float = 3.0):
    budget = float(os.environ.get("MODAL_BUDGET_USD", "25"))
    ledger = pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER",
                                         pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))
    spent = 0.0
    if ledger.exists():
        with open(ledger, newline="") as f:
            spent = sum(float(r["estimated_usd"] or 0) for r in csv.DictReader(f))
    worst = hours * 3600 * USD_PER_S
    if spent + worst > budget:
        sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} > ${budget:.2f}")
    t = time.time()
    try:
        print(pull.remote(dataset, dest))
    finally:
        s = time.time() - t
        new = not ledger.exists()
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "app", "gpu", "seconds", "estimated_usd", "note"])
            w.writerow([_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                        "ember-data-pull/pull", "cpu", f"{s:.0f}", f"{s * USD_PER_S:.4f}",
                        f"{dataset} -> {dest}"])
