"""Ferrite M6 on a Kaggle CPU session: build the benchmarks workspace (Ferrite, Candle, Burn) and
run benchmarks/run_all.py, which also runs PyTorch, all in this one session on the same machine.
Source comes from a private dataset (tracked files of the working tree plus the uncommitted
benchmarks/ directory). Logs and results go to /kaggle/working; the build tree stays in /tmp."""
import glob
import os
import shutil
import subprocess
import time

T0 = time.time()
W = "/kaggle/working"
B = "/tmp"
RUN_ID = "2026-12-25-kaggle-cpu"
FRAMEWORKS = "ferrite,candle,burn-flex,burn-ndarray,pytorch,pytorch-sdpa"


def sh(cmd, log=None, timeout=5400, env=None):
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout, env=env)
    out = p.stdout + p.stderr
    print(out[-15000:], flush=True)
    print(f"[exit {p.returncode}, {time.time() - t:.0f}s]", flush=True)
    if log:
        with open(os.path.join(W, log), "w") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {p.returncode}, {time.time() - t:.0f}s]\n")
    return p.returncode


sh("lscpu; nproc; free -g; cat /etc/os-release | head -2; uname -r; python -V; "
   "python -c 'import torch; print(torch.__version__); print(torch.__config__.parallel_info())'; "
   "nvidia-smi -L || echo 'no nvidia-smi'", "env.log")

src = glob.glob("/kaggle/input/**/ferrite-src.tar.gz", recursive=True)
print("source archive:", src, flush=True)
commit = "unknown"
c = glob.glob("/kaggle/input/**/COMMIT.txt", recursive=True)
if c:
    commit = open(c[0]).read().strip()
print("commit:", commit, flush=True)
if src:
    sh(f"rm -rf {B}/ferrite && mkdir -p {B}/ferrite && tar -xzf {src[0]} -C {B}/ferrite")
else:  # Kaggle may have unpacked the archive
    d = glob.glob("/kaggle/input/**/benchmarks/Cargo.toml", recursive=True)
    print("unpacked:", d, flush=True)
    sh(f"rm -rf {B}/ferrite && cp -r {os.path.dirname(os.path.dirname(d[0]))} {B}/ferrite")

sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("rustc --version && cargo --version")

if sh("python -c 'import torch, numpy'") != 0:
    sh("pip install --no-input torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu", "pip.log")

BENCH = f"{B}/ferrite/benchmarks"
env = dict(os.environ, RUSTFLAGS="-C target-cpu=native")
lock = "--locked" if os.path.exists(f"{BENCH}/Cargo.lock") else ""
code = sh(f"cd {BENCH} && cargo build --release {lock} 2>&1", "cargo_build.log", env=env)
if os.path.exists(f"{BENCH}/Cargo.lock"):
    shutil.copy(f"{BENCH}/Cargo.lock", f"{W}/Cargo.lock")
if code == 0:
    sh(f"cd {BENCH} && python run_all.py --run-id {RUN_ID} --skip-build --out-root {W}/results "
       f"--inputs-dir {B}/m6-inputs --commit '{commit}' --frameworks {FRAMEWORKS} 2>&1", "run_all.log", env=env)
print(f"\nTOTAL {time.time() - T0:.0f}s; build exit {code}", flush=True)
