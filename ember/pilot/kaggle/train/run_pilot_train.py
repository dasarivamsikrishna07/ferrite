"""Ember pilot, session 1 (Kaggle T4): train the 30M shape in fp16 on ember-smol-tokens.

Source: private dataset ember-pilot-src (`git archive` of branch ember-pilot, plus eval/ from
branch ember-eval; the eval part is unused here). Data: private dataset ember-smol-tokens.
Builds ferrite-train with the `cuda` feature, verifies the data, trains with
ember/pilot/pilot-30m.conf and writes the run directory (log.csv, samples.txt, best.safetensors,
ckpt.safetensors) to /kaggle/working/run. Every step's output also goes to
/kaggle/working/<step>.log; SUMMARY.log lists exit codes and times.
"""
import glob
import os
import shutil
import subprocess
import time

T0 = time.time()
W = "/kaggle/working"
B = "/tmp"
RESULTS = []
# hard cap on the training command so the whole session stays inside the GPU budget
TRAIN_TIMEOUT = int(2.4 * 3600)


def sh(cmd, log=None, timeout=5400, env=None):
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    e = dict(os.environ)
    e.update(env or {})
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout, env=e)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as x:
        out, code = f"{x.stdout or ''}{x.stderr or ''}\nTIMEOUT", 124
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    print(out[-30000:], flush=True)
    dt = time.time() - t
    print(f"[exit {code}, {dt:.0f}s]", flush=True)
    if log:
        with open(os.path.join(W, log), "a") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {code}, {dt:.0f}s]\n")
        RESULTS.append((log, code, dt))
    return code


gpu = shutil.which("nvidia-smi") is not None and sh("nvidia-smi -L") == 0
sh("nvidia-smi; nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv; "
   "nproc; free -g; grep 'model name' /proc/cpuinfo | head -1", "env.log")

# the archives are named *.targz so Kaggle does not unpack them; fall back to an unpacked tree
src = glob.glob("/kaggle/input/**/ferrite-src.targz", recursive=True)
print("source archive:", src, flush=True)
sh("grep -l 'branch ember-pilot' $(find /kaggle/input -name COMMIT.txt) | xargs cat", "commit.log")
if src:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B}")
else:
    d = glob.glob("/kaggle/input/**/ember/pilot/pilot-30m.conf", recursive=True)
    print("unpacked:", d, flush=True)
    sh(f"rm -rf {B}/ferrite && cp -r {os.path.dirname(os.path.dirname(os.path.dirname(d[0])))} {B}/ferrite")

sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable -c rustfmt")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("rustc --version && cargo --version", "toolchain.log")

F = f"cd {B}/ferrite && "
CI = {"RUSTFLAGS": "-D warnings", "CARGO_TERM_COLOR": "never"}
sh(F + "cargo build -p ferrite-train --release --locked --features cuda --bin ferrite-train 2>&1",
   "build_train.log", env=CI)
FT = f"{B}/ferrite/target/release/ferrite-train"

man = [m for m in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(m), "train_000000.bin"))]
print("ember dataset:", man, flush=True)
D = os.path.dirname(man[0])
RUN = f"{W}/run"
CONF = f"{B}/ferrite/ember/pilot/pilot-30m.conf"
sh(f"{FT} inspect {D} 2>&1 | head -20; cat {CONF}", "inspect.log")

if gpu:
    # GPU memory/clock samples every 60 s while training (stopped after the run)
    mon = subprocess.Popen(["bash", "-c",
                            "nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,"
                            "memory.used,utilization.gpu --format=csv -l 60 > /kaggle/working/gpu_monitor.csv"])
    t = time.time()
    code = sh(f"set -o pipefail; {FT} train --config {CONF} --data {D} --out {RUN} 2>&1",
              "train.log", timeout=TRAIN_TIMEOUT)
    print(f"training wall time {time.time() - t:.0f}s", flush=True)
    with open(os.path.join(W, "train_wall.log"), "w") as f:
        f.write(f"train command wall time {time.time() - t:.1f} s, exit {code}\n")
    mon.terminate()
    sh(f"ls -la {RUN}; sha256sum {RUN}/best.safetensors; cat {RUN}/log.csv | head -3; "
       f"awk -F, 'NR>1 && $4!=\"\"' {RUN}/log.csv", "run_files.log")
    sh(f"cat {RUN}/samples.txt", "samples.log")
    sh("nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv")

summary = "\n".join(f"{name:<24} exit {code:>4}  {dt:6.0f}s" for name, code, dt in RESULTS)
summary += f"\nGPU attached: {gpu}\nTOTAL {time.time() - T0:.0f}s\n"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "SUMMARY.log"), "w") as f:
    f.write(summary)
