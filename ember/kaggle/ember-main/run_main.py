"""Ember 100M main run on Kaggle 2xT4: resume /kaggle/working/run from the checkpoint dataset.

Source: private dataset ember-main-src (git archive of branch ember-seg3, named .targz).
Checkpoint: private dataset ember-100m-main-ckpt (the run dir at the step it was published).
The trainer runs under a wall-clock deadline (DEADLINE_H after this script starts) as well as
--stop_after, so the session always ends with a finished checkpoint inside Kaggle's 12 h.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import time

STOP_AFTER = 4530
EVAL_INTERVAL = 380
DEADLINE_H = 11.0
CKPT_SHA = "3fb955ea5ba465b28865bf959c11cb49eb0d8ddb0f145f572763ed38a7d07009"
BEST_SHA = "c24f08feb429cccf98320843023bb7654cc900a91ae824b7afc650254beb64ea"
MON = r"""#!/bin/bash
# every 60 s: wall clock, last log row, trainer threads, its I/O counters, memory and pressure,
# checkpoint mtimes. Enough to tell page-cache misses (read_bytes growing) from CPU steal / throttling.
W=/kaggle/working
while true; do
  P=$(pgrep -f '^/tmp/ferrite/target/release/ferrite-train train' | head -1)
  {
    echo "=== $(date -u +%FT%TZ) pid=$P"
    tail -1 $W/run/log.csv 2>/dev/null
    cat /proc/loadavg
    grep -E '^(MemFree|MemAvailable|Buffers|Cached|Dirty|Writeback|Active\(file\)|Inactive\(file\)|Shmem|SwapTotal):' /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo
    for k in cpu io memory; do [ -r /proc/pressure/$k ] && echo "psi $k $(head -1 /proc/pressure/$k)"; done
    head -1 /proc/stat
    if [ -n "$P" ]; then
      tr '\n' ' ' < /proc/$P/io; echo
      grep -E '^(VmRSS|Threads|voluntary_ctxt_switches|nonvoluntary_ctxt_switches)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' '; echo
      for t in /proc/$P/task/*; do echo "$(basename $t) $(cut -d' ' -f3,14,15 $t/stat) $(cat $t/wchan 2>/dev/null)"; done | tr '\n' ';'; echo
    fi
    stat -c '%y %s %n' $W/run/ckpt.safetensors $W/run/best.safetensors $W/run/*.tmp 2>/dev/null
    df -m $W /tmp /dev/shm | tail -3 | tr -s ' ' | tr '\n' ';'; echo
  } >> $W/mon.log 2>&1
  sleep 60
done
"""
T0 = time.time()
W = "/kaggle/working"
B = "/tmp"
RUN = f"{W}/run"
RESULTS = []


def sh(cmd, log=None, timeout=5400):
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as x:
        out, code = f"{x.stdout or ''}{x.stderr or ''}\nTIMEOUT", 124
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    print(out[-20000:], flush=True)
    dt = time.time() - t
    print(f"[exit {code}, {dt:.0f}s]", flush=True)
    if log:
        with open(os.path.join(W, log), "a") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {code}, {dt:.0f}s]\n")
        RESULTS.append((log, code, dt))
    return code


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


sh("nvidia-smi; nvidia-smi --query-gpu=index,name,driver_version,memory.total,pci.bus_id --format=csv; "
   "nvidia-smi topo -m; nproc; lscpu | head -20; free -m; df -h /kaggle/working /tmp /kaggle/input /dev/shm; "
   "mount | grep -E 'kaggle|shm| / '; cat /proc/sys/vm/dirty_ratio /proc/sys/vm/dirty_background_ratio; "
   "command -v iostat pidstat || true; id", "env.log")
sh("cat $(find /kaggle/input -name COMMIT.txt | xargs grep -l ember-seg3)", "commit.log")
src = glob.glob("/kaggle/input/**/ferrite-src.targz", recursive=True)
print("source archive:", src, flush=True)
sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B}")

sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.101.0")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh("rustc --version && cargo --version", "toolchain.log")
code = sh(f"cd {B}/ferrite && CARGO_TERM_COLOR=never cargo build -p ferrite-train --release --locked "
          f"--features cuda --bin ferrite-train 2>&1 | tail -20", "build.log")
FT = f"{B}/ferrite/target/release/ferrite-train"

ck = [c for c in glob.glob("/kaggle/input/**/ckpt.safetensors", recursive=True)]
man = [m for m in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(m), "train_000000.bin"))]
print("checkpoint:", ck, "data:", man, flush=True)
ok = os.path.exists(FT) and len(ck) == 1 and len(man) == 1
if ok:
    os.makedirs(RUN, exist_ok=True)
    cd = os.path.dirname(ck[0])
    for f in os.listdir(cd):
        shutil.copy2(os.path.join(cd, f), os.path.join(RUN, f))
    got = sha(f"{RUN}/ckpt.safetensors")
    gotb = sha(f"{RUN}/best.safetensors")
    line = (f"ckpt.safetensors sha256 {got} expected {CKPT_SHA}: {'OK' if got == CKPT_SHA else 'MISMATCH'}\n"
            f"best.safetensors sha256 {gotb} expected {BEST_SHA}: {'OK' if gotb == BEST_SHA else 'MISMATCH'}")
    print(line, flush=True)
    with open(f"{W}/sha256.log", "w") as f:
        f.write(line + "\n")
    ok = got == CKPT_SHA and gotb == BEST_SHA
if ok:
    # segment 2 read the shards from /kaggle/input and lost ~12 s of every ~28 s step from ~2.5 h in
    # (hypothesis: the 1 GB checkpoints written every 30 steps push the shard pages out of the page
    # cache, and re-reads from /kaggle/input are slow). Put the shards in RAM (/dev/shm, tmpfs pages
    # are never evicted; no swap) if it has room, else on local disk.
    dsz = sum(os.path.getsize(os.path.join(os.path.dirname(man[0]), f))
              for f in os.listdir(os.path.dirname(man[0])))
    st = os.statvfs("/dev/shm")
    shm_free = st.f_bavail * st.f_frsize
    D = "/dev/shm/data" if shm_free > dsz + (2 << 30) else f"{B}/data"
    print(f"data {dsz} bytes, /dev/shm free {shm_free}: using {D}", flush=True)
    sh(f"echo 'data {dsz} bytes, /dev/shm free {shm_free}: using {D}'; rm -rf {D} && "
       f"cp -r {os.path.dirname(man[0])} {D} && du -sh {D} && free -m", "copy_data.log")
    with open(f"{B}/mon.sh", "w") as f:
        f.write(MON)
    sh(f"nohup bash {B}/mon.sh > /dev/null 2>&1 & echo started")
    sh(f"nohup vmstat -t 60 > {W}/vmstat.log 2>&1 & echo started")
    sh(f"(command -v iostat && nohup iostat -xmt 60 > {W}/iostat.log 2>&1 &) ; echo ok")
    left = int(DEADLINE_H * 3600 - (time.time() - T0))
    print(f"training: stop_after {STOP_AFTER}, deadline in {left}s", flush=True)
    # 7 s, not 60 s: a 60 s sample interval aliases with a ~28-30 s step (segment 2 showed long
    # runs of 0 % that were the sampling phase drifting through the idle part of each step)
    sh(f"nohup nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,temperature.gpu,"
       f"power.draw,clocks.sm,pstate,clocks_throttle_reasons.active "
       f"--format=csv -lms 7000 > {W}/smi.csv 2>&1 & echo started")
    cmd = (f"cd {B}/ferrite && timeout -s TERM {left} {FT} train --config ember/main/ember-100m.conf "
           f"--data {D} --out {RUN} --devices cuda:0,cuda:1 --ckpt_interval 30 "
           f"--eval_interval {EVAL_INTERVAL} --stop_after {STOP_AFTER} 2>&1 | tee -a {W}/train.log; "
           f"exit ${{PIPESTATUS[0]}}")
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    rc = subprocess.run(["bash", "-c", cmd]).returncode
    RESULTS.append(("train.log", rc, time.time() - t))
    sh("pkill -f 'nvidia-smi [-]-query' || true; pkill vmstat || true; pkill iostat || true; pkill -f 'mo[n].sh' || true")
    sh(f"tail -25 {RUN}/log.csv; tail -30 {RUN}/samples.txt; ls -la {RUN}", "result.log")
    if os.path.exists(f"{RUN}/ckpt.safetensors"):
        with open(f"{W}/sha256.log", "a") as f:
            for n in ("ckpt.safetensors", "best.safetensors"):
                f.write(f"{sha(f'{RUN}/{n}')}  {n}  (end of session)\n")

summary = "\n".join(f"{name:<20} exit {code:>4}  {dt:6.0f}s" for name, code, dt in RESULTS)
summary += f"\nTOTAL {time.time() - T0:.0f}s\n"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "SUMMARY.log"), "w") as f:
    f.write(summary)
