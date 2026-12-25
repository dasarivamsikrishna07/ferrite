"""Ember eval harness, follow-up reference runs on a Kaggle CPU session (no GPU quota used).

The first T4 run measured bigcode/tiny_starcoder_py at 0.6% greedy pass@1 on HumanEval with the
verbatim prompt: the model emits end-of-text straight after the prompt's trailing newline.
bigcode-evaluation-harness (which produced the model card's 7.84%) strips the prompt, so this run
scores tiny_starcoder_py and codegen-350M-mono greedy on `humaneval-stripped` (same problems, prompt
.strip(), program = stripped prompt + completion), plus the canonical sanity check on that variant.
"""
import glob
import json
import os
import subprocess
import time

T0 = time.time()
PINS = ("--humaneval-revision 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 "
        "--mbpp-revision 4bb6404fdc6cacfda99d4ac4205087b89d32030c")
W = "/kaggle/working"
OUT = f"{W}/out"
B = "/tmp"
RESULTS = []


def sh(cmd, log=None, timeout=4 * 3600):
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = f"TIMEOUT after {timeout}s\n{e.stdout or ''}{e.stderr or ''}", -1
    print(out[-20000:], flush=True)
    print(f"[exit {code}, {time.time() - t:.0f}s]", flush=True)
    if log:
        with open(os.path.join(W, log), "w") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {code}, {time.time() - t:.0f}s]\n")
        RESULTS.append((log, code, round(time.time() - t)))
    return code


os.makedirs(f"{OUT}/results", exist_ok=True)
sh("nproc; free -g; grep 'model name' /proc/cpuinfo | head -1", "env.log")
src = glob.glob("/kaggle/input/**/ferrite-src.tar.gz", recursive=True)
if src:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B}")
else:
    d = glob.glob("/kaggle/input/**/ferrite/Cargo.toml", recursive=True)
    sh(f"rm -rf {B}/ferrite && cp -r {os.path.dirname(d[0])} {B}/ferrite")
os.environ["EMBER_EVAL_COMMIT"] = open(glob.glob("/kaggle/input/**/COMMIT.txt", recursive=True)[0]).read().split()[0]
E = f"{B}/ferrite/eval"
PY = f"cd {E} && EMBER_EVAL_SANDBOX=1 python -m ember_eval"
DATA = f"{OUT}/data"
MAN = f"{DATA}/data_manifest.json"
sh(f"cd {E} && python -m unittest discover -s tests -t . -v 2>&1", "unittest.log")
sh(f"{PY} fetch --out {DATA} {PINS} 2>&1", "fetch.log", timeout=1800)
sh(f"{PY} sanity --problems {DATA}/humaneval-stripped.jsonl --out {OUT}/canonical-hs.jsonl --kind canonical")
sh(f"{PY} evaluate --problems {DATA}/humaneval-stripped.jsonl --completions {OUT}/canonical-hs.jsonl "
   f"--data-manifest {MAN} --benchmark humaneval-stripped --run-id sanity-canonical-humaneval-stripped "
   f"--out {OUT}/results/sanity-canonical-humaneval-stripped.json --timeout 20 2>&1", "eval-sanity.log")

JOBS = {"tinystarcoder-greedy-humaneval-stripped": "bigcode/tiny_starcoder_py",
        "codegen350m-greedy-humaneval-stripped": "Salesforce/codegen-350M-mono"}
procs = []
for r, model in JOBS.items():
    log = open(f"{W}/gen-{r}.log", "w")
    cmd = (f"{PY} gen-hf --model {model} --problems {DATA}/humaneval-stripped.jsonl "
           f"--out {OUT}/{r}.jsonl --max-new-tokens 512 --device cpu")
    procs.append((r, time.time(), subprocess.Popen(
        ["bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})))
for r, t, p in procs:
    code = p.wait()
    RESULTS.append((f"gen-{r}.log", code, round(time.time() - t)))
    if code == 0:
        sh(f"{PY} evaluate --problems {DATA}/humaneval-stripped.jsonl --completions {OUT}/{r}.jsonl "
           f"--data-manifest {MAN} --benchmark humaneval-stripped --run-id {r} "
           f"--out {OUT}/results/{r}.json --timeout 20 2>&1", f"eval-{r}.log")

summary = "\n".join(f"{name}: exit {code} ({secs}s)" for name, code, secs in RESULTS)
for p in sorted(glob.glob(f"{OUT}/results/*.json")):
    r = json.load(open(p))
    s = {k: round(v, 4) for k, v in r["scores"].items() if k.startswith("pass@")}
    summary += (f"\n{r['run_id']}: {s} problems {r['scores']['n_problems_scored']} "
                f"status {r['scores']['status_counts']} gen {r['generation_timing'].get('seconds')}s")
summary += f"\nTOTAL {time.time() - T0:.0f}s"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "SUMMARY.log"), "w") as f:
    f.write(summary + "\n")
