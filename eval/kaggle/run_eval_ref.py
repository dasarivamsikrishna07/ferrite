"""Ember eval harness, reference path, on a Kaggle T4 x2 session (internet on).

Runs the SAME problems / stop sequences / truncation / execution as the Ferrite path on public
Hugging Face models via transformers, to validate the harness against published numbers:
  * Salesforce/codegen-350M-mono: greedy HumanEval + MBPP, and HumanEval n=20 at T=0.2, top-p 0.95
    (the CodeGen paper reports pass@1 12.76 / pass@10 23.11 / pass@100 35.19 with n=200, top-p
    0.95, best temperature per k from {0.2, 0.6, 0.8});
  * bigcode/tiny_starcoder_py: greedy HumanEval (verbatim and stripped prompt) + MBPP (card: pass@1
    7.84, self-reported; StarCoder models need the stripped HumanEval prompt);
  * openai-community/gpt2: greedy HumanEval + MBPP (cross-check of the Ferrite GPT-2 run).
Four generation processes share the two GPUs (two per GPU); execution runs afterwards on CPU.
"""
import glob
import json
import os
import subprocess
import time

T0 = time.time()
# dataset commits recorded by the first full run (2026-12-25); pinned so every run sees the same data
PINS = ("--humaneval-revision 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 "
        "--mbpp-revision 4bb6404fdc6cacfda99d4ac4205087b89d32030c")
W = "/kaggle/working"
OUT = f"{W}/out"
B = "/tmp"
RESULTS = []


def sh(cmd, log=None, timeout=7200):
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
sh("nproc; free -g; nvidia-smi; python -c 'import torch, transformers; "
   "print(torch.__version__, transformers.__version__, torch.cuda.device_count())'", "env.log")
sh("find /kaggle/input -maxdepth 4 | head -30")
src = glob.glob("/kaggle/input/**/ferrite-src.tar.gz", recursive=True)
print("source archive:", src, flush=True)
if src:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B}")
else:  # Kaggle may unpack the archive itself
    d = glob.glob("/kaggle/input/**/ferrite/Cargo.toml", recursive=True)
    print("unpacked:", d, flush=True)
    sh(f"rm -rf {B}/ferrite && cp -r {os.path.dirname(d[0])} {B}/ferrite")
commit = open(glob.glob("/kaggle/input/**/COMMIT.txt", recursive=True)[0]).read().split()[0]
print("commit", commit, flush=True)
os.environ["EMBER_EVAL_COMMIT"] = commit
E = f"{B}/ferrite/eval"
PY = f"cd {E} && EMBER_EVAL_SANDBOX=1 python -m ember_eval"
DATA = f"{OUT}/data"
MAN = f"{DATA}/data_manifest.json"
sh(f"{PY} fetch --out {DATA} {PINS} 2>&1", "fetch.log", timeout=1800)

CODEGEN, TINY, GPT2 = "Salesforce/codegen-350M-mono", "bigcode/tiny_starcoder_py", "openai-community/gpt2"
# (run id, model, benchmark, extra args)
JOBS = {
    "codegen350m-t0.2-n20-humaneval": (CODEGEN, "humaneval", "--n 20 --temperature 0.2 --top-p 0.95"),
    "codegen350m-greedy-humaneval": (CODEGEN, "humaneval", ""),
    "codegen350m-greedy-mbpp": (CODEGEN, "mbpp", ""),
    "tinystarcoder-greedy-humaneval": (TINY, "humaneval", ""),
    "tinystarcoder-greedy-mbpp": (TINY, "mbpp", ""),
    "tinystarcoder-greedy-humaneval-stripped": (TINY, "humaneval-stripped", ""),
    "codegen350m-greedy-humaneval-stripped": (CODEGEN, "humaneval-stripped", ""),
    "hf-gpt2-greedy-humaneval": (GPT2, "humaneval", ""),
    "hf-gpt2-greedy-mbpp": (GPT2, "mbpp", ""),
}
CHAINS = [  # (gpu, [run ids]) -- two processes per GPU
    (0, ["codegen350m-t0.2-n20-humaneval"]),
    (0, ["hf-gpt2-greedy-humaneval", "hf-gpt2-greedy-mbpp"]),
    (1, ["codegen350m-greedy-humaneval", "codegen350m-greedy-mbpp"]),
    (1, ["tinystarcoder-greedy-humaneval", "tinystarcoder-greedy-mbpp",
         "tinystarcoder-greedy-humaneval-stripped", "codegen350m-greedy-humaneval-stripped"]),
]
# smoke mode (a CPU session, no GPU): 3 problems per job, to test the plumbing before using GPU quota
SMOKE = subprocess.run(["bash", "-lc", "nvidia-smi -L"], capture_output=True).returncode != 0
LIMIT = "--limit 3 --device cpu" if SMOKE else ""
print("SMOKE mode" if SMOKE else "GPU mode", flush=True)
procs = []
for i, (gpu, ids) in enumerate(CHAINS):
    cmds = [f"{PY} gen-hf --model {JOBS[r][0]} --problems {DATA}/{JOBS[r][1]}.jsonl "
            f"--out {OUT}/{r}.jsonl --max-new-tokens 512 {JOBS[r][2]} {LIMIT}" for r in ids]
    log = open(f"{W}/gen-chain{i}.log", "w")
    t = time.time()
    procs.append((i, t, subprocess.Popen(["bash", "-lc", " && ".join(cmds)], stdout=log,
                                         stderr=subprocess.STDOUT,
                                         env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})))
for i, t, p in procs:
    try:
        code = p.wait(timeout=max(60, 55 * 60 - (time.time() - T0)))
    except subprocess.TimeoutExpired:
        p.kill()
        code = -1
    RESULTS.append((f"gen-chain{i}.log", code, round(time.time() - t)))
    print(f"chain {i}: exit {code} after {time.time() - t:.0f}s", flush=True)

for r, (model, bench, _) in JOBS.items():
    if os.path.exists(f"{OUT}/{r}.jsonl.meta.json"):
        sh(f"{PY} evaluate --problems {DATA}/{bench}.jsonl --completions {OUT}/{r}.jsonl "
           f"--data-manifest {MAN} --benchmark {bench} --run-id {r} --out {OUT}/results/{r}.json "
           "--timeout 20 2>&1", f"eval-{r}.log")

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
