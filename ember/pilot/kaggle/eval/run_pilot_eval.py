"""Ember pilot, session 2 (Kaggle CPU): HumanEval + MBPP greedy on the pilot's best checkpoint.

Inputs: the output of kernel ember-pilot (run/best.safetensors), the private dataset
ember-pilot-src (`git archive` of branch ember-pilot plus eval/ from branch ember-eval) and
ember-smol-tokens (for the tokenizer). Steps: eval unit tests; fetch HumanEval and MBPP at the
revisions pinned by the ember-eval harness; canonical/empty sanity checks; build eval/ferrite-gen;
greedy generation (max 512 new tokens, batch 8) on HumanEval, HumanEval stripped and MBPP; score
each in this sandbox (EMBER_EVAL_SANDBOX=1, 20 s timeout); write a few sample completions.
Outputs go to /kaggle/working (logs) and /kaggle/working/out (data, completions, results).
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


def sh(cmd, log=None, timeout=7200):
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = f"TIMEOUT after {timeout}s\n{e.stdout or ''}{e.stderr or ''}", -1
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    print(out[-20000:], flush=True)
    print(f"[exit {code}, {time.time() - t:.0f}s]", flush=True)
    if log:
        with open(os.path.join(W, log), "a") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {code}, {time.time() - t:.0f}s]\n")
        RESULTS.append((log, code, round(time.time() - t)))
    return code


os.makedirs(f"{OUT}/results", exist_ok=True)
sh("nproc; free -g; grep 'model name' /proc/cpuinfo | head -1; python --version", "env.log")
sh("find /kaggle/input -maxdepth 6 | grep -v '\\.bin$' | head -60", "inputs.log")
# the archives are named *.targz so Kaggle does not unpack them; fall back to unpacked trees
src = glob.glob("/kaggle/input/**/ferrite-src.targz", recursive=True)
evs = glob.glob("/kaggle/input/**/eval-src.targz", recursive=True)
print("source archives:", src, evs, flush=True)
if src and evs:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B} && tar -xzf {evs[0]} -C {B}")
else:
    d = glob.glob("/kaggle/input/**/ember/pilot/pilot-30m.conf", recursive=True)
    root = os.path.dirname(os.path.dirname(os.path.dirname(d[0])))
    e = [x for x in glob.glob("/kaggle/input/**/eval/ferrite-gen/Cargo.toml", recursive=True)
         if not x.startswith(root + "/")]
    print("unpacked:", d, e, flush=True)
    sh(f"rm -rf {B}/ferrite && cp -r {root} {B}/ferrite && "
       f"cp -r {os.path.dirname(os.path.dirname(e[0]))} {B}/ferrite/eval")
commit = [open(c).read() for c in glob.glob("/kaggle/input/**/COMMIT.txt", recursive=True)
          if "branch ember-pilot" in open(c).read()][0]
print(commit, flush=True)
sh("grep -l 'branch ember-pilot' $(find /kaggle/input -name COMMIT.txt) | xargs cat", "commit.log")
# results JSON code.git_commit: pilot commit + the ember-eval commit the harness came from
os.environ["EMBER_EVAL_COMMIT"] = "+".join(commit.split()[0:1] + [l.split()[-1] for l in commit.splitlines()
                                                                   if l.startswith("eval ")])

ck = [c for c in glob.glob("/kaggle/input/**/run/best.safetensors", recursive=True)]
print("checkpoint:", ck, flush=True)
CK = ck[0]
man = [m for m in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(m), "train_000000.bin"))]
TOK = os.path.join(os.path.dirname(man[0]), "tokenizer.json")
sh(f"sha256sum {CK} {TOK}; ls -la $(dirname {CK})", "checkpoint.log")

E = f"{B}/ferrite/eval"
PY = f"cd {E} && EMBER_EVAL_SANDBOX=1 python -m ember_eval"
sh(f"cd {E} && python -m unittest discover -s tests -t . 2>&1", "unittest.log")
sh(f"{PY} fetch --out {OUT}/data {PINS} 2>&1", "fetch.log", timeout=1800)
DATA = f"{OUT}/data"
MAN = f"{DATA}/data_manifest.json"


def evaluate(bench, comp, run_id):
    return sh(f"{PY} evaluate --problems {DATA}/{bench}.jsonl --completions {comp} "
              f"--data-manifest {MAN} --benchmark {bench} --run-id {run_id} "
              f"--out {OUT}/results/{run_id}.json --timeout 20 2>&1", f"eval-{run_id}.log")


for bench in ("humaneval", "mbpp"):
    for kind in ("canonical", "empty"):
        c = f"{OUT}/{kind}-{bench}.jsonl"
        sh(f"{PY} sanity --problems {DATA}/{bench}.jsonl --out {c} --kind {kind}")
        evaluate(bench, c, f"sanity-{kind}-{bench}")

sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
os.environ["CARGO_TERM_COLOR"] = "never"
sh("rustc --version && cargo --version", "toolchain.log")
G = f"cd {E}/ferrite-gen && "
if sh(G + "cargo build --release --locked 2>&1", "gen_build.log") != 0:
    # ember-eval's Cargo.lock predates main's latest commits; record the diff if it must change
    sh(G + "cp Cargo.lock /tmp/gen.lock.orig && cargo build --release 2>&1; diff -u /tmp/gen.lock.orig Cargo.lock",
       "gen_build_unlocked.log")
GEN = f"{E}/ferrite-gen/target/release/ferrite-gen"

for bench in ("humaneval", "humaneval-stripped", "mbpp"):
    comp = f"{OUT}/pilot-greedy-{bench}.jsonl"
    sh(f"{GEN} --problems {DATA}/{bench}.jsonl --ckpt {CK} --tokenizer {TOK} --temperature 0 "
       f"--batch 8 --max-new-tokens 512 --out {comp} 2>&1 | tail -5", f"gen-pilot-{bench}.log",
       timeout=4 * 3600)
    evaluate(bench, comp, f"pilot-30m-greedy-{bench}")

# a few sample completions (the scored, truncated text) for the first HumanEval prompts
sh("python - <<'EOF'\n"
   "import json\n"
   f"P = {{json.loads(l)['task_id']: json.loads(l) for l in open('{DATA}/humaneval.jsonl')}}\n"
   f"r = json.load(open('{OUT}/results/pilot-30m-greedy-humaneval.json'))\n"
   f"with open('{W}/samples_humaneval.md', 'w') as f:\n"
   "    for tid in ['HumanEval/0', 'HumanEval/2', 'HumanEval/4', 'HumanEval/7', 'HumanEval/12', 'HumanEval/23']:\n"
   "        p = r['problems'][tid] if isinstance(r['problems'], dict) else next(x for x in r['problems'] if x['task_id'] == tid)\n"
   "        s = p['samples'][0]\n"
   "        f.write(f\"## {tid}: {s.get('status')}\\n\\n```python\\n{P[tid]['prompt']}{s.get('completion')}\\n```\\n\\n\")\n"
   "        f.write(f\"detail: {s.get('detail')!r}, finish: {s.get('finish_reason')!r}, new tokens: {s.get('new_tokens')}\\n\\n\")\n"
   f"print(open('{W}/samples_humaneval.md').read())\n"
   "EOF", "samples.log")

summary = "\n".join(f"{name}: exit {code} ({secs}s)" for name, code, secs in RESULTS)
for p in sorted(glob.glob(f"{OUT}/results/*.json")):
    r = json.load(open(p))
    s = {k: round(v, 4) for k, v in r["scores"].items() if k.startswith("pass@")}
    summary += (f"\n{r['run_id']}: {s} problems {r['scores']['n_problems_scored']} "
                f"status {r['scores']['status_counts']} gen_timing {r.get('generation_timing')}")
summary += f"\nTOTAL {time.time() - T0:.0f}s"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "SUMMARY.log"), "w") as f:
    f.write(summary + "\n")
