"""Ember eval harness: re-score saved completions on a Kaggle CPU session (no generation).

The first runs used a 5 s execution timeout, at which one MBPP canonical solution (Mbpp/123)
timed out, so the canonical sanity check was 256/257. This kernel re-runs every sanity check and
re-executes every completions file written by the earlier kernels (mounted as kernel sources) with
the harness default of 20 s. Completions are not regenerated; only execution is repeated.
Model hashes recorded by the first scoring (checkpoint files that no longer exist here) are
carried over into the new results.
"""
import glob
import json
import os
import shutil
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
os.makedirs(f"{OUT}/comp", exist_ok=True)
sh("nproc; free -g; grep 'model name' /proc/cpuinfo | head -1; ls /kaggle/input", "env.log")
src = glob.glob("/kaggle/input/**/ferrite-src.tar.gz", recursive=True)
if src:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src[0]} -C {B}")
else:
    d = glob.glob("/kaggle/input/**/ferrite/Cargo.toml", recursive=True)
    sh(f"rm -rf {B}/ferrite && cp -r {os.path.dirname(d[0])} {B}/ferrite")
commits = glob.glob("/kaggle/input/**/COMMIT.txt", recursive=True)
os.environ["EMBER_EVAL_COMMIT"] = open(commits[0]).read().split()[0]
E = f"{B}/ferrite/eval"
PY = f"cd {E} && EMBER_EVAL_SANDBOX=1 python -m ember_eval"
DATA = f"{OUT}/data"
MAN = f"{DATA}/data_manifest.json"
sh(f"cd {E} && python -m unittest discover -s tests -t . -v 2>&1", "unittest.log")
sh(f"{PY} fetch --out {DATA} {PINS} 2>&1", "fetch.log", timeout=1800)


def evaluate(bench, comp, run_id):
    return sh(f"{PY} evaluate --problems {DATA}/{bench}.jsonl --completions {comp} "
              f"--data-manifest {MAN} --benchmark {bench} --run-id {run_id} "
              f"--out {OUT}/results/{run_id}.json --timeout 20 2>&1", f"eval-{run_id}.log")


for bench in ("humaneval", "humaneval-stripped", "mbpp"):
    for kind in ("canonical", "empty"):
        c = f"{OUT}/comp/{kind}-{bench}.jsonl"
        sh(f"{PY} sanity --problems {DATA}/{bench}.jsonl --out {c} --kind {kind}")
        evaluate(bench, c, f"sanity-{kind}-{bench}")

# (completions file name in the earlier kernels' out/, run id, benchmark)
SAVED = [
    ("ferrite-gpt2-greedy-humaneval.jsonl", "ferrite-gpt2-greedy-humaneval", "humaneval"),
    ("ferrite-gpt2-greedy-mbpp.jsonl", "ferrite-gpt2-greedy-mbpp", "mbpp"),
    ("tiny-greedy-humaneval.jsonl", "ferrite-tiny-greedy-humaneval20", "humaneval"),
    ("tiny-t08-humaneval.jsonl", "ferrite-tiny-t0.8-n10-humaneval10", "humaneval"),
    ("codegen350m-t0.2-n20-humaneval.jsonl", "codegen350m-t0.2-n20-humaneval", "humaneval"),
    ("codegen350m-greedy-humaneval.jsonl", "codegen350m-greedy-humaneval", "humaneval"),
    ("codegen350m-greedy-mbpp.jsonl", "codegen350m-greedy-mbpp", "mbpp"),
    ("tinystarcoder-greedy-humaneval.jsonl", "tinystarcoder-greedy-humaneval", "humaneval"),
    ("tinystarcoder-greedy-mbpp.jsonl", "tinystarcoder-greedy-mbpp", "mbpp"),
    ("hf-gpt2-greedy-humaneval.jsonl", "hf-gpt2-greedy-humaneval", "humaneval"),
    ("hf-gpt2-greedy-mbpp.jsonl", "hf-gpt2-greedy-mbpp", "mbpp"),
    ("tinystarcoder-greedy-humaneval-stripped.jsonl", "tinystarcoder-greedy-humaneval-stripped",
     "humaneval-stripped"),
    ("codegen350m-greedy-humaneval-stripped.jsonl", "codegen350m-greedy-humaneval-stripped",
     "humaneval-stripped"),
]
for fname, run_id, bench in SAVED:
    found = glob.glob(f"/kaggle/input/**/out/{fname}", recursive=True)
    if not found:
        print(f"MISSING {fname}", flush=True)
        RESULTS.append((f"missing {fname}", -1, 0))
        continue
    srcdir = os.path.dirname(found[0])
    dst = f"{OUT}/comp/{fname}"
    shutil.copy(found[0], dst)
    with open(found[0] + ".meta.json") as f:
        meta = json.load(f)
    old = glob.glob(f"{srcdir}/results/{run_id}.json")
    if old:
        prev = json.load(open(old[0]))
        if prev.get("model", {}).get("sha256") and "sha256" not in meta.get("model", {}):
            meta["model"]["sha256"] = prev["model"]["sha256"]
        meta["first_scoring"] = {"timeout_s": prev["execution"]["timeout_s"],
                                 "scores": {k: v for k, v in prev["scores"].items()
                                            if k.startswith("pass@") or k == "status_counts"}}
    with open(dst + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    evaluate(bench, dst, run_id)

# ferrite-gen CI-style checks with the committed Cargo.lock (fmt, clippy -D warnings, tests)
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable "
   "--component clippy,rustfmt")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
os.environ["CARGO_TERM_COLOR"] = "never"
os.environ["RUSTFLAGS"] = "-D warnings"
G = f"cd {E}/ferrite-gen && "
sh("rustc --version && cargo --version", "toolchain.log")
sh(G + "cargo fmt --check 2>&1", "gen_fmt.log")
sh(G + "cargo clippy --release --locked --all-targets -- -D warnings 2>&1", "gen_clippy.log")
sh(G + "cargo test --release --locked 2>&1", "gen_test.log")

summary = "\n".join(f"{name}: exit {code} ({secs}s)" for name, code, secs in RESULTS)
for p in sorted(glob.glob(f"{OUT}/results/*.json")):
    r = json.load(open(p))
    s = {k: round(v, 4) for k, v in r["scores"].items() if k.startswith("pass@")}
    summary += (f"\n{r['run_id']}: {s} problems {r['scores']['n_problems_scored']} "
                f"status {r['scores']['status_counts']}")
summary += f"\nTOTAL {time.time() - T0:.0f}s"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "SUMMARY.log"), "w") as f:
    f.write(summary + "\n")
