"""Ember eval harness on a Kaggle CPU session (internet on).

1. unit tests; fetch HumanEval + MBPP (sanitized) at a recorded revision;
2. sanity: canonical solutions (must be 100%) and empty completions (~0%) on both benchmarks;
3. build eval/ferrite-gen (fmt --check, clippy -D warnings, tests, like CI);
4. Ferrite plumbing on a ferrite-train checkpoint: a tiny model trained here for a few hundred
   steps on Python stdlib source (proves the --ckpt path; its score is expected to be 0);
5. Ferrite + OpenAI GPT-2 124M (Hugging Face weights through Ferrite's loader), greedy, on
   HumanEval and MBPP; plus a batch-1 vs batch-8 determinism check.

Source comes from the private dataset ferrite-eval-src (git archive of branch ember-eval).
Everything is written to /kaggle/working (logs) and /kaggle/working/out (data, completions,
results).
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
sh("nproc; free -g; grep 'model name' /proc/cpuinfo | head -1; python --version; "
   "python -c 'import transformers, torch; print(torch.__version__, transformers.__version__)'",
   "env.log")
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

sh(f"cd {E} && python -m unittest discover -s tests -t . -v 2>&1", "unittest.log")
sh(f"{PY} fetch --out {OUT}/data {PINS} 2>&1", "fetch.log", timeout=1800)
DATA = f"{OUT}/data"
MAN = f"{DATA}/data_manifest.json"


def evaluate(bench, comp, run_id, extra=""):
    return sh(f"{PY} evaluate --problems {DATA}/{bench}.jsonl --completions {comp} "
              f"--data-manifest {MAN} --benchmark {bench} --run-id {run_id} "
              f"--out {OUT}/results/{run_id}.json --timeout 20 {extra} 2>&1", f"eval-{run_id}.log")


for bench in ("humaneval", "mbpp"):
    for kind in ("canonical", "empty"):
        c = f"{OUT}/{kind}-{bench}.jsonl"
        sh(f"{PY} sanity --problems {DATA}/{bench}.jsonl --out {c} --kind {kind}")
        evaluate(bench, c, f"sanity-{kind}-{bench}")

# --- Rust: toolchain, ferrite-gen (own workspace) checks + build, ferrite-train for the tiny run
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable "
   "--component clippy,rustfmt")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
os.environ["CARGO_TERM_COLOR"] = "never"
os.environ["RUSTFLAGS"] = "-D warnings"
sh("rustc --version && cargo --version", "toolchain.log")
G = f"cd {E}/ferrite-gen && "
# --locked once Cargo.lock is committed; a run without one writes it (copied to out/ to commit)
LOCK = "--locked" if os.path.exists(f"{E}/ferrite-gen/Cargo.lock") else ""
sh(G + f"cargo build --release {LOCK} 2>&1 && cp Cargo.lock {OUT}/ferrite-gen.Cargo.lock", "gen_build.log")
sh(G + "cargo fmt --check 2>&1", "gen_fmt.log")
sh(G + "cargo clippy --release --all-targets -- -D warnings 2>&1", "gen_clippy.log")
sh(G + "cargo test --release 2>&1", "gen_test.log")
GEN = f"{E}/ferrite-gen/target/release/ferrite-gen"
sh(f"cd {B}/ferrite && cargo build --release --locked -p ferrite-train 2>&1", "train_build.log")
FT = f"{B}/ferrite/target/release/ferrite-train"

# --- 4. tiny ferrite-train checkpoint (plumbing only)
TINY = f"{B}/tiny"
sh(f"rm -rf {TINY} && mkdir -p {TINY} && python - <<'EOF'\n"
   "import glob, sysconfig\n"
   "files = sorted(glob.glob(sysconfig.get_paths()['stdlib'] + '/*.py'))\n"
   f"with open('{TINY}/corpus.txt', 'w') as f:\n"
   "    n = 0\n"
   "    for p in files:\n"
   "        t = open(p, encoding='utf-8', errors='replace').read().replace('<|endoftext|>', '')\n"
   "        f.write(t + '<|endoftext|>'); n += len(t)\n"
   "        if n > 8_000_000: break\n"
   "print(n, 'chars')\n"
   "EOF", "tiny_corpus.log")
sh(f"{FT} train-tokenizer --input {TINY}/corpus.txt --vocab-size 2048 --out {TINY}/tokenizer.json 2>&1 && "
   f"{FT} tokenize --tokenizer {TINY}/tokenizer.json --input {TINY}/corpus.txt --out {TINY}/data "
   f"--val-every 20 2>&1 && "
   f"{FT} train --data {TINY}/data --out {TINY}/run --n_layer 2 --n_head 4 --n_embd 128 "
   "--ctx_len 256 --batch_size 16 --steps 300 --warmup 30 --eval_interval 100 --ckpt_interval 300 "
   "--sample_prompt 'def ' 2>&1 | tail -30", "tiny_train.log", timeout=3600)
CK = f"{TINY}/run/best.safetensors"
sh(f"{GEN} --problems {DATA}/humaneval.jsonl --ckpt {CK} --limit 20 --max-new-tokens 128 "
   f"--out {OUT}/tiny-greedy-humaneval.jsonl 2>&1 | tail -5", "gen-tiny-greedy.log")
evaluate("humaneval", f"{OUT}/tiny-greedy-humaneval.jsonl", "ferrite-tiny-greedy-humaneval20")
sh(f"{GEN} --problems {DATA}/humaneval.jsonl --ckpt {CK} --limit 10 --n 10 --temperature 0.8 "
   f"--top-p 0.95 --max-new-tokens 64 --out {OUT}/tiny-t08-humaneval.jsonl 2>&1 | tail -5",
   "gen-tiny-sampled.log")
evaluate("humaneval", f"{OUT}/tiny-t08-humaneval.jsonl", "ferrite-tiny-t0.8-n10-humaneval10")

# --- 5. GPT-2 124M through Ferrite
WTS = f"{B}/gpt2/model.safetensors"
sh(f"mkdir -p {B}/gpt2 && curl -fsSL --retry 3 -o {WTS} "
   "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors && "
   f"echo '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  {WTS}' | sha256sum -c",
   "gpt2_download.log")
VOC = f"{B}/ferrite/ferrite-tok/testdata/gpt2"
for b in (1, 8):
    sh(f"{GEN} --problems {DATA}/humaneval.jsonl --hf-gpt2 {WTS} --tokenizer {VOC} --limit 8 "
       f"--max-new-tokens 64 --batch {b} --out {OUT}/det-b{b}.jsonl 2>&1 | tail -2")
sh("python - <<'EOF'\n"
   "import json\n"
   f"a=[json.loads(l) for l in open('{OUT}/det-b1.jsonl')]\n"
   f"b=[json.loads(l) for l in open('{OUT}/det-b8.jsonl')]\n"
   "same=[x['raw_completion']==y['raw_completion'] for x,y in zip(a,b)]\n"
   "print('batch1 vs batch8 identical raw completions:', sum(same), '/', len(same))\n"
   "EOF", "determinism.log")
for bench in ("humaneval", "mbpp"):
    comp = f"{OUT}/ferrite-gpt2-greedy-{bench}.jsonl"
    sh(f"{GEN} --problems {DATA}/{bench}.jsonl --hf-gpt2 {WTS} --tokenizer {VOC} --batch 8 "
       f"--max-new-tokens 512 --out {comp} 2>&1 | tail -3", f"gen-ferrite-gpt2-{bench}.log",
       timeout=4 * 3600)
    evaluate(bench, comp, f"ferrite-gpt2-greedy-{bench}")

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
