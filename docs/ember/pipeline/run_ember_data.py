"""Ember data pipeline on a Kaggle CPU session.

1. CI-mirroring checks of the ember-data branch (fmt, clippy -D warnings, rustdoc -D warnings,
   tokenizer checksums, cargo test --workspace).
2. Filter + dedupe + split bigcode/the-stack-smol data/python/data.json (prep_data.py).
3. Train code BPE tokenizers (8k / 16k / 32k vocab, <|endoftext|> + 3 reserved FIM tokens) with
   `ferrite-train train-tokenizer`, compare tokens/byte with GPT-2 (tokstats).
4. Tokenize train/val with the 16k tokenizer into ferrite-data shards; `inspect` verifies them.
Outputs in /kaggle/working.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

T0 = time.time()
W = "/kaggle/working"
B = "/tmp"
LOGS = f"{W}/logs"
os.makedirs(LOGS, exist_ok=True)
RESULTS = []
RAW_SHA = "9c40af895077d72688e050ef9dac823f729fd7c3bc6240d615e6d88e24054d12"
FIM = "<|fim_prefix|>,<|fim_middle|>,<|fim_suffix|>"


def sh(cmd, log=None, timeout=5400):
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
        with open(os.path.join(LOGS, log), "w") as f:
            f.write(f"$ {cmd}\n{out}\n[exit {code}, {time.time() - t:.0f}s]\n")
        RESULTS.append((log, code, round(time.time() - t)))
    return code


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    print(name, "->", hits, flush=True)
    return hits[0]


sh("nproc; free -g; cat /proc/cpuinfo | grep 'model name' | head -1; df -h /tmp | tail -1", "env.log")
raw = find("data.json")
src_tar = glob.glob("/kaggle/input/**/ferrite-src.tar.gz", recursive=True)
# Kaggle unpacks uploaded archives: fall back to the unpacked tree
src_dir = [os.path.dirname(c) for c in glob.glob("/kaggle/input/**/ferrite/Cargo.toml", recursive=True)
           if os.path.isdir(os.path.join(os.path.dirname(c), "ferrite-train"))]
print("source:", src_tar, src_dir, flush=True)
tools = os.path.dirname(find("prep_data.py"))
sh(f"cat {tools}/COMMIT.txt")
sh(f"echo '{RAW_SHA}  {raw}' | sha256sum -c && stat -c %s {raw}", "raw_sha.log")

if src_tar:
    sh(f"rm -rf {B}/ferrite && tar -xzf {src_tar[0]} -C {B}")
else:
    sh(f"rm -rf {B}/ferrite && cp -r {src_dir[0]} {B}/ferrite")
sh(f"rm -rf {B}/ferrite-pristine && cp -r {B}/ferrite {B}/ferrite-pristine && ls {B}/ferrite")
sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable "
   "--component clippy,rustfmt")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
os.environ["CARGO_TERM_COLOR"] = "never"
os.environ["RUSTFLAGS"] = "-D warnings"
sh("rustc --version && cargo --version && cargo clippy --version", "toolchain.log")

F = f"cd {B}/ferrite && "
if sh(F + "cargo fmt --all --check 2>&1", "fmt.log") != 0:
    # keep going on rustfmt's output, and save the diff so it can be applied to the branch
    sh(F + f"cargo fmt --all && cd {B} && diff -ru ferrite-pristine ferrite > {LOGS}/fmt.diff; true")
sh(F + "cargo clippy --workspace --all-targets --release --locked -- -D warnings 2>&1", "clippy.log")
sh(F + "RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked 2>&1", "doc.log")
sh(F + "cd ferrite-tok/testdata/gpt2 && sha256sum -c SHA256SUMS 2>&1", "sha.log")
sh(F + "cargo test --workspace --release --locked 2>&1", "test.log")
sh(F + "cargo build --release --locked -p ferrite-train 2>&1 | tail -3", "build.log")
FT = f"{B}/ferrite/target/release/ferrite-train"

# tokstats helper (outside the workspace, path dependency on ferrite-tok)
sh(f"rm -rf {B}/tokstats && mkdir -p {B}/tokstats/src && "
   f"sed 's#FERRITE#{B}/ferrite#' {tools}/tokstats_Cargo.toml > {B}/tokstats/Cargo.toml && "
   f"cp {tools}/tokstats_main.rs {B}/tokstats/src/main.rs && "
   f"cd {B}/tokstats && cargo build --release 2>&1 | tail -3", "tokstats_build.log")

# data prep
P = f"{B}/prep"
sh(f"python -I {tools}/prep_data.py {raw} {P} 2>&1", "prep.log")
sh(f"ls -l {P}; sha256sum {P}/*.txt")

# tokenizers
TD = f"{W}/tokenizers"
os.makedirs(TD, exist_ok=True)
for v in (8192, 16384, 32768):
    sh(f"{FT} train-tokenizer --input {P}/train.txt --vocab-size {v} "
       f"--sample-mb 1000 --special-tokens '{FIM}' --out {TD}/ember-code-{v // 1024}k.json 2>&1",
       f"train_tokenizer_{v // 1024}k.log")
sh(f"cd {TD} && sha256sum *.json > SHA256SUMS && cat SHA256SUMS", "tokenizer_sha.log")

GPT2 = f"{B}/ferrite/ferrite-tok/testdata/gpt2"
sh(f"{B}/tokstats/target/release/tokstats gpt2={GPT2} code8k={TD}/ember-code-8k.json "
   f"code16k={TD}/ember-code-16k.json code32k={TD}/ember-code-32k.json -- "
   f"{P}/val.txt {P}/indent_samples.txt > {W}/tokstats.json 2> {LOGS}/tokstats.err; "
   f"echo exit $?; head -c 6000 {W}/tokstats.json", "tokstats.log")

# shards with the 16k tokenizer
DS = f"{W}/ember-smol-tok16k"
sh(f"{FT} tokenize --tokenizer {TD}/ember-code-16k.json --input {P}/train.txt "
   f"--val-input {P}/val.txt --out {DS} --shard-tokens 8000000 2>&1", "tokenize.log")
sh(f"{FT} inspect {DS} 2>&1", "inspect.log")
sh(f"du -sh {DS}; ls -l {DS}; cat {DS}/manifest.json | head -c 3000", "dataset_ls.log")

# keep the prep outputs that are small (train.txt is reproducible from the raw dataset)
os.makedirs(f"{W}/prep", exist_ok=True)
for f in ("prep_stats.json", "train_meta.jsonl", "val_meta.jsonl", "val.txt", "indent_samples.txt"):
    shutil.copy(f"{P}/{f}", f"{W}/prep/{f}")
shutil.copy(f"{tools}/prep_data.py", f"{W}/prep/prep_data.py")
shutil.copy(f"{tools}/COMMIT.txt", f"{W}/COMMIT.txt")

summary = "\n".join(f"{name}: exit {code} ({secs}s)" for name, code, secs in RESULTS)
summary += f"\nTOTAL {time.time() - T0:.0f}s"
print("\nSUMMARY\n" + summary, flush=True)
with open(os.path.join(W, "summary.log"), "w") as f:
    f.write(summary + "\n")
