"""Ember release evaluation on Modal CPU containers: one command from a checkpoint to a results
file.

    modal run ember/release/modal_eval.py --ckpt /ember-100m-main/best.safetensors \
        --scratch /release-dryrun --label "step 2280 (mid-training, NOT final)" \
        --out eval/results/<date>-release-<label>

What it does (details and timings in docs/ember/release.md):

1. `prepare` (network: yes) copies the checkpoint from `ember-runs:<ckpt>` to
   `ember-runs:<scratch>/model.safetensors` (the source is only read; the copy's sha256 must equal
   the source's), copies the dataset's `tokenizer.json`, quantizes to INT8 and INT4
   (`ferrite-train quantize`, group 32, head INT8), and fetches HumanEval + MBPP (sanitized) at the
   pinned revisions, checking the problem files' sha256 against the ones recorded on 2026-12-25.
2. `gen_shard` x N (network: blocked) generates greedy completions with `eval/ferrite-gen`, one
   shard of the problems per container, all shards in parallel.
3. `score` (network: blocked) executes the completions with `eval/ember_eval evaluate`: one
   subprocess per program, 20 s timeout, rlimits, scrubbed environment, temp dir. The container is
   started with `block_network=True` and the function checks that a socket connect fails before it
   runs anything.
4. `perplexity` x 3 (f32, INT8, INT4) on the first `--ppl-tokens` tokens of the dataset's val split.
5. `bench` (one container, so the numbers are comparable): `ferrite-train bench-decode` for f32,
   INT8 and INT4; with `--draft`, speculative decoding on HumanEval prompts as well.

Outputs: `<out>/summary.json` and `<out>/summary.md` locally, and the same plus every per-benchmark
results JSON (with completions) and the logs under `ember-runs:<scratch>/results/`.

Nothing here trains, uploads or publishes. Cost: every call's container seconds x its CPU+memory
rate is appended to the ledger (EMBER_MODAL_LEDGER, default ~/audit/modal/ledger.csv); image
builds are not in it, reconcile with `modal billing report`.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import pathlib
import subprocess
import sys
import time

import modal

CPU_USD_PER_CORE_S = 0.0000131  # https://modal.com/pricing, read 2026-12-30 (docs/ember/modal.md)
MEM_USD_PER_GIB_S = 0.00000222
RUST_TOOLCHAIN = "1.101.0"
SRC = "/opt/ferrite"
FT = f"{SRC}/target/release/ferrite-train"
GEN = f"{SRC}/eval/ferrite-gen/target/release/ferrite-gen"

# HumanEval / MBPP at the revisions every earlier Ember eval and the training-data
# decontamination used (eval/results/2026-12-25-kaggle/data_manifest.json).
HUMANEVAL_REV = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
MBPP_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
PROBLEMS_SHA256 = {
    "humaneval": "fc9c3c76a434411a4c87abab9814c78b320479d4c22b92a648033f4cc5ccf5d5",
    "humaneval-stripped": "e4b21fa41382bd30a00a4e89926e12abe284465fa11052eedc5cdde6d57dc3f5",
    "mbpp": "b5437f287b6b5857833f00663e7d80b2a909b29fa50b37b5e129a3fd059714be",
}
WEIGHTS = {"f32": "model.safetensors", "int8": "model-int8.safetensors",
           "int4": "model-int4.safetensors"}

# container sizes: (cpu cores, memory MiB, timeout s). The core count is also the hard limit
# (Modal's default limit is request + 16 cores, billed as max(request, use): an uncapped rayon
# pool would use and bill ~20 cores). BENCH at 4 threads is close to a 4-core laptop.
PREP = (2.0, 4096, 1200)
GEN_SIZE = (4.0, 4096, 1800)
SCORE = (4.0, 8192, 1200)
PPL = (8.0, 4096, 1800)
BENCH = (4.0, 4096, 1200)

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent


def rate(cpu: float, mem_mib: int) -> float:
    return cpu * CPU_USD_PER_CORE_S + mem_mib / 1024 * MEM_USD_PER_GIB_S


def _source_archive() -> tuple[str, str]:
    rev = os.environ.get("FERRITE_COMMIT", "HEAD")
    sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--verify",
                                   f"{rev}^{{commit}}"], text=True).strip()
    cache = pathlib.Path.home() / ".cache" / "ember-modal"
    cache.mkdir(parents=True, exist_ok=True)
    tar = cache / f"ferrite-{sha}.tar"
    if not tar.exists():
        tmp = tar.with_suffix(".tmp")
        subprocess.check_call(["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o",
                               str(tmp), sha])
        tmp.replace(tar)
    return str(tar), sha


if modal.is_local():
    SRC_TAR, SRC_SHA = _source_archive()
else:
    SRC_TAR, SRC_SHA = "", os.environ.get("FERRITE_SHA", "")

# CPU-only image. .cargo/config.toml asks for target-cpu=native, but the image builder's CPU is
# not the runner's (SIGILL once, docs/ember/data-starcoder.md), so build for x86-64-v2; the
# AVX2/FMA GEMM and INT8/INT4 kernels are selected at run time (is_x86_feature_detected).
_rustflags = "RUSTFLAGS='-C target-cpu=x86-64-v2'"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "pkg-config")
    .pip_install("pandas==2.2.3", "pyarrow==23.0.1", "huggingface_hub>=0.26,<1.0")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal "
                  f"--default-toolchain {RUST_TOOLCHAIN}")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_TERM_COLOR": "never"})
)
if SRC_TAR:
    image = image.add_local_file(SRC_TAR, "/opt/ferrite-src.tar", copy=True)
image = image.run_commands(
    f"mkdir -p {SRC} && tar -xf /opt/ferrite-src.tar -C {SRC} && rm /opt/ferrite-src.tar",
    f"echo {SRC_SHA} > {SRC}/COMMIT",
    f"cd {SRC} && rustc --version && {_rustflags} cargo build -p ferrite-train --release --locked "
    "--bin ferrite-train",
    f"cd {SRC}/eval/ferrite-gen && {_rustflags} cargo build --release --locked",
    f"cd {SRC}/eval && python -m unittest discover -s tests -t . 2>&1 | tail -3",
).env({"FERRITE_SHA": SRC_SHA})

app = modal.App("ember-release", image=image)
runs_vol = modal.Volume.from_name("ember-runs")
data_vol = modal.Volume.from_name("ember-data")
VOLS = {"/runs": runs_vol, "/data": data_vol}


def _kw(size: tuple[float, int, int], **extra) -> dict:
    cpu, mem, timeout = size
    # scaledown_window=2 (Modal's minimum): every container here runs one call, and the default
    # 60 s idle window was billed for each of the 47 containers of the dry run (billing report
    # $0.52 vs $0.31 of in-function time)
    return dict(cpu=(cpu, cpu), memory=mem, timeout=timeout, volumes=VOLS, scaledown_window=2,
                **extra)


# ---- remote helpers (pure stdlib; unit-tested through ember/release/report.py) ----
def _threads() -> int:
    """Cores this container may use: the cgroup quota if there is one, else the affinity mask.
    rayon would otherwise start one thread per host CPU and oversubscribe the quota."""
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, round(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0))


def _env() -> dict:
    n = str(_threads())
    return {**os.environ, "RAYON_NUM_THREADS": n, "OMP_NUM_THREADS": n}


def _run(cmd: list[str], log: list[str], timeout: int | None = None) -> str:
    t = time.time()
    log.append("$ " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_env())
    out = (p.stdout + p.stderr).rstrip()
    log.append(out[-4000:])
    log.append(f"[exit {p.returncode}, {time.time() - t:.1f}s, RAYON_NUM_THREADS={_threads()}]")
    print("\n".join(log[-3:]), flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed (exit {p.returncode}): {out[-2000:]}")
    return p.stdout


def _result(stdout: str) -> dict:
    lines = [ln for ln in stdout.splitlines() if ln.startswith("RESULT ")]
    if not lines:
        raise RuntimeError("no RESULT line in the output")
    return json.loads(lines[-1][len("RESULT "):])


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _header(path: str) -> dict:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n))


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or ""


def _machine() -> dict:
    return {"cpu_model": _cpu_model(), "threads": _threads(), "commit": SRC_SHA}


def _no_network() -> str:
    """Fails unless outbound connections fail (block_network=True)."""
    import socket
    for host, port in (("1.1.1.1", 80), ("huggingface.co", 443)):
        try:
            s = socket.create_connection((host, port), timeout=3)
            s.close()
        except OSError:
            continue
        raise RuntimeError(f"network is reachable ({host}:{port}); refusing to execute code")
    return "modal block_network=True; connects to 1.1.1.1:80 and huggingface.co:443 failed"


# ---- remote functions ----
@app.function(**_kw(PREP))
def prepare(ckpt: str, scratch: str, data_name: str) -> dict:
    import shutil
    t0 = time.time()
    log: list[str] = []
    src = pathlib.Path("/runs") / ckpt.lstrip("/")
    dst = pathlib.Path("/runs") / scratch.lstrip("/")
    if dst.resolve() == src.parent.resolve() or str(dst.resolve()).startswith(
            str(src.parent.resolve()) + "/"):
        raise ValueError(f"scratch {scratch} is inside the checkpoint's directory")
    dst.mkdir(parents=True, exist_ok=True)
    src_sha = _sha256(str(src))
    model = dst / WEIGHTS["f32"]
    if not model.exists() or _sha256(str(model)) != src_sha:
        shutil.copyfile(src, model)
    if _sha256(str(model)) != src_sha:
        raise RuntimeError("copy differs from the source checkpoint")
    tok = dst / "tokenizer.json"
    shutil.copyfile(pathlib.Path("/data") / data_name / "tokenizer.json", tok)
    meta = _header(str(model)).get("__metadata__", {})
    for bits in (8, 4):
        _run([FT, "quantize", "--ckpt", str(model), "--bits", str(bits), "--out",
              str(dst / WEIGHTS[f"int{bits}"])], log, timeout=900)
    data = dst / "data"
    sys.path.insert(0, f"{SRC}/eval")
    from ember_eval.datasets import fetch
    manifest = fetch(str(data), HUMANEVAL_REV, MBPP_REV)
    for name, want in PROBLEMS_SHA256.items():
        if manifest[name]["problems_sha256"] != want:
            raise RuntimeError(f"{name}: problems file differs from the 2026-12-25 one")
    runs_vol.commit()
    files = {k: {"path": f"{scratch}/{v}", "bytes": (dst / v).stat().st_size,
                 "sha256": _sha256(str(dst / v))} for k, v in WEIGHTS.items()}
    return {"source": {"path": ckpt, "sha256": src_sha}, "files": files,
            "tokenizer": {"path": f"{scratch}/tokenizer.json", "sha256_file": _sha256(str(tok))},
            "metadata": meta, "data_manifest": manifest, "log": log,
            "seconds": time.time() - t0, "machine": _machine()}


@app.function(**_kw(GEN_SIZE, block_network=True))
def gen_shard(scratch: str, bench: str, weights: str, shard: int, n_shards: int,
              max_new_tokens: int, batch: int, limit: int) -> dict:
    t0 = time.time()
    d = pathlib.Path("/runs") / scratch.lstrip("/")
    rows = [ln for ln in (d / "data" / f"{bench}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    if limit:
        rows = rows[:limit]
    mine = rows[shard::n_shards]  # round robin: long and short problems spread over the shards
    pf, out = pathlib.Path("/tmp/problems.jsonl"), pathlib.Path("/tmp/completions.jsonl")
    pf.write_text("".join(r + "\n" for r in mine), encoding="utf-8")
    log: list[str] = []
    _run([GEN, "--problems", str(pf), "--out", str(out), "--ckpt", str(d / WEIGHTS[weights]),
          "--tokenizer", str(d / "tokenizer.json"), "--temperature", "0",
          "--max-new-tokens", str(max_new_tokens), "--batch", str(batch)], log,
         timeout=GEN_SIZE[2] - 60)
    meta = json.loads(pathlib.Path(f"{out}.meta.json").read_text())
    return {"bench": bench, "weights": weights, "shard": shard, "n_shards": n_shards,
            "completions": out.read_text(encoding="utf-8"), "meta": meta,
            "seconds": time.time() - t0, "machine": _machine(), "log": log[-1]}


@app.function(**_kw(SCORE, block_network=True))
def score(scratch: str, bench: str, weights: str, completions: str, meta: dict,
          run_id: str) -> dict:
    t0 = time.time()
    isolation = _no_network()
    d = pathlib.Path("/runs") / scratch.lstrip("/")
    work = pathlib.Path("/tmp/score")
    work.mkdir(parents=True, exist_ok=True)
    cpath = work / "completions.jsonl"
    cpath.write_text(completions, encoding="utf-8")
    meta["model"]["path"] = str(d / WEIGHTS[weights])  # evaluate() hashes the file
    (work / "completions.jsonl.meta.json").write_text(json.dumps(meta))
    out = work / "results.json"
    env = {**os.environ, "EMBER_EVAL_SANDBOX": "1", "PYTHONPATH": f"{SRC}/eval"}
    cmd = [sys.executable, "-m", "ember_eval", "evaluate", "--benchmark", bench,
           "--problems", str(d / "data" / f"{bench}.jsonl"),
           "--data-manifest", str(d / "data" / "data_manifest.json"),
           "--completions", str(cpath), "--run-id", run_id, "--out", str(out),
           "--timeout", "20", "--workers", str(_threads())]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=f"{SRC}/eval",
                       timeout=SCORE[2] - 60)
    if p.returncode != 0:
        raise RuntimeError(f"evaluate failed: {(p.stdout + p.stderr)[-2000:]}")
    res = json.loads(out.read_text(encoding="utf-8"))
    res["code"]["git_commit"] = SRC_SHA  # the image holds a git archive, not a checkout
    res["execution"]["container_isolation"] = isolation
    rdir = d / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{run_id}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    runs_vol.commit()
    from collections import Counter
    finish = Counter(x.get("finish_reason", "unknown") for p in res["problems"]
                     for x in p["samples"])
    return {"run_id": run_id, "bench": bench, "weights": weights, "scores": res["scores"],
            "finish_reasons": dict(finish),
            "execution": res["execution"], "dataset": res["dataset"], "model": res["model"],
            "generation": res["generation"], "stdout": p.stdout.strip()[-500:],
            "seconds": time.time() - t0, "machine": _machine()}


@app.function(**_kw(PPL))
def perplexity(scratch: str, weights: str, data_name: str, max_tokens: int) -> dict:
    t0 = time.time()
    d = pathlib.Path("/runs") / scratch.lstrip("/")
    log: list[str] = []
    out = _run([FT, "perplexity", "--ckpt", str(d / WEIGHTS[weights]), "--tokenizer",
                str(d / "tokenizer.json"), "--data", f"/data/{data_name}", "--max-tokens",
                str(max_tokens)], log, timeout=PPL[2] - 60)
    r = _result(out)
    return {**r, "weights": weights, "weights_desc": r.get("weights"),
            "seconds_total": time.time() - t0, "machine": _machine()}


@app.function(**_kw(BENCH))
def bench(scratch: str, weights: list[str], draft: str, tokens: int, repeats: int) -> dict:
    t0 = time.time()
    d = pathlib.Path("/runs") / scratch.lstrip("/")
    log: list[str] = []
    rows = []
    for w in weights:
        out = _run([FT, "bench-decode", "--ckpt", str(d / WEIGHTS[w]), "--prompt-tokens", "32",
                    "--tokens", str(tokens), "--batch", "1", "--repeats", str(repeats)], log,
                   timeout=600)
        r = _result(out)
        rows.append({**r, "weights": w, "weights_desc": r.get("weights")})
    spec = None
    if draft:
        out = _run([FT, "bench-decode", "--ckpt", str(d / WEIGHTS["f32"]), "--draft",
                    f"/runs/{draft.lstrip('/')}", "--draft-k", "2,4,6", "--prompt-file",
                    str(d / "data" / "humaneval.jsonl"), "--tokenizer", str(d / "tokenizer.json"),
                    "--tokens", str(tokens), "--max-prompts", "40"], log, timeout=900)
        spec = {"draft": draft, "stdout": out[-3000:]}
    return {"decode": rows, "speculative": spec, "seconds": time.time() - t0,
            "machine": _machine(), "log": log}


# ---- local side ----
def _ledger_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("EMBER_MODAL_LEDGER",
                                       pathlib.Path.home() / "audit" / "modal" / "ledger.csv"))


def _ledger_total() -> float:
    p = _ledger_path()
    if not p.exists():
        return 0.0
    with open(p, newline="") as f:
        return sum(float(r["estimated_usd"] or 0) for r in csv.DictReader(f))


def _record(fn: str, size: tuple[float, int, int], seconds: float, note: str) -> float:
    usd = seconds * rate(size[0], size[1])
    p = _ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "app", "gpu", "seconds", "estimated_usd", "note"])
        w.writerow([_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                    f"ember-release/{fn}", "cpu", f"{seconds:.0f}", f"{usd:.4f}",
                    f"{note} cpu={size[0]:g} mem={size[1]} commit={SRC_SHA[:7]}"])
    return usd


def _pipeline_commit() -> str:
    """The commit of this script (may differ from FERRITE_COMMIT, which only picks the Rust/eval
    source built into the image)."""
    g = ["git", "-C", str(REPO_ROOT)]
    sha = subprocess.check_output(g + ["rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.run(g + ["diff", "--quiet", "HEAD", "--", "ember/release"]).returncode
    return sha + ("+dirty" if dirty else "")


@app.local_entrypoint()
def run(ckpt: str, scratch: str, label: str, out: str = "",
        data: str = "ember-starcoder-py-tok16k",
        benchmarks: str = "humaneval,humaneval-stripped,mbpp", eval_weights: str = "f32",
        shards: str = "humaneval=11,humaneval-stripped=11,mbpp=17", max_new_tokens: int = 512,
        batch: int = 8, limit: int = 0, ppl_tokens: int = 131072, bench_tokens: int = 128,
        bench_repeats: int = 3, draft: str = "", max_usd: float = 1.5, final: bool = False):
    """--limit N: only the first N problems of each benchmark (a smoke test). --final marks the
    results as the released model's (otherwise the markdown carries a not-final warning)."""
    sys.path.insert(0, str(HERE))
    import report

    benches = [b for b in benchmarks.split(",") if b]
    wlist = [w for w in eval_weights.split(",") if w]
    nshard = report.parse_shards(shards, benches)
    gen_jobs = [(b, w, i, nshard[b]) for b in benches for w in wlist for i in range(nshard[b])]
    # worst case if every container ran to its timeout
    worst = (PREP[2] * rate(*PREP[:2]) + len(gen_jobs) * GEN_SIZE[2] * rate(*GEN_SIZE[:2])
             + len(benches) * len(wlist) * SCORE[2] * rate(*SCORE[:2])
             + 3 * PPL[2] * rate(*PPL[:2]) + BENCH[2] * rate(*BENCH[:2]))
    spent = _ledger_total()
    cap = float(os.environ.get("MODAL_BUDGET_USD", "25"))
    print(f"budget: ledger ${spent:.2f}; this run at most ${worst:.2f} if every container hit its "
          f"timeout; --max-usd ${max_usd:.2f} (checked against measured cost as calls finish); "
          f"cap ${cap:.2f}", flush=True)
    if spent + worst > cap:
        sys.exit("refused: the worst case would pass MODAL_BUDGET_USD")

    t_start = time.time()
    cost = {"usd": 0.0}
    calls: list[dict] = []

    def book(fn, size, res, note):
        secs = float(res.get("seconds", res.get("seconds_total", 0.0)))
        usd = _record(fn, size, secs, note)
        cost["usd"] += usd
        calls.append({"fn": fn, "seconds": round(secs, 1), "usd": round(usd, 4), "note": note})
        if cost["usd"] > max_usd:
            sys.exit(f"stopping: measured cost ${cost['usd']:.2f} passed --max-usd")

    print("[1/4] prepare: copy checkpoint, quantize, fetch benchmarks", flush=True)
    prep = prepare.remote(ckpt, scratch, data)
    book("prepare", PREP, prep, f"ckpt={ckpt} scratch={scratch}")
    print(f"      source sha256 {prep['source']['sha256']}, {prep['seconds']:.0f}s", flush=True)

    print(f"[2/4] generate ({len(gen_jobs)} shards), perplexity x3 and decode bench in parallel",
          flush=True)
    ppl_calls = [perplexity.spawn(scratch, w, data, ppl_tokens) for w in WEIGHTS]
    bench_call = bench.spawn(scratch, list(WEIGHTS), draft, bench_tokens, bench_repeats)
    shard_res: dict[tuple[str, str], list[dict]] = {}
    for r in gen_shard.starmap([(scratch, b, w, i, n, max_new_tokens, batch, limit)
                                for b, w, i, n in gen_jobs]):
        book("gen_shard", GEN_SIZE, r, f"{r['bench']} {r['weights']} {r['shard']}/{r['n_shards']}")
        shard_res.setdefault((r["bench"], r["weights"]), []).append(r)
    t_gen = time.time() - t_start

    print("[3/4] score (sandboxed, no network)", flush=True)
    score_args = []
    for (b, w), rs in shard_res.items():
        comp, meta = report.merge_shards(rs)
        score_args.append((scratch, b, w, comp, meta, report.run_id(label, b, w)))
    scores = list(score.starmap(score_args))
    for s in scores:
        book("score", SCORE, s, s["run_id"])
        print(f"      {s['stdout']}", flush=True)

    print("[4/4] collect perplexity and bench", flush=True)
    ppls = [c.get() for c in ppl_calls]
    for p in ppls:
        book("perplexity", PPL, p, p["weights"])
    bres = bench_call.get()
    book("bench", BENCH, bres, ",".join(WEIGHTS))

    summary = report.summarize(label=label, prep=prep, shards=shard_res, scores=scores,
                               ppls=ppls, bench=bres, draft=draft, calls=calls,
                               wall_s=time.time() - t_start, gen_wall_s=t_gen,
                               settings={"max_new_tokens": max_new_tokens, "batch": batch,
                                         "limit": limit, "ppl_tokens": ppl_tokens,
                                         "bench_tokens": bench_tokens, "data": data,
                                         "bench_repeats": bench_repeats, "shards": nshard,
                                         "final": final, "eval_weights": wlist,
                                         "pipeline_commit": _pipeline_commit(),
                                         "binaries_commit": SRC_SHA})
    md = report.to_markdown(summary)
    outdir = pathlib.Path(out or f"eval/results/release-{report.slug(label)}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    with runs_vol.batch_upload(force=True) as up:
        up.put_file(str(outdir / "summary.json"), f"{scratch}/results/summary.json")
        up.put_file(str(outdir / "summary.md"), f"{scratch}/results/summary.md")
    print(md)
    print(f"wrote {outdir}/summary.json, summary.md; measured cost ${cost['usd']:.4f}; "
          f"wall {time.time() - t_start:.0f}s")
