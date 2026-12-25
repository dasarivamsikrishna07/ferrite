"""Run every M6 benchmark for every framework on this machine and write the results.

    python run_all.py --run-id 2026-12-25-kaggle-cpu [--threads N] [--skip-build]

Writes benchmarks/results/<run-id>/:
    raw/<framework>__<benchmark>.json   one record per (framework, benchmark): everything the
                                        benchmark wrote, plus run/machine metadata and statistics
    results.json                        all records, the run metadata and the sanity checks
    summary.md                          tables (controlled and best-effort kept separate)
    logs/                               stdout/stderr of every process

Rules (docs/BENCHMARK_METHODOLOGY.md): warmup then >= 10 timed reps, median/p10/p90, raw JSON with
every recorded field, missing fields left empty (null), controlled and best-effort never in one
table. All frameworks run in this one process tree, one after another, with the same thread count.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SGEMM_SIZES = (512, 1024, 2048)

# (name, kind, command builder). kind "controlled" or "best-effort".
FRAMEWORKS = {
    "ferrite": "controlled",
    "candle": "controlled",
    "burn-flex": "controlled",
    "burn-ndarray": "controlled",
    "pytorch": "controlled",
    "pytorch-sdpa": "best-effort",
}


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def out_of(cmd):
    try:
        p = sh(cmd, timeout=120)
        return (p.stdout + p.stderr).strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(xs, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(xs):
    if not xs:
        return None
    return {"median": percentile(xs, 0.5), "p10": percentile(xs, 0.1), "p90": percentile(xs, 0.9),
            "mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def machine_info():
    info = {"os": None, "kernel": platform.release(), "cpu_model": None, "vcpus": os.cpu_count(),
            "cores_per_socket": None, "threads_per_core": None, "sockets": None,
            "cpu_flags_simd": None, "mem_total_kb": None, "gpu": None, "cuda_version": None}
    try:
        with open("/etc/os-release") as f:
            m = re.search(r'^PRETTY_NAME="?([^"\n]*)', f.read(), re.M)
            info["os"] = m.group(1) if m else None
    except OSError:
        info["os"] = platform.platform()
    lscpu = out_of(["lscpu"])
    info["lscpu"] = lscpu
    if lscpu:
        for key, field in (("Model name", "cpu_model"), ("Core(s) per socket", "cores_per_socket"),
                           ("Thread(s) per core", "threads_per_core"), ("Socket(s)", "sockets")):
            m = re.search(rf"^{re.escape(key)}:\s*(.+)$", lscpu, re.M)
            if m:
                info[field] = m.group(1).strip()
        m = re.search(r"^Flags:\s*(.+)$", lscpu, re.M)
        if m:
            flags = m.group(1).split()
            info["cpu_flags_simd"] = [f for f in flags if re.match(r"(avx|fma|sse4|amx)", f)]
    try:
        with open("/proc/meminfo") as f:
            m = re.search(r"^MemTotal:\s+(\d+)", f.read(), re.M)
            info["mem_total_kb"] = int(m.group(1)) if m else None
    except OSError:
        pass
    return info


def cargo_lock_versions():
    path = os.path.join(HERE, "Cargo.lock")
    out = {}
    if not os.path.exists(path):
        return out
    text = open(path).read()
    for m in re.finditer(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', text):
        if m.group(1) in ("candle-core", "candle-nn", "burn", "burn-flex", "burn-ndarray",
                          "burn-autodiff", "burn-optim", "gemm", "matrixmultiply", "ndarray", "rayon"):
            out[m.group(1)] = m.group(2)
    return out


def torch_info():
    code = ("import json, torch; print(json.dumps({'torch': torch.__version__, "
            "'parallel_info': torch.__config__.parallel_info(), 'config': torch.__config__.show(), "
            "'mkldnn': torch.backends.mkldnn.is_available()}))")
    p = sh([sys.executable, "-c", code], timeout=300)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"torch": None, "error": (p.stdout + p.stderr)[-2000:]}


def command(fw, bench, n, args, inputs):
    """Command line for one (framework, benchmark). `bench` is sgemm/forward/train."""
    exe = os.path.join(HERE, "target", "release")
    if fw == "ferrite":
        cmd = [os.path.join(exe, "ferrite-bench")]
    elif fw == "candle":
        cmd = [os.path.join(exe, "candle-bench")]
    elif fw.startswith("burn-"):
        cmd = [os.path.join(exe, "burn-bench"), "--backend", fw.split("-", 1)[1]]
    elif fw.startswith("pytorch"):
        cmd = [sys.executable, os.path.join(HERE, "pytorch_bench.py"),
               "--attn", "sdpa" if fw == "pytorch-sdpa" else "math"]
    else:
        raise ValueError(fw)
    if bench == "sgemm":
        cmd += ["--bench", "sgemm", "--n", str(n), "--warmup", str(args.sgemm_warmup),
                "--reps", str(args.sgemm_reps)]
    else:
        warm, reps = ((args.fwd_warmup, args.fwd_reps) if bench == "forward"
                      else (args.train_warmup, args.train_reps))
        cmd += ["--bench", bench, "--weights", inputs["weights"], "--batch", inputs["batch"],
                "--warmup", str(warm), "--reps", str(reps),
                "--lr", "3e-4", "--beta1", "0.9", "--beta2", "0.95", "--eps", "1e-8",
                "--weight-decay", "0.1"]
    return cmd


def fmt(x, nd=1):
    return "" if x is None else f"{x:,.{nd}f}"


def summary_md(meta, records, sanity):
    m = meta["machine"]
    lines = [f"# M6 benchmark results: run `{meta['run_id']}`", "",
             f"- Date (UTC): {meta['date_utc']}",
             f"- Machine: {m.get('cpu_model')}, {m.get('vcpus')} vCPUs "
             f"({m.get('sockets')} socket(s) x {m.get('cores_per_socket')} core(s) x "
             f"{m.get('threads_per_core')} thread(s)), {fmt((m.get('mem_total_kb') or 0) / 1048576, 1)} GiB RAM, {m.get('os')}",
             f"- Threads for every framework: {meta['threads']} (env: {', '.join(meta['thread_env'])})",
             f"- Rust: {meta['versions'].get('rustc')}; RUSTFLAGS `{meta['rustflags']}`; release profile opt-level 3, codegen-units 1, thin LTO",
             f"- Versions: Ferrite {meta['ferrite_commit']}, "
             + ", ".join(f"{k} {v}" for k, v in meta["versions"].items() if k not in ("rustc", "cargo", "python", "torch_config")),
             f"- Model: {json.dumps(meta['model'])}",
             f"- Weights sha256 `{meta['weights_sha256']}`, batch sha256 `{meta['batch_sha256']}`",
             "- Statistics over the timed reps: median, p10, p90 (linear interpolation). "
             "Throughput percentiles are computed per rep (so p10 throughput is the slow end).", ""]

    def table(kind, bench_filter, title, unit_cols):
        rows = [r for r in records if r["kind"] == kind and bench_filter(r)]
        if not rows:
            return
        lines.extend([f"## {title}", "", "| benchmark | framework | " + " | ".join(unit_cols) + " | status |",
                      "|---" * (len(unit_cols) + 3) + "|"])
        for r in rows:
            lat = r.get("latency_s") or {}
            thr = r.get("throughput") or {}
            if r.get("status") != "ok":
                vals = [""] * len(unit_cols)
            elif r["benchmark"] == "sgemm":
                vals = [fmt(thr.get("median")), fmt(thr.get("p10")), fmt(thr.get("p90")),
                        fmt((lat.get("median") or 0) * 1e3, 2)]
            elif r["benchmark"] == "forward":
                vals = [fmt((lat.get(q) or 0) * 1e3, 2) for q in ("median", "p10", "p90")] + [
                    fmt(thr.get("median"), 0)]
            else:
                vals = [fmt(thr.get(q), 0) for q in ("median", "p10", "p90")] + [
                    fmt((lat.get("median") or 0) * 1e3, 1)]
            name = r["benchmark"] + (f" {r['params']['n']}^3" if r["benchmark"] == "sgemm" and r.get("params") else "")
            lines.append(f"| {name} | {r['framework_label']} | " + " | ".join(vals) + f" | {r.get('status')} |")
        lines.append("")

    for kind in ("controlled", "best-effort"):
        label = "Controlled" if kind == "controlled" else "Best-effort (not comparable with the controlled tables)"
        table(kind, lambda r: r["benchmark"] == "sgemm", f"{label}: SGEMM f32",
              ["GFLOP/s median", "GFLOP/s p10", "GFLOP/s p90", "ms median"])
        table(kind, lambda r: r["benchmark"] == "forward", f"{label}: GPT forward latency (B=8, T=256)",
              ["ms median", "ms p10", "ms p90", "tokens/s median"])
        table(kind, lambda r: r["benchmark"] == "train", f"{label}: training step (fwd + CE + bwd + AdamW)",
              ["tokens/s median", "tokens/s p10", "tokens/s p90", "ms/step median"])

    lines.extend(["## Sanity checks against PyTorch (math attention)", "",
                  "| framework | check | value | PyTorch | max abs diff | tolerance | pass |", "|---|---|---|---|---|---|---|"])
    for s in sanity:
        d = s.get("max_abs_diff")
        d = "" if d is None else f"{d:.3e}"
        lines.append(f"| {s['framework']} | {s['check']} | {s.get('value_str', '')} | {s.get('ref_str', '')} | "
                     f"{d} | {s['tolerance']} | {s.get('pass')} |")
    lines.append("")
    notes = [(r["framework_label"], r["benchmark"], n) for r in records for n in (r.get("notes") or [])]
    if notes:
        lines.extend(["## Notes recorded by the benchmarks", ""])
        seen = set()
        for fw, b, n in notes:
            if (fw, n) not in seen:
                seen.add((fw, n))
                lines.append(f"- {fw}: {n}")
        lines.append("")
    failed = [r for r in records if r.get("status") != "ok"]
    if failed:
        lines.extend(["## Failed runs", ""])
        for r in failed:
            lines.append(f"- {r['framework_label']} {r['benchmark']}: {r.get('error', '')[-300:]!r}")
        lines.append("")
    return "\n".join(lines)


def sanity_checks(records, tol_loss, tol_logits, tol_train):
    def ok(r, b):
        return r["benchmark"] == b and r.get("status") == "ok"
    ref_f = next((r for r in records if r["framework_label"] == "pytorch" and ok(r, "forward")), None)
    ref_t = next((r for r in records if r["framework_label"] == "pytorch" and ok(r, "train")), None)
    out = []
    for r in records:
        if r["framework_label"] == "pytorch" or r.get("weights") != "shared-safetensors":
            continue
        if ok(r, "forward") and ref_f:
            d = abs(r["forward_loss"] - ref_f["forward_loss"])
            out.append({"framework": r["framework_label"], "check": "forward loss",
                        "value": r["forward_loss"], "ref": ref_f["forward_loss"],
                        "value_str": f"{r['forward_loss']:.6f}", "ref_str": f"{ref_f['forward_loss']:.6f}",
                        "max_abs_diff": d, "tolerance": tol_loss, "pass": d <= tol_loss})
            la, lb = r.get("logits_head") or [], ref_f.get("logits_head") or []
            if la and len(la) == len(lb):
                d = max(abs(x - y) for x, y in zip(la, lb))
                out.append({"framework": r["framework_label"], "check": "first 8 logits",
                            "max_abs_diff": d, "tolerance": tol_logits, "pass": d <= tol_logits})
        if ok(r, "train") and ref_t:
            la, lb = r.get("losses") or [], ref_t.get("losses") or []
            k = min(len(la), len(lb), 5)
            if k:
                d = max(abs(x - y) for x, y in zip(la[:k], lb[:k]))
                out.append({"framework": r["framework_label"], "check": f"train loss, first {k} steps",
                            "value": la[:k], "ref": lb[:k],
                            "value_str": " ".join(f"{x:.5f}" for x in la[:k]),
                            "ref_str": " ".join(f"{x:.5f}" for x in lb[:k]),
                            "max_abs_diff": d, "tolerance": tol_train, "pass": d <= tol_train})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    p.add_argument("--out-root", default=os.path.join(HERE, "results"))
    p.add_argument("--inputs-dir", help="where the shared weights/batch go (default <run dir>/inputs)")
    p.add_argument("--commit", default=os.environ.get("FERRITE_COMMIT"))
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--rustflags", default="-C target-cpu=native")
    p.add_argument("--sgemm-warmup", type=int, default=3)
    p.add_argument("--sgemm-reps", type=int, default=20)
    p.add_argument("--fwd-warmup", type=int, default=3)
    p.add_argument("--fwd-reps", type=int, default=20)
    p.add_argument("--train-warmup", type=int, default=3)
    p.add_argument("--train-reps", type=int, default=12)
    p.add_argument("--timeout", type=int, default=3600, help="seconds per benchmark process")
    p.add_argument("--tol-loss", type=float, default=1e-3)
    p.add_argument("--tol-logits", type=float, default=1e-3)
    p.add_argument("--tol-train", type=float, default=1e-2)
    args = p.parse_args()
    frameworks = [f for f in args.frameworks.split(",") if f]
    for f in frameworks:
        if f not in FRAMEWORKS:
            sys.exit(f"unknown framework {f!r}; known: {', '.join(FRAMEWORKS)}")

    run_dir = os.path.join(args.out_root, args.run_id)
    raw_dir, log_dir = os.path.join(run_dir, "raw"), os.path.join(run_dir, "logs")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    inputs_dir = args.inputs_dir or os.path.join(run_dir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    n = str(args.threads)
    thread_env = ["RAYON_NUM_THREADS", "CANDLE_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "OPENBLAS_NUM_THREADS", "MATMUL_NUM_THREADS"]
    env = dict(os.environ, **{k: n for k in thread_env})
    env["RUSTFLAGS"] = args.rustflags

    commit = args.commit or out_of(["git", "-C", REPO, "rev-parse", "--short", "HEAD"])
    versions = {"rustc": out_of(["rustc", "--version"]), "cargo": out_of(["cargo", "--version"]),
                "python": sys.version.split()[0]}
    t_start = time.time()

    if not args.skip_build:
        lock = ["--locked"] if os.path.exists(os.path.join(HERE, "Cargo.lock")) else []
        t0 = time.time()
        b = subprocess.run(["cargo", "build", "--release", *lock], cwd=HERE, env=env,
                           capture_output=True, text=True)
        with open(os.path.join(log_dir, "cargo_build.log"), "w") as f:
            f.write(b.stdout + b.stderr)
        print(f"cargo build: exit {b.returncode}, {time.time() - t0:.0f}s", flush=True)
        if b.returncode != 0:
            print((b.stdout + b.stderr)[-6000:], flush=True)
            sys.exit("build failed")
    versions.update(cargo_lock_versions())
    ti = torch_info()
    versions["torch"] = ti.get("torch")
    versions["torch_config"] = ti

    inputs = {"weights": os.path.join(inputs_dir, "weights.safetensors"),
              "batch": os.path.join(inputs_dir, "batch.bin")}
    e = sh([sys.executable, os.path.join(HERE, "pytorch_bench.py"), "--export",
            "--weights", inputs["weights"], "--batch", inputs["batch"], "--seed", "0",
            "--batch-seed", "1234"], env=env)
    if e.returncode != 0:
        sys.exit("export failed:\n" + e.stdout + e.stderr)

    meta = {
        "run_id": args.run_id,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ferrite_commit": commit,
        "machine": machine_info(),
        "threads": args.threads,
        "thread_env": thread_env,
        "rustflags": args.rustflags,
        "versions": versions,
        "model": {"vocab_size": 4096, "ctx_len": 256, "n_embd": 256, "n_head": 8, "n_layer": 6,
                  "batch": 8, "seq_len": 256, "precision": "f32"},
        "weights_sha256": sha256(inputs["weights"]),
        "batch_sha256": sha256(inputs["batch"]),
        "tokenizer_sha256": None,  # synthetic token ids: no tokenizer involved
        "dataset": "synthetic: torch.randint(0, 4096, (8, 257)), torch.Generator seed 1234",
        "weights_init": "pytorch_bench.py init_weights, torch.Generator seed 0",
        "seed": {"weights": 0, "batch": 1234, "sgemm_inputs": [1, 2]},
        "order": [],
    }

    jobs = [("sgemm", s) for s in SGEMM_SIZES] + [("forward", None), ("train", None)]
    records = []
    for bench, size in jobs:
        for fw in frameworks:
            if fw == "pytorch-sdpa" and bench == "sgemm":
                continue  # same torch.mm as "pytorch"; attention is the only difference
            tag = f"{fw}__{bench}{size or ''}"
            out = os.path.join(raw_dir, tag + ".json")
            cmd = command(fw, bench, size, args, inputs) + ["--out", out]
            meta["order"].append(tag)
            print(f"[{time.time() - t_start:6.0f}s] {tag}: {' '.join(cmd[-14:])}", flush=True)
            t0 = time.time()
            try:
                pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True,
                                    timeout=args.timeout)
                code, log = pr.returncode, pr.stdout + pr.stderr
            except subprocess.TimeoutExpired as ex:
                code, log = "timeout", f"timed out after {args.timeout}s\n{ex.stdout or ''}{ex.stderr or ''}"
            except OSError as ex:
                code, log = "oserror", str(ex)
            wall = time.time() - t0
            with open(os.path.join(log_dir, tag + ".log"), "w") as f:
                f.write(" ".join(cmd) + "\n" + str(log))
            rec = {"framework_label": fw, "kind": FRAMEWORKS[fw], "benchmark": bench,
                   "process_wall_s": wall, "command": cmd}
            if code == 0 and os.path.exists(out):
                with open(out) as f:
                    rec.update(json.load(f))
                rec["status"] = "ok"
            else:
                rec.update(status="failed", error=f"exit {code}: {log[-3000:]}",
                           params={"n": size} if size else None)
            times = rec.get("rep_times_s") or []
            rec["latency_s"] = stats(times)
            if rec.get("status") == "ok" and times:
                if bench == "sgemm":
                    rec["throughput_unit"] = "GFLOP/s"
                    rec["throughput"] = stats([rec["flops_per_rep"] / t / 1e9 for t in times])
                else:
                    tok = rec.get("tokens_per_rep") or 8 * 256
                    rec["throughput_unit"] = "tokens/s"
                    rec["throughput"] = stats([tok / t for t in times])
            rec.update({k: meta[k] for k in ("run_id", "date_utc", "ferrite_commit", "threads", "rustflags",
                                             "weights_sha256", "batch_sha256", "tokenizer_sha256", "dataset", "seed")})
            rec["machine"] = {k: v for k, v in meta["machine"].items() if k != "lscpu"}
            rec["precision"] = "f32"
            rec["compiler"] = versions["rustc"] if not fw.startswith("pytorch") else f"python {versions['python']}"
            rec["framework_version"] = {
                "ferrite": f"ferrite-core/ferrite-nn 0.1.0 @ {commit}",
                "candle": f"candle-core {versions.get('candle-core')}, candle-nn {versions.get('candle-nn')}",
                "burn-flex": f"burn {versions.get('burn')}, burn-flex {versions.get('burn-flex')}",
                "burn-ndarray": f"burn {versions.get('burn')}, burn-ndarray {versions.get('burn-ndarray')}",
                "pytorch": f"torch {versions.get('torch')}",
                "pytorch-sdpa": f"torch {versions.get('torch')}",
            }[fw]
            for k in ("gpu", "cuda_version", "peak_rss_kb", "forward_loss", "losses", "validation_loss"):
                rec.setdefault(k, None)
            with open(out, "w") as f:
                json.dump(rec, f, indent=2)
            records.append(rec)
            lat = rec["latency_s"] or {}
            print(f"    -> {rec['status']} in {wall:.0f}s; median {lat.get('median')}", flush=True)

    sanity = sanity_checks(records, args.tol_loss, args.tol_logits, args.tol_train)
    meta["total_wall_s"] = time.time() - t_start
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"meta": meta, "sanity": sanity, "records": records}, f, indent=2)
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write(summary_md(meta, records, sanity))
    print(open(os.path.join(run_dir, "summary.md")).read(), flush=True)


if __name__ == "__main__":
    main()
