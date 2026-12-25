"""Score a completions file: execute every sample against its problem's tests and write a results
JSON (docs/BENCHMARK_METHODOLOGY.md recording rules: everything needed to reproduce the number,
raw per-problem results, and missing fields left empty rather than guessed).

Completions file (JSONL), one line per sample:
    task_id, sample (0-based index), completion (already truncated at a stop sequence),
    and optionally raw_completion, finish_reason, new_tokens.
A sidecar `<completions>.meta.json` (written by the generator) describes the model and the
sampling settings; it is copied into the results verbatim.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import time
from collections import Counter, defaultdict

from . import metrics
from .datasets import read_jsonl, sha256_file
from .execution import Executor, program
from .stops import truncate

SCHEMA = "ember-eval/1"


def machine() -> dict:
    cpu = None
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
    except OSError:
        cpu = platform.processor() or None
    gpu = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        gpu = out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"cpu": cpu, "threads": os.cpu_count(), "gpu": gpu, "os": platform.platform()}


def code_commit() -> str | None:
    if os.environ.get("EMBER_EVAL_COMMIT"):
        return os.environ["EMBER_EVAL_COMMIT"]
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def evaluate(problems_path: str, completions_path: str, meta_path: str | None,
             manifest_path: str | None, benchmark: str, out_path: str, run_id: str,
             timeout_s: float, memory_mb: int, workers: int | None, ks=(1, 10, 100)) -> dict:
    problems = {p["task_id"]: p for p in read_jsonl(problems_path)}
    samples = read_jsonl(completions_path)
    meta = {}
    if meta_path and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    model = meta.get("model", {})
    if model.get("path") and "sha256" not in model and os.path.isfile(model["path"]):
        model["sha256"] = sha256_file(model["path"])  # checkpoint hash, per the recording rules
    dataset = {"problems_file":os.path.basename(problems_path),
               "problems_sha256": sha256_file(problems_path)}
    if manifest_path and os.path.exists(manifest_path):
        with open(manifest_path) as f:
            m = json.load(f).get(benchmark, {})
        if m.get("problems_sha256") not in (None, dataset["problems_sha256"]):
            raise SystemExit(f"{problems_path} does not match {manifest_path}")
        dataset = {**m, **dataset}

    # sanity completions (canonical code) are executed as given, never truncated
    retruncate = meta.get("generation", {}).get("retruncate", True)
    unknown = {s["task_id"] for s in samples} - problems.keys()
    if unknown:
        raise SystemExit(f"completions for unknown task ids: {sorted(unknown)[:5]}")
    by_task = defaultdict(list)
    for s in samples:
        if retruncate:  # every generator is cut by the same rule, whatever it did itself
            s["completion"] = truncate(s["completion"], problems[s["task_id"]]["stop"])
        by_task[s["task_id"]].append(s)
    covered = [t for t in problems if t in by_task]
    missing = [t for t in problems if t not in by_task]

    ex = Executor(timeout_s=timeout_s, memory_mb=memory_mb, workers=workers)
    flat = [(t, s) for t in covered for s in sorted(by_task[t], key=lambda s: s["sample"])]
    t0 = time.time()
    outcomes = ex.run_many([program(problems[t], s["completion"]) for t, s in flat])
    exec_s = time.time() - t0

    per_problem = defaultdict(list)
    for (t, s), o in zip(flat, outcomes):
        per_problem[t].append({"sample": s["sample"], **o,
                               **({"finish_reason": s["finish_reason"]} if "finish_reason" in s else {}),
                               **({"new_tokens": s["new_tokens"]} if "new_tokens" in s else {}),
                               "completion": s["completion"]})
    rows, counts = [], []
    for t in covered:
        res = per_problem[t]
        n, c = len(res), sum(r["status"] == "passed" for r in res)
        counts.append((n, c))
        rows.append({"task_id": t, "n": n, "c": c,
                     **{f"pass@{k}": metrics.pass_at_k(n, c, k) for k in ks if k <= n},
                     "samples": res})
    status = Counter(o["status"] for o in outcomes)
    result = {
        "schema": SCHEMA,
        "run_id": run_id,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "benchmark": benchmark,
        "code": {"git_commit": code_commit(), "harness": "ferrite eval/ember_eval"},
        "dataset": dataset,
        "model": model,
        "generation": meta.get("generation", {}),
        "generation_timing": meta.get("timing", {}),
        "execution": {**ex.describe(), "seconds": round(exec_s, 1)},
        "machine": {"execution": machine(), "generation": meta.get("machine", {})},
        "scores": {**metrics.scores(counts, ks), "n_problems_scored": len(covered),
                   "n_problems_in_dataset": len(problems), "n_problems_missing": len(missing),
                   "samples_per_problem": sorted({n for n, _ in counts}),
                   "status_counts": dict(status)},
        **({"previous_scoring": meta["first_scoring"]} if "first_scoring" in meta else {}),
        "missing_task_ids": missing,
        "problems": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    s = result["scores"]
    print(f"{run_id} [{benchmark}]: " + ", ".join(f"{k} {v:.4f}" for k, v in s.items()
                                                  if k.startswith("pass@"))
          + f" over {len(covered)}/{len(problems)} problems; {dict(status)}; exec {exec_s:.0f}s",
          flush=True)
    return result


def sanity_completions(problems_path: str, out_path: str, kind: str) -> None:
    """Completions that must score 100% (canonical) or ~0% (empty)."""
    rows = []
    for p in read_jsonl(problems_path):
        c = p["canonical_completion"] if kind == "canonical" else ""
        rows.append({"task_id": p["task_id"], "sample": 0, "completion": c, "finish_reason": kind})
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_path + ".meta.json", "w") as f:
        json.dump({"model": {"kind": "sanity", "id": f"{kind}-completions"},
                   "generation": {"n": 1, "retruncate": False,
                                  "note": f"{kind} completion for every problem, not truncated"}}, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="execute completions and write a results JSON")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--completions", required=True)
    ap.add_argument("--meta", default=None, help="default: <completions>.meta.json")
    ap.add_argument("--data-manifest", default=None)
    ap.add_argument("--benchmark", required=True, choices=["humaneval", "humaneval-stripped", "mbpp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--timeout", type=float, default=20.0,
                    help="seconds per program (20: every canonical solution passes on a 4-core Kaggle CPU)")
    ap.add_argument("--memory-mb", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ks", default="1,10,100")
    a = ap.parse_args(argv)
    evaluate(a.problems, a.completions, a.meta or a.completions + ".meta.json", a.data_manifest,
             a.benchmark, a.out, a.run_id, a.timeout, a.memory_mb, a.workers,
             tuple(int(k) for k in a.ks.split(",")))


if __name__ == "__main__":
    main()
