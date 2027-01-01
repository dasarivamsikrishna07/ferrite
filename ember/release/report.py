"""Pure-stdlib helpers for the release pipeline (ember/release/modal_eval.py): shard bookkeeping,
the summary JSON and its markdown. No Modal import, so the tests run anywhere."""

from __future__ import annotations

import datetime as _dt
import json
import re

SCHEMA = "ember-release-eval/1"
BENCH_NAMES = {"humaneval": "HumanEval (verbatim prompt)",
               "humaneval-stripped": "HumanEval (stripped prompt)",
               "mbpp": "MBPP sanitized, zero-shot"}


def slug(label: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return s[:60] or "run"


def run_id(label: str, bench: str, weights: str) -> str:
    return f"ember-{slug(label)}-{weights}-greedy-{bench}"


def parse_shards(spec: str, benches: list[str]) -> dict[str, int]:
    """"humaneval=6,mbpp=10" -> {bench: n}; benchmarks not named get 1 shard."""
    out = {b: 1 for b in benches}
    for item in filter(None, (x.strip() for x in spec.split(","))):
        name, _, n = item.partition("=")
        if not n.isdigit() or int(n) < 1:
            raise ValueError(f"shard spec {item!r}: expected bench=N with N >= 1")
        if name in out:
            out[name] = int(n)
    return out


def shard_rows(rows: list, shard: int, n_shards: int) -> list:
    """The rows one shard generates (round robin, as gen_shard does)."""
    if not 0 <= shard < n_shards:
        raise ValueError("shard out of range")
    return rows[shard::n_shards]


def merge_shards(results: list[dict]) -> tuple[str, dict]:
    """Concatenate the shards' completion files (in shard order) and merge their meta: the
    model/generation blocks must agree; timing is summed, with the slowest shard as wall time."""
    rs = sorted(results, key=lambda r: r["shard"])
    n = rs[0]["n_shards"]
    if [r["shard"] for r in rs] != list(range(n)):
        raise ValueError(f"expected shards 0..{n - 1}, got {[r['shard'] for r in rs]}")
    first = rs[0]["meta"]
    for r in rs[1:]:
        for k in ("model", "generation"):
            if r["meta"][k] != first[k]:
                raise ValueError(f"shard {r['shard']}: meta[{k!r}] differs from shard 0")
    comp = "".join(r["completions"] if r["completions"].endswith("\n") or not r["completions"]
                   else r["completions"] + "\n" for r in rs)
    t = [r["meta"]["timing"] for r in rs]
    secs = max(x["seconds"] for x in t)
    new = sum(x["new_tokens"] for x in t)
    meta = {**first, "timing": {
        "shards": n,
        "seconds": secs,  # wall time: the shards run in parallel
        "shard_seconds_sum": sum(x["seconds"] for x in t),
        "load_seconds": max(x["load_seconds"] for x in t),
        "prompt_tokens": sum(x["prompt_tokens"] for x in t),
        "new_tokens": new,
        "new_tokens_per_s": new / max(secs, 1e-9),
        "new_tokens_per_s_per_shard": [x["new_tokens_per_s"] for x in t],
        "problems": sum(x["problems"] for x in t),
    }}
    meta["generation"] = {**first["generation"], "sharding":
                          f"{n} containers, round robin over problems (row i -> shard i mod {n})"}
    return comp, meta


def _meta_num(meta: dict, key: str):
    v = meta.get(key)
    try:
        return float(v) if "." in str(v) or "e" in str(v).lower() else int(v)
    except (TypeError, ValueError):
        return v


def summarize(*, label: str, prep: dict, shards: dict, scores: list[dict], ppls: list[dict],
              bench: dict, draft: str, calls: list[dict], wall_s: float, gen_wall_s: float,
              settings: dict) -> dict:
    meta = prep.get("metadata", {})
    benches: dict = {}
    for s in scores:
        sc = s["scores"]
        st = sc.get("status_counts", {})
        merged = merge_shards(shards[(s["bench"], s["weights"])])[1]["timing"]
        benches.setdefault(s["bench"], {})[s["weights"]] = {
            "run_id": s["run_id"],
            "pass@1": sc.get("pass@1"),
            "passed": st.get("passed", 0),
            "n_problems": sc.get("n_problems_scored"),
            "n_problems_in_dataset": sc.get("n_problems_in_dataset"),
            "status_counts": st,
            "generation_wall_s": round(merged["seconds"], 1),
            "generation_shard_seconds_sum": round(merged["shard_seconds_sum"], 1),
            "new_tokens": merged["new_tokens"],
            "mean_new_tokens": merged["new_tokens"] / max(1, sc.get("n_problems_scored") or 1),
            "finish_reasons": s.get("finish_reasons", {}),
            "execution_seconds": s["execution"].get("seconds"),
            "execution_timeout_s": s["execution"].get("timeout_s"),
            "network": s["execution"].get("container_isolation"),
            "dataset_revision": s["dataset"].get("revision"),
            "problems_sha256": s["dataset"].get("problems_sha256"),
        }
    ppl = {p["weights"]: {"ppl": p["ppl"], "nll": p["nll"], "scored_tokens": p["scored_tokens"],
                          "window": p["window"], "tokens_fnv1a64": p.get("tokens_fnv1a64"),
                          "seconds": round(p["seconds"], 1), "threads": p.get("threads"),
                          "weights_desc": p.get("weights_desc")} for p in ppls}
    decode = {r["weights"]: {"decode_tokens_per_s": r["decode_tokens_per_s"],
                             "prefill_ms": r["prefill_ms"], "prompt_tokens": r["prompt_tokens"],
                             "new_tokens": r["new_tokens"], "batch": r["batch"],
                             "repeats": r["repeats"], "threads": r["threads"],
                             "weights_desc": r.get("weights_desc")}
              for r in bench["decode"]}
    files = prep.get("files", {})
    return {
        "schema": SCHEMA,
        "label": label,
        "final": bool(settings.get("final", False)),
        "date": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": prep.get("machine", {}).get("commit"),
        "checkpoint": {
            "source": prep["source"]["path"],
            "sha256": prep["source"]["sha256"],
            "step": _meta_num(meta, "ferrite_train.step"),
            "val_loss_at_save": _meta_num(meta, "ferrite_train.val_loss"),
            "best_val": _meta_num(meta, "ferrite_train.best_val"),
            "tokenizer_sha256": meta.get("ferrite_train.tokenizer_sha256"),
            "params": next((s["model"].get("params") for s in scores if s["model"].get("params")),
                           None),
            "config": next((s["model"].get("config") for s in scores if s["model"].get("config")),
                           None),
        },
        "files": files,
        "benchmarks": benches,
        "perplexity": ppl,
        "decode": decode,
        "speculative": bench.get("speculative") if draft else
        {"skipped": "no draft model trained with the Ember tokenizer (give --draft PATH)"},
        "machine": {"prepare": prep.get("machine"), "bench": bench.get("machine")},
        "settings": settings,
        "timing": {"wall_s": round(wall_s, 1), "until_generation_done_s": round(gen_wall_s, 1),
                   "prepare_s": round(prep.get("seconds", 0.0), 1)},
        "cost": {"calls": calls, "usd_estimated": round(sum(c["usd"] for c in calls), 4),
                 "note": "container seconds x CPU+memory rate; image builds not included"},
    }


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def _mib(n) -> str:
    return f"{n / 2**20:.1f} MiB" if isinstance(n, (int, float)) else "n/a"


def to_markdown(s: dict) -> str:
    c = s["checkpoint"]
    out = [f"# Ember release evaluation: {s['label']}", ""]
    if not s["final"]:
        out += ["> **Not the final model.** These numbers are for the checkpoint below, a "
                "mid-training checkpoint; they are a dry run of the release pipeline and must not "
                "be quoted as Ember's results.", ""]
    out += ["| | |", "|---|---|",
            f"| checkpoint | `{c['source']}` (sha256 `{c['sha256'][:8]}…{c['sha256'][-4:]}`) |",
            f"| step | {c['step']} |",
            f"| val loss recorded in the checkpoint | {c['val_loss_at_save']} |",
            f"| params | {c['params']:,} |" if isinstance(c["params"], int) else
            f"| params | {c['params']} |",
            f"| config | {c['config']} |",
            f"| code | `{s['code_commit']}` |",
            f"| date | {s['date']} |", ""]
    out += ["## Functional correctness (greedy pass@1)", "",
            "| benchmark | weights | pass@1 | passed / problems | status counts | finish reasons | "
            "generation wall | mean new tokens |",
            "|---|---|---:|---:|---|---|---:|---:|"]
    warn: list[str] = []
    for b, per in s["benchmarks"].items():
        for w, r in per.items():
            sc = ", ".join(f"{k} {v}" for k, v in sorted(r["status_counts"].items()))
            fr = ", ".join(f"{k} {v}" for k, v in sorted(r.get("finish_reasons", {}).items()))
            out.append(f"| {BENCH_NAMES.get(b, b)} | {w} | **{_pct(r['pass@1'])}** | "
                       f"{r['passed']} / {r['n_problems']} | {sc} | {fr} | "
                       f"{r['generation_wall_s']:.0f} s | {r['mean_new_tokens']:.1f} |")
            if r["mean_new_tokens"] < 5:
                warn.append(f"{BENCH_NAMES.get(b, b)} ({w}): the completions are almost empty "
                            f"(mean {r['mean_new_tokens']:.1f} new tokens), so the score says "
                            "little about the model; see the stripped-prompt row.")
    if warn:
        out += [""] + [f"> {x}" for x in warn]
    any_b = next((r for per in s["benchmarks"].values() for r in per.values()), None)
    if any_b:
        out += ["", f"Execution: one subprocess per program, {any_b['execution_timeout_s']:g} s "
                f"timeout, rlimits; {any_b['network']}."]
    out += ["", "## Validation perplexity", "",
            "| weights | file size | perplexity | mean NLL | scored tokens | seconds |",
            "|---|---:|---:|---:|---:|---:|"]
    files = s.get("files", {})
    for w, p in s["perplexity"].items():
        out.append(f"| {w} | {_mib(files.get(w, {}).get('bytes'))} | {p['ppl']:.4f} | "
                   f"{p['nll']:.5f} | {p['scored_tokens']:,} | {p['seconds']:.0f} |")
    st = s["settings"]
    out += ["", f"First {st['ppl_tokens']:,} tokens of the `{st['data']}` val split, consecutive "
            "windows of the model's context. Not the trainer's val set (100 random windows), so "
            "not directly comparable with the logged val loss.", "",
            "## Decode speed (CPU, batch 1, greedy)", "",
            "| weights | decode tokens/s | prefill (32 tokens) | threads | kernel |",
            "|---|---:|---:|---:|---|"]
    for w, d in s["decode"].items():
        out.append(f"| {w} | {d['decode_tokens_per_s']:.1f} | {d['prefill_ms']:.1f} ms | "
                   f"{d['threads']} | {d.get('weights_desc') or w} |")
    bm = (s["machine"].get("bench") or {}).get("cpu_model", "")
    out += ["", f"{st['bench_tokens']} new tokens, median of {st['bench_repeats']} after a warm-up, "
            f"on a Modal CPU container ({bm or 'CPU model not recorded'}). Shared cloud vCPUs: "
            "expect run-to-run variation; a laptop will differ.", ""]
    sp = s["speculative"]
    out += ["## Speculative decoding", "",
            (f"Skipped: {sp['skipped']}." if "skipped" in sp else
             "```\n" + sp.get("stdout", "").strip() + "\n```"), ""]
    t, cost = s["timing"], s["cost"]
    out += ["## Time and cost", "",
            f"End to end {t['wall_s'] / 60:.1f} min (prepare {t['prepare_s']:.0f} s; generation "
            f"done after {t['until_generation_done_s'] / 60:.1f} min). Estimated Modal cost "
            f"**${cost['usd_estimated']:.4f}** over {len(cost['calls'])} container calls "
            f"({cost['note']}).", ""]
    return "\n".join(out)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
