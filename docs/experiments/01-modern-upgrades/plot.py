"""Charts and the results table for experiment 01 (docs/experiments/01-modern-upgrades.md).

Dependency-free (standard library only):  python docs/experiments/01-modern-upgrades/plot.py
Reads data/<run>.log.csv and data/<run>.run.txt (copied there by run.ps1) and writes
loss-curves.svg and final-loss.svg next to this script, then prints the markdown results table.
Every number in the charts and the table comes from those files; nothing is typed in by hand.
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

BASELINES = ["baseline-s1337", "baseline-s1", "baseline-s2"]
# variant id -> (label, categorical slot colour). Fixed order, never cycled.
VARIANTS = {
    "rmsnorm": ("+RMSNorm", "#257de0"),
    "rope": ("+RoPE", "#f47230"),
    "swiglu": ("+SwiGLU", "#00b894"),
    "gqa": ("+GQA (2 kv heads)", "#f2a600"),
    "llama": ("all (Llama-style)", "#6a4ce2"),
}
BASE_INK, BAND = "#6e7781", "#d0d7de"
BG, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#eaeef2"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load(run: str):
    p = DATA / f"{run}.log.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    meta = {}
    rt = DATA / f"{run}.run.txt"
    if rt.exists():
        for line in rt.read_text().splitlines():
            k, _, v = line.partition(": ")
            meta[k] = v
    return {
        "step": [int(r["step"]) for r in rows],
        "val": [float(r["val_loss"]) for r in rows],
        "train": [float(r["train_loss"]) for r in rows],
        "tok_s": float(rows[-1]["tok_per_s"]),
        "elapsed": float(rows[-1]["elapsed_s"]),
        "meta": meta,
        "id": run,
    }


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{SANS}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{esc(s)}</text>')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{esc(title)}">\n<title>{esc(title)}</title>\n'
            f'<rect width="{w}" height="{h}" rx="10" fill="{BG}"/>\n' + "\n".join(body) + "\n</svg>\n")


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def panel(x0, y0, w, h, runs, base, s_lo, s_hi, v_lo, v_hi, title, label_ends):
    """One line panel: baseline seed band + mean, variant lines; returns svg elements."""
    out = []
    sx = lambda s: x0 + (s - s_lo) / (s_hi - s_lo) * w
    sy = lambda v: y0 + h - (v - v_lo) / (v_hi - v_lo) * h
    out.append(text(x0, y0 - 12, title, 14, INK, 600))
    for t in nice_ticks(v_lo, v_hi):
        out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
        out.append(text(x0 - 8, sy(t) + 4, f"{t:g}", 11, SOFT, anchor="end"))
    for t in nice_ticks(s_lo, s_hi, 5 if s_hi - s_lo > 1000 else 4):  # zoomed panel: ticks on checkpoint steps
        out.append(text(sx(t), y0 + h + 18, f"{int(t):,}", 11, SOFT, anchor="middle"))
    out.append(f'<line x1="{x0}" x2="{x0 + w}" y1="{y0 + h}" y2="{y0 + h}" stroke="{SOFT}"/>')
    out.append(text(x0 + w / 2, y0 + h + 36, "training step", 12, SOFT, anchor="middle"))

    def pts(steps, vals):
        return " ".join(f"{sx(s):.1f},{sy(min(max(v, v_lo), v_hi)):.1f}" for s, v in zip(steps, vals) if s_lo <= s <= s_hi)

    # baseline: min..max band over seeds, mean line
    steps = base[0]["step"]
    cols = list(zip(*[b["val"] for b in base]))
    lo, hi = [min(c) for c in cols], [max(c) for c in cols]
    mean = [statistics.mean(c) for c in cols]
    keep = [i for i, s in enumerate(steps) if s_lo <= s <= s_hi]
    poly = [f"{sx(steps[i]):.1f},{sy(min(max(hi[i], v_lo), v_hi)):.1f}" for i in keep]
    poly += [f"{sx(steps[i]):.1f},{sy(min(max(lo[i], v_lo), v_hi)):.1f}" for i in reversed(keep)]
    out.append(f'<polygon points="{" ".join(poly)}" fill="{BAND}" fill-opacity="0.7"/>')
    out.append(f'<polyline points="{pts(steps, mean)}" fill="none" stroke="{BASE_INK}" stroke-width="2" stroke-dasharray="5 3"/>')
    ends = [("GPT-2 baseline (3 seeds)", BASE_INK, mean[-1])]
    for rid, (label, color) in VARIANTS.items():
        r = runs.get(rid)
        if not r:
            continue
        out.append(f'<polyline points="{pts(r["step"], r["val"])}" fill="none" stroke="{color}" stroke-width="2" '
                   f'stroke-linejoin="round"/>')
        ends.append((label, color, r["val"][-1]))
    if label_ends:  # direct labels at the right end, nudged apart so they never overlap
        ends.sort(key=lambda e: -e[2])
        ys, last = [], -1e9
        for _, _, v in ends:
            y = max(sy(v) + 4, last + 15)
            ys.append(y)
            last = y
        overflow = ys[-1] - (y0 + h + 4)  # keep the stack inside the panel: shift it up if needed
        if overflow > 0:
            ys = [y - overflow for y in ys]
            for i in range(len(ys) - 2, -1, -1):  # and re-space upwards
                ys[i] = min(ys[i], ys[i + 1] - 15)
        for (label, color, v), y in zip(ends, ys):
            out.append(f'<line x1="{x0 + w + 2}" x2="{x0 + w + 10}" y1="{sy(v):.1f}" y2="{y - 4:.1f}" stroke="{color}"/>')
            out.append(f'<rect x="{x0 + w + 12}" y="{y - 9:.1f}" width="10" height="3" fill="{color}"/>')
            out.append(text(x0 + w + 26, y, f"{label}  {v:.4f}", 11.5, INK))
    return out


def loss_curves(runs, base):
    w, h = 1000, 450
    body = [text(24, 30, "Validation loss (character-level, django docs), every variant vs the GPT-2 baseline", 16, INK, 600),
            text(24, 50, "Shaded: min-max of the baseline over 3 init seeds; dashed: their mean. Same data order, steps and LR schedule for every run.", 12, SOFT)]
    allv = [v for r in list(runs.values()) + base for v in r["val"]]
    last = base[0]["step"][-1]
    body += panel(70, 95, 330, 270, runs, base, 0, last, 1.0, max(allv) + 0.05, "whole run", False)
    late = [v for r in list(runs.values()) + base for s, v in zip(r["step"], r["val"]) if s >= last - 1000]
    body += panel(480, 95, 330, 270, runs, base, max(last - 1000, 0), last, min(late) - 0.01, max(late) + 0.01,
                  "last 1,000 steps (zoomed)", True)
    body.append(text(24, h - 12, "Left panel uses the same colours as the labelled right panel. "
                     "loss = mean cross-entropy in nats per character on a fixed 16,384-character validation set", 11, SOFT))
    (HERE / "loss-curves.svg").write_text(svg(w, h, body, "Validation loss curves of experiment 01"), encoding="utf-8")


def final_dots(runs, base):
    rows = [(f"GPT-2 baseline, seed {b['meta'].get('init_seed', '?')}", BASE_INK, b["val"][-1]) for b in base]
    rows += [(VARIANTS[k][0], VARIANTS[k][1], runs[k]["val"][-1]) for k in VARIANTS if k in runs]
    w, row_h, top, left, pw = 860, 30, 84, 230, 440
    h = top + row_h * len(rows) + 52
    vals = [v for _, _, v in rows]
    lo, hi = min(vals) - 0.01, max(vals) + 0.01
    sx = lambda v: left + (v - lo) / (hi - lo) * pw
    bl = [b["val"][-1] for b in base]
    mean = statistics.mean(bl)
    body = [text(24, 30, f"Final validation loss at step {base[0]['step'][-1]:,} (lower is better)", 16, INK, 600),
            text(24, 50, "Grey band: min-max of the GPT-2 baseline over 3 init seeds; dashed line: their mean. "
                         "Right column: final loss and its difference from that mean.", 12, SOFT)]
    body.append(f'<rect x="{sx(min(bl)):.1f}" y="{top - 14}" width="{max(sx(max(bl)) - sx(min(bl)), 1.5):.1f}" '
                f'height="{row_h * len(rows) + 4}" fill="{BAND}" fill-opacity="0.7"/>')
    for t in nice_ticks(lo, hi, 5):
        body.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top - 14}" y2="{top + row_h * len(rows) - 6}" stroke="{GRID}"/>')
        body.append(text(sx(t), top + row_h * len(rows) + 12, f"{t:g}", 11, SOFT, anchor="middle"))
    body.append(f'<line x1="{sx(mean):.1f}" x2="{sx(mean):.1f}" y1="{top - 14}" y2="{top + row_h * len(rows) - 10}" '
                f'stroke="{BASE_INK}" stroke-dasharray="4 3"/>')
    for i, (label, color, v) in enumerate(rows):
        y = top + i * row_h
        body.append(text(left - 14, y + 4, label, 12.5, INK, anchor="end"))
        body.append(f'<circle cx="{sx(v):.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{BG}" stroke-width="2"/>')
        body.append(text(left + pw + 14, y + 4, f"{v:.4f}", 12, INK))
        body.append(text(left + pw + 70, y + 4, f"({v - mean:+.4f})", 12, SOFT))
    body.append(text(left + pw / 2, h - 14, "validation loss (nats per character)", 12, SOFT, anchor="middle"))
    (HERE / "final-loss.svg").write_text(svg(w, h, body, "Final validation loss per run, experiment 01"), encoding="utf-8")


def table(runs, base):
    """Markdown results table. tok/s and wall time are deliberately left out: the runs shared a
    throttled CPU in up to 3 concurrent lanes, and elapsed_s restarts at every resume."""
    bl = [b["val"][-1] for b in base]
    mean, spread = statistics.mean(bl), max(bl) - min(bl)
    sd = statistics.stdev(bl) if len(bl) > 1 else 0.0
    ref = int(base[0]["meta"].get("params", 0))
    print("| run id | variant | params (vs GPT-2) | MLP hidden | final val loss | Δ vs baseline mean | Δ / baseline sd | best val (step) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    allr = [(b["id"], f"GPT-2 baseline (seed {b['meta'].get('init_seed', '?')})", b) for b in base]
    allr += [(k, VARIANTS[k][0], runs[k]) for k in VARIANTS if k in runs]
    for rid, label, r in allr:
        m = r["meta"]
        p = int(m.get("params", 0))
        d = r["val"][-1] - mean
        i = min(range(len(r["val"])), key=lambda j: r["val"][j])
        print(f"| `a01/{rid}` | {label} | {p:,} ({(p - ref) / ref * 100:+.2f}%) | {m.get('mlp_hidden', '?')} | "
              f"{r['val'][-1]:.4f} | {d:+.4f} | {d / sd if sd else float('nan'):+.1f} | {r['val'][i]:.4f} ({r['step'][i]:,}) |")
    print(f"\nbaseline final val (n={len(bl)}): " + ", ".join(f"{v:.5f}" for v in bl))
    print(f"mean {mean:.5f}, sample sd {sd:.5f}, min {min(bl):.5f}, max {max(bl):.5f}, min-max spread {spread:.5f}")
    print("\nvariant: final val, delta vs mean, distance beyond the baseline min-max range (negative = below min)")
    for k in VARIANTS:
        if k not in runs:
            continue
        v = runs[k]["val"][-1]
        out = v - min(bl) if v < min(bl) else (v - max(bl) if v > max(bl) else 0.0)
        print(f"  {k:8s} {v:.5f}  {v - mean:+.5f}  ({(v - mean) / sd:+.1f} sd)  beyond range: {out:+.5f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the table uses Δ; Windows consoles default to cp1252
    base = [r for r in (load(b) for b in BASELINES) if r]
    runs = {k: r for k in VARIANTS if (r := load(k))}
    if not base:
        raise SystemExit("no baseline logs in data/ yet")
    n = min(len(r["step"]) for r in base)
    for r in base:  # align the band on the shortest baseline (all are the same length when finished)
        for k in ("step", "val", "train"):
            r[k] = r[k][:n]
    loss_curves(runs, base)
    final_dots(runs, base)
    table(runs, base)


if __name__ == "__main__":
    main()
