"""Sanity-check every golden file against GOLDEN_FORMAT.md and re-verify its numbers.

For each reference/golden/*.safetensors:
  * metadata has op, params (valid JSON), atol, rtol, torch_version, seed;
  * out and grad_out exist and have the same shape; scalars are [1];
  * every float input (inN / p.*) has a gradient (grad_inN / grad.p.*) of the same shape,
    integer-like inputs (token ids) have none and hold integer values;
  * forward + backward are recomputed in float32 from the stored inputs with ferrite_ref and must
    match the stored tensors within the file's own atol/rtol.
Prints a summary table and exits non-zero on any failure.
"""

import json
import os
import sys

import torch
from safetensors import safe_open

import ferrite_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden")
INT_INPUTS = {"embedding": {"in0"}, "cross_entropy": {"in1"}, "cross_entropy_masked": {"in1"},
              "gpt_tiny": {"in0", "in1"}, "llama_tiny": {"in0", "in1"},
              "index_select": {"in1"}, "gather": {"in1"}}
REQUIRED_META = ("op", "params", "atol", "rtol", "torch_version", "seed")


def forward(op, t, prm):
    if op == "add":
        return R.add(t["in0"], t["in1"])
    if op == "mul":
        return R.mul(t["in0"], t["in1"])
    if op == "matmul":
        return R.matmul(t["in0"], t["in1"])
    if op == "transpose":
        return R.transpose(t["in0"], prm["dim0"], prm["dim1"])
    if op == "reshape":
        return R.reshape(t["in0"], prm["shape"])
    if op == "sum":
        return R.sum_all(t["in0"])
    if op == "mean":
        return R.mean_all(t["in0"])
    if op == "softmax":
        return R.softmax(t["in0"])
    if op == "gelu":
        return R.gelu(t["in0"])
    if op == "layernorm":
        return R.layernorm(t["in0"], t["in1"], t["in2"], prm["eps"])
    if op == "embedding":
        return R.embedding(t["in0"], t["in1"])
    if op == "cross_entropy":
        return R.cross_entropy(t["in0"], t["in1"])
    if op == "cross_entropy_masked":
        return R.cross_entropy_masked(t["in0"], t["in1"], prm["ignore_index"])
    if op == "causal_attention":
        return R.causal_attention(t["in0"], t["in1"], t["in2"])
    if op == "gpt_block":
        return R.gpt_block(t["in0"], t, prm["prefix"], prm["n_head"], prm["eps"])
    if op == "gpt_tiny":
        loss, _ = R.gpt_loss(t["in0"], t["in1"], t, prm["n_layer"], prm["n_head"], prm["eps"])
        return loss
    if op == "rmsnorm":
        return R.rmsnorm(t["in0"], t["in1"], prm["eps"])
    if op == "silu":
        return R.silu(t["in0"])
    if op == "rope":
        return R.rope(t["in0"], prm["base"], prm["pos0"])
    if op == "repeat_interleave":
        return R.repeat_interleave(t["in0"], prm["dim"], prm["reps"])
    if op == "gqa_attention":
        return R.gqa_attention(t["in0"], t["in1"], t["in2"], prm["base"])
    if op == "sub":
        return R.sub(t["in0"], t["in1"])
    if op == "div":
        return R.div(t["in0"], t["in1"])
    if op == "matmul_t":
        return R.matmul_t(t["in0"], t["in1"])
    if op in ("sum_dim", "mean_dim", "max_dim"):
        f = {"sum_dim": R.sum_dim, "mean_dim": R.mean_dim, "max_dim": R.max_dim}[op]
        return f(t["in0"], prm["dim"], prm["keepdim"])
    if op in R.UNARY:
        return R.UNARY[op](t["in0"])
    if op == "concat":
        return R.concat([t[f"in{i}"] for i in range(prm["n_inputs"])], prm["dim"])
    if op == "index_select":
        return R.index_select(t["in0"], prm["dim"], t["in1"])
    if op == "gather":
        return R.gather(t["in0"], prm["dim"], t["in1"])
    if op == "llama_tiny":
        loss, _ = R.llama_loss(t["in0"], t["in1"], t, prm["n_layer"], prm["n_head"], prm["n_kv_head"], prm["eps"])
        return loss
    raise ValueError(op)


def check(path):
    problems = []
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        data = {k: f.get_tensor(k) for k in f.keys()}
    for k in REQUIRED_META:
        if k not in meta:
            problems.append(f"missing metadata {k}")
    op = meta.get("op", "?")
    prm = json.loads(meta.get("params", "{}"))
    atol, rtol = float(meta.get("atol", "0")), float(meta.get("rtol", "0"))
    for k, v in data.items():
        if v.dtype != torch.float32:
            problems.append(f"{k} dtype {v.dtype}")
    if "out" not in data or "grad_out" not in data:
        problems.append("missing out/grad_out")
        return op, data, problems, 0.0
    if data["out"].shape != data["grad_out"].shape:
        problems.append("grad_out shape != out shape")
    if data["out"].dim() == 0:
        problems.append("scalar stored with shape [] (must be [1])")

    inputs = [k for k in data if k.startswith("in") or k.startswith("p.")]
    ints = INT_INPUTS.get(op, set())
    for k in inputs:
        g = "grad_" + k if k.startswith("in") else "grad." + k
        if k in ints:
            if g in data:
                problems.append(f"{k} is integer-like but has {g}")
            if not torch.equal(data[k], data[k].round()):
                problems.append(f"{k} is not integer-valued")
        elif g not in data:
            problems.append(f"missing {g}")
        elif data[g].shape != data[k].shape:
            problems.append(f"{g} shape {list(data[g].shape)} != {k} {list(data[k].shape)}")

    # recompute in float32 and compare with the file's own tolerance
    t = {}
    for k in inputs:
        x = data[k].clone()
        if k not in ints:
            x.requires_grad_(True)
        t[k] = x
    out = forward(op, t, prm)
    worst = 0.0
    want = [k for k in inputs if k not in ints]
    grads = torch.autograd.grad(out, [t[k] for k in want], grad_outputs=data["grad_out"])
    pairs = [("out", out)] + [("grad_" + k if k.startswith("in") else "grad." + k, g) for k, g in zip(want, grads)]
    for name, got in pairs:
        ref = data[name]
        excess = ((got.detach() - ref).abs() - (atol + rtol * ref.abs())).max().item()
        worst = max(worst, (got.detach() - ref).abs().max().item())
        if excess > 0:
            problems.append(f"{name} recompute mismatch beyond tolerance")
    return op, data, problems, worst


def main():
    files = sorted(f for f in os.listdir(GOLDEN) if f.endswith(".safetensors"))
    total, bad = 0, 0
    print(f"{'case':28} {'op':17} {'#tensors':>8} {'out shape':>14} {'atol':>10} {'rtol':>10} {'recompute':>10}  status")
    for fn in files:
        path = os.path.join(GOLDEN, fn)
        total += os.path.getsize(path)
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        if "op" not in meta:  # not an op case (gpt2_124m_logits.safetensors: checked by gpt2_weights.rs)
            print(f"{fn[:-12]:28} {'-':17} {'':8} {'':>14} {'':>10} {'':>10} {'':>10}  skipped (no op)")
            continue
        op, data, problems, worst = check(path)
        shape = str(list(data["out"].shape)) if "out" in data else "-"
        status = "ok" if not problems else "FAIL: " + "; ".join(problems)
        bad += bool(problems)
        print(f"{fn[:-12]:28} {op:17} {len(data):8d} {shape:>14} {meta['atol']:>10} {meta['rtol']:>10} {worst:10.2e}  {status}")
    bad += check_manifest(files)
    print(f"{len(files)} files, {total} bytes ({total / 1024:.1f} KiB), {bad} failing")
    sys.exit(1 if bad else 0)


def check_manifest(files):
    """MANIFEST.txt (written by make_golden.py) must list exactly the op files present, with their ops."""
    path = os.path.join(GOLDEN, "MANIFEST.txt")
    if not os.path.exists(path):
        print("FAIL: golden/MANIFEST.txt missing (run make_golden.py)")
        return 1
    listed = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                case, op = line.split()
                listed[case] = op
    present = {}
    for fn in files:
        with safe_open(os.path.join(GOLDEN, fn), framework="pt") as f:
            op = (f.metadata() or {}).get("op")
        if op:
            present[fn[: -len(".safetensors")]] = op
    if listed != present:
        missing = sorted(set(listed) - set(present))
        extra = sorted(set(present) - set(listed))
        wrong = sorted(c for c in set(listed) & set(present) if listed[c] != present[c])
        print(f"FAIL: MANIFEST.txt mismatch: listed-but-missing {missing}, unlisted {extra}, wrong op {wrong}")
        return 1
    print(f"MANIFEST.txt lists all {len(listed)} op files")
    return 0


if __name__ == "__main__":
    main()
