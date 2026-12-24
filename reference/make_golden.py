"""Generate the golden test files for ferrite-core (contract: GOLDEN_FORMAT.md).

For every case:
  1. inputs are drawn in float64 from a per-case seeded generator, then rounded to float32. The SAME
     float32 values (upcast exactly) feed the float64 run, so the two runs differ only in arithmetic.
  2. forward + backward run in float32 (what is stored, and what the Rust engine computes) and in float64.
  3. the max |f32 - f64| error of every stored output/gradient is recorded in the metadata, and the
     suggested atol/rtol are 10x the observed f32 error, with floors (atol 1e-6, rtol 1e-5).
  4. each explicit implementation is cross-checked in float64 against the torch built-in
     (F.softmax, F.layer_norm, F.gelu(tanh), F.cross_entropy (also with ignore_index), F.embedding,
     F.scaled_dot_product_attention,
     F.rms_norm, F.silu, torch.repeat_interleave, SDPA with enable_gqa); RoPE against its complex-number form.

Run:  .venv\\Scripts\\python.exe make_golden.py
"""

import json
import math
import os
import struct
import zlib

import torch
import torch.nn.functional as F

import ferrite_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "golden")
BASE_SEED = 1234
ATOL_FLOOR = 1e-6
RTOL_FLOOR = 1e-5
SAFETY = 10.0

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def case_seed(name):
    return BASE_SEED + zlib.crc32(name.encode())


class Gen:
    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)

    def randn(self, *shape, scale=1.0, offset=0.0):
        return torch.randn(*shape, generator=self.g, dtype=torch.float64) * scale + offset

    def ids(self, high, *shape):
        return torch.randint(0, high, shape, generator=self.g).to(torch.float64)


def f32_round(t):
    """Round to the float32 grid but keep float64 dtype (so both runs see identical values)."""
    return t.to(torch.float32).to(torch.float64)


def errors(a32, a64):
    a32 = a32.detach().to(torch.float64)
    a64 = a64.detach()
    d = (a32 - a64).abs()
    abs_err = d.max().item() if d.numel() else 0.0
    ref = a64.abs()
    big = ref > 1e-2 * max(ref.max().item(), 1e-30)  # ignore near-zero elements for relative error
    rel_err = (d[big] / ref[big]).max().item() if big.any() else 0.0
    return abs_err, rel_err


def run(fn, inputs, dtype, grad_out):
    """inputs: list of (name, tensor64, requires_grad). Returns (out, aux, grads dict)."""
    t = {}
    for name, x, rg in inputs:
        y = x.to(dtype).clone()
        if rg:
            y.requires_grad_(True)
        t[name] = y
    res = fn(t)
    out, aux = (res if isinstance(res, tuple) else (res, {}))
    want = [n for n, _, rg in inputs if rg]
    grads = torch.autograd.grad(out, [t[n] for n in want], grad_outputs=grad_out.to(dtype))
    return out, aux, dict(zip(want, grads))


def grad_name(n):
    return "grad_" + n if n.startswith("in") else "grad." + n


def save_deterministic(tensors, path, meta):
    """Write a standard safetensors file with a byte-stable header.

    safetensors.save_file serialises __metadata__ from a Rust HashMap, so key order (and therefore the file
    bytes) changes between runs. Committed golden files should only change when their numbers change, so the
    header is written here with sorted keys, tensors laid out in name order, and the header padded with spaces
    to an 8-byte boundary (as the reference writer does). check_golden.py reads them back with safetensors.
    """
    header = {"__metadata__": dict(sorted(meta.items()))}
    blobs, offset = [], 0
    for name in sorted(tensors):
        t = tensors[name]
        assert t.dtype == torch.float32 and t.is_contiguous()
        raw = t.numpy().astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for raw in blobs:
            f.write(raw)


SUMMARY = []


def make_case(name, op, inputs, fn, params=None, builtin=None, grad_out=None, notes=None):
    params = params or {}
    inputs = [(n, f32_round(x), rg) for n, x, rg in inputs]
    gen = Gen(case_seed(name) + 1)

    # forward once to learn the output shape for grad_out
    with torch.no_grad():
        probe = fn({n: x for n, x, _ in inputs})
        probe = probe[0] if isinstance(probe, tuple) else probe
    if grad_out is None:
        grad_out = f32_round(gen.randn(*probe.shape))
    else:
        grad_out = f32_round(grad_out.to(torch.float64))

    out32, aux32, grads32 = run(fn, inputs, torch.float32, grad_out)
    out64, aux64, grads64 = run(fn, inputs, torch.float64, grad_out)

    if builtin is not None:  # explicit implementation vs torch built-in, in float64
        with torch.no_grad():
            ref = builtin({n: x for n, x, _ in inputs})
            mine = fn({n: x for n, x, _ in inputs})
            mine = mine[0] if isinstance(mine, tuple) else mine
            d = (ref - mine).abs().max().item()
            assert d < 1e-10, f"{name}: explicit impl differs from torch built-in by {d}"

    tensors, err = {}, {}
    for n, x, _ in inputs:
        tensors[n] = x.to(torch.float32)
    tensors["out"] = out32.detach()
    err["out"] = errors(out32, out64)
    tensors["grad_out"] = grad_out.to(torch.float32)
    for n in grads32:
        tensors[grad_name(n)] = grads32[n]
        err[grad_name(n)] = errors(grads32[n], grads64[n])
    for n in aux32:
        tensors[n] = aux32[n].detach()
        err[n] = errors(aux32[n], aux64[n])

    max_abs = max(e[0] for e in err.values())
    max_rel = max(e[1] for e in err.values())
    tol = {k: {"atol": max(SAFETY * a, ATOL_FLOOR), "rtol": max(SAFETY * r, RTOL_FLOOR)} for k, (a, r) in err.items()}
    meta = {
        "op": op,
        "params": json.dumps(params),
        "atol": f"{max(SAFETY * max_abs, ATOL_FLOOR):.3e}",
        "rtol": f"{max(SAFETY * max_rel, RTOL_FLOOR):.3e}",
        "torch_version": torch.__version__,
        "seed": str(case_seed(name)),
        "f32_vs_f64": json.dumps({k: {"max_abs": a, "max_rel": r} for k, (a, r) in err.items()}),
        "tolerances": json.dumps(tol),
        "tolerance_rule": f"atol=max({SAFETY:g}*max_abs_f32_err,{ATOL_FLOOR:g}); rtol=max({SAFETY:g}*max_rel_f32_err,{RTOL_FLOOR:g}); pass if |a-b| <= atol + rtol*|b|",
    }
    if notes:
        meta["notes"] = notes
    tensors = {k: v.detach().clone().contiguous() for k, v in tensors.items()}  # clone: grads may alias
    path = os.path.join(OUT_DIR, f"{name}.safetensors")
    save_deterministic(tensors, path, meta)
    SUMMARY.append((name, op, max_abs, max_rel, meta["atol"], meta["rtol"], os.path.getsize(path)))


def ab(a, b):
    return [("in0", a, True), ("in1", b, True)]


# ----------------------------------------------------------------------------- cases

def elementwise_cases():
    for op, f in (("add", R.add), ("mul", R.mul)):
        for tag, sa, sb in (("same", [2, 3, 4], [2, 3, 4]),
                            ("bcast_c", [2, 3, 4], [4]),
                            ("odd_bcast2", [3, 5, 7], [5, 7]),
                            ("btc_c", [2, 8, 16], [16])):
            name = f"{op}_{tag}"
            g = Gen(case_seed(name))
            make_case(name, op, ab(g.randn(*sa), g.randn(*sb)), lambda t, f=f: f(t["in0"], t["in1"]))


def matmul_cases():
    specs = [
        ("2d", [4, 5], [5, 3]),
        ("odd_2d", [7, 13], [13, 11]),
        ("batched_b2d", [2, 3, 5], [5, 7]),
        ("batched_b3d", [3, 5, 7], [3, 7, 9]),
        ("4d_attn", [2, 2, 4, 3], [2, 2, 3, 4]),
        ("wide_k", [8, 256], [256, 16]),
    ]
    for tag, sa, sb in specs:
        name = f"matmul_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "matmul", ab(g.randn(*sa), g.randn(*sb)), lambda t: R.matmul(t["in0"], t["in1"]))


def shape_cases():
    for name, shape, d0, d1 in (("transpose_3d_12", [2, 3, 4], 1, 2),
                                ("transpose_4d_12", [2, 3, 4, 5], 1, 2),
                                ("transpose_odd_02", [3, 5, 7], 0, 2),
                                ("transpose_4d_23", [2, 2, 3, 5], 2, 3)):
        g = Gen(case_seed(name))
        make_case(name, "transpose", [("in0", g.randn(*shape), True)],
                  lambda t, d0=d0, d1=d1: R.transpose(t["in0"], d0, d1), params={"dim0": d0, "dim1": d1})
    for name, shape, new in (("reshape_merge", [2, 3, 4], [6, 4]),
                             ("reshape_heads", [2, 5, 12], [2, 5, 3, 4]),
                             ("reshape_flat_odd", [3, 5, 7], [105])):
        g = Gen(case_seed(name))
        make_case(name, "reshape", [("in0", g.randn(*shape), True)],
                  lambda t, new=new: R.reshape(t["in0"], new), params={"shape": new})


def reduction_cases():
    for op, f in (("sum", R.sum_all), ("mean", R.mean_all)):
        for tag, shape, scale in (("small", [2, 3], 1.0), ("odd", [3, 5, 7], 1.0), ("big", [64, 65], 3.0)):
            name = f"{op}_{tag}"
            g = Gen(case_seed(name))
            make_case(name, op, [("in0", g.randn(*shape, scale=scale), True)], lambda t, f=f: f(t["in0"]))


def softmax_cases():
    for tag, shape, scale, offset in (("small", [4, 8], 1.0, 0.0),
                                      ("odd", [3, 5, 7], 2.0, 0.0),
                                      ("large_logits", [2, 3, 16], 50.0, 0.0),
                                      ("large_offset", [4, 10], 1.0, 1000.0)):
        name = f"softmax_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "softmax", [("in0", g.randn(*shape, scale=scale, offset=offset), True)],
                  lambda t: R.softmax(t["in0"]), builtin=lambda t: F.softmax(t["in0"], dim=-1))


def gelu_cases():
    for tag, shape, scale in (("odd", [3, 5, 7], 1.0), ("wide_range", [4, 64], 4.0)):
        name = f"gelu_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "gelu", [("in0", g.randn(*shape, scale=scale), True)],
                  lambda t: R.gelu(t["in0"]), builtin=lambda t: F.gelu(t["in0"], approximate="tanh"))


def layernorm_cases():
    eps = 1e-5
    for tag, shape, scale, offset in (("small", [2, 3, 8], 1.0, 0.0),
                                      ("odd", [3, 5, 7], 2.0, 0.5),
                                      ("near_constant", [4, 16], 1e-3, 3.0),
                                      ("large_offset", [2, 4, 32], 1.0, 100.0)):
        name = f"layernorm_{tag}"
        g = Gen(case_seed(name))
        C = shape[-1]
        inputs = [("in0", g.randn(*shape, scale=scale, offset=offset), True),
                  ("in1", g.randn(C, scale=0.2, offset=1.0), True),
                  ("in2", g.randn(C, scale=0.2), True)]
        make_case(name, "layernorm", inputs, lambda t: R.layernorm(t["in0"], t["in1"], t["in2"], eps),
                  params={"eps": eps},
                  builtin=lambda t: F.layer_norm(t["in0"], (t["in0"].shape[-1],), t["in1"], t["in2"], eps))


def embedding_cases():
    for tag, (B, T), V, C in (("small", (2, 5), 11, 6), ("gpt_tiny_shape", (2, 8), 37, 16)):
        name = f"embedding_{tag}"
        g = Gen(case_seed(name))
        ids = g.ids(V, B, T)
        ids[0, 0] = ids[0, 1] = ids[1, -1] = 3.0  # guarantee repeated ids so grads must accumulate
        make_case(name, "embedding", [("in0", ids, False), ("in1", g.randn(V, C), True)],
                  lambda t: R.embedding(t["in0"], t["in1"]),
                  builtin=lambda t: F.embedding(t["in0"].long(), t["in1"]),
                  notes="in0 holds integer token ids stored as F32; no gradient for in0")


def cross_entropy_cases():
    for tag, N, V, scale in (("small", 6, 10, 1.0), ("odd", 5, 37, 2.0), ("large_logits", 8, 11, 50.0)):
        name = f"cross_entropy_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "cross_entropy", [("in0", g.randn(N, V, scale=scale), True), ("in1", g.ids(V, N), False)],
                  lambda t: R.cross_entropy(t["in0"], t["in1"]),
                  builtin=lambda t: F.cross_entropy(t["in0"], t["in1"].long()).reshape(1),
                  notes="in1 holds integer class ids stored as F32; no gradient for in1; reduction=mean")


IGNORE_INDEX = -100  # PyTorch's default; ferrite-core's tests map it to usize::MAX


def cross_entropy_masked_cases():
    for tag, N, V, scale, ignored in (("mixed", 8, 11, 1.0, (1, 4, 5)),
                                      ("all_but_one", 6, 7, 2.0, (0, 1, 2, 4, 5)),
                                      ("large_logits", 8, 13, 50.0, (0, 2, 7))):
        name = f"cross_entropy_masked_{tag}"
        g = Gen(case_seed(name))
        logits = g.randn(N, V, scale=scale)
        targets = g.ids(V, N)
        targets[list(ignored)] = float(IGNORE_INDEX)
        make_case(name, "cross_entropy_masked", [("in0", logits, True), ("in1", targets, False)],
                  lambda t: R.cross_entropy_masked(t["in0"], t["in1"], IGNORE_INDEX),
                  params={"ignore_index": IGNORE_INDEX, "reduction": "mean over non-ignored rows"},
                  builtin=lambda t: F.cross_entropy(t["in0"], t["in1"].long(), ignore_index=IGNORE_INDEX).reshape(1),
                  notes=f"in1 holds integer class ids stored as F32, {IGNORE_INDEX} = ignored; no gradient for in1; "
                        "ignored rows have an exactly-zero gradient")


def attention_cases():
    for tag, shape in (("tiny", [1, 1, 4, 3]), ("small", [2, 2, 5, 4]), ("odd", [2, 3, 7, 8])):
        name = f"causal_attention_{tag}"
        g = Gen(case_seed(name))
        inputs = [(n, g.randn(*shape), True) for n in ("in0", "in1", "in2")]
        make_case(name, "causal_attention", inputs, lambda t: R.causal_attention(t["in0"], t["in1"], t["in2"]),
                  params={"scale": "1/sqrt(D)", "mask": "causal, -inf above diagonal"},
                  builtin=lambda t: F.scaled_dot_product_attention(t["in0"], t["in1"], t["in2"], is_causal=True))


def rmsnorm_cases():
    eps = 1e-5
    for tag, shape, scale, offset in (("small", [2, 3, 8], 1.0, 0.0),
                                      ("odd", [3, 5, 7], 2.0, 0.5),
                                      ("tiny_values", [4, 16], 1e-3, 0.0)):  # rms ~ sqrt(eps): eps matters
        name = f"rmsnorm_{tag}"
        g = Gen(case_seed(name))
        C = shape[-1]
        inputs = [("in0", g.randn(*shape, scale=scale, offset=offset), True),
                  ("in1", g.randn(C, scale=0.2, offset=1.0), True)]
        make_case(name, "rmsnorm", inputs, lambda t: R.rmsnorm(t["in0"], t["in1"], eps),
                  params={"eps": eps},
                  builtin=lambda t: F.rms_norm(t["in0"], (t["in0"].shape[-1],), t["in1"], eps))


def silu_cases():
    for tag, shape, scale in (("odd", [3, 5, 7], 1.0), ("wide_range", [4, 64], 6.0)):
        name = f"silu_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "silu", [("in0", g.randn(*shape, scale=scale), True)],
                  lambda t: R.silu(t["in0"]), builtin=lambda t: F.silu(t["in0"]))


def rope_cases():
    for tag, shape, base, pos0 in (("heads", [1, 2, 5, 8], 10000.0, 0),
                                   ("odd_pos0", [2, 3, 7, 6], 10000.0, 13),  # a KV-cache decode offset
                                   ("base100_3d", [2, 4, 16], 100.0, 3)):
        name = f"rope_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "rope", [("in0", g.randn(*shape), True)],
                  lambda t, b=base, p=pos0: R.rope(t["in0"], b, p),
                  params={"base": base, "pos0": pos0, "convention": "rotate-half (GPT-NeoX/Llama), angle (pos0+t)*base^(-2i/D), tables in float64"},
                  builtin=lambda t, b=base, p=pos0: R.rope_complex(t["in0"], b, p))


def repeat_cases():
    for tag, shape, dim, reps in (("kv_heads", [2, 2, 3, 4], 1, 2),
                                  ("mqa", [1, 1, 5, 6], 1, 4),
                                  ("last_dim", [3, 2], 1, 3)):
        name = f"repeat_interleave_{tag}"
        g = Gen(case_seed(name))
        make_case(name, "repeat_interleave", [("in0", g.randn(*shape), True)],
                  lambda t, d=dim, r=reps: R.repeat_interleave(t["in0"], d, r), params={"dim": dim, "reps": reps},
                  builtin=lambda t, d=dim, r=reps: torch.repeat_interleave(t["in0"], r, dim=d))


def gqa_attention_cases():
    for tag, B, H, KV, T, D in (("group2", 2, 4, 2, 5, 8), ("mqa", 1, 4, 1, 6, 4), ("group3_odd", 1, 6, 2, 7, 6)):
        name = f"gqa_attention_{tag}"
        g = Gen(case_seed(name))
        inputs = [("in0", g.randn(B, H, T, D), True), ("in1", g.randn(B, KV, T, D), True), ("in2", g.randn(B, KV, T, D), True)]
        make_case(name, "gqa_attention", inputs, lambda t: R.gqa_attention(t["in0"], t["in1"], t["in2"]),
                  params={"base": 10000.0, "scale": "1/sqrt(D)", "rope": "on q and k (before repeat)", "group": "query head i uses kv head i // (H/KV)"},
                  builtin=lambda t: F.scaled_dot_product_attention(R.rope_complex(t["in0"]), R.rope_complex(t["in1"]), t["in2"],
                                                                   is_causal=True, enable_gqa=True))


def init_params(g, shapes):
    p = {}
    for n, s in shapes.items():
        if n.endswith(".w") and len(s) == 2:  # linear [in, out]
            p[n] = g.randn(*s, scale=1.0 / math.sqrt(s[0]))
        elif n.endswith("ln1.w") or n.endswith("ln2.w") or n == "p.lnf.w":
            p[n] = g.randn(*s, scale=0.1, offset=1.0)
        elif n == "p.wte":
            p[n] = g.randn(*s, scale=0.5)
        elif n == "p.wpe":
            p[n] = g.randn(*s, scale=0.1)
        else:  # biases
            p[n] = g.randn(*s, scale=0.1)
    return p


ORIENTATION = "all Linear weights stored [in,out] and applied as y = x @ W + b (HF GPT-2 Conv1D orientation; NOT torch nn.Linear [out,in])"


def gpt_block_case():
    name = "gpt_block"
    B, T, C, H, eps = 2, 5, 16, 2, 1e-5
    g = Gen(case_seed(name))
    shapes = {f"p.h0.{s}": f(C) for s, f in R.BLOCK_PARAM_SHAPES.items()}
    p = init_params(g, shapes)
    inputs = [("in0", g.randn(B, T, C), True)] + [(n, x, True) for n, x in p.items()]
    make_case(name, "gpt_block", inputs, lambda t: R.gpt_block(t["in0"], t, "p.h0.", H, eps),
              params={"B": B, "T": T, "C": C, "n_head": H, "eps": eps, "prefix": "p.h0.",
                      "orientation": ORIENTATION, "qkv_split": "q|k|v along last dim, head j = cols j*D:(j+1)*D"})


def gpt_tiny_case():
    name = "gpt_tiny"
    V, ctx, C, H, L, B, eps = 37, 8, 16, 2, 2, 2, 1e-5
    T = ctx
    g = Gen(case_seed(name))
    p = init_params(g, R.gpt_param_shapes(V, ctx, C, L))
    ids, targets = g.ids(V, B, T), g.ids(V, B, T)
    inputs = [("in0", ids, False), ("in1", targets, False)] + [(n, x, True) for n, x in p.items()]

    def fn(t):
        loss, logits = R.gpt_loss(t["in0"], t["in1"], t, L, H, eps)
        return loss, {"aux.logits": logits}

    make_case(name, "gpt_tiny", inputs, fn, grad_out=torch.ones(1),
              params={"vocab": V, "ctx": ctx, "C": C, "n_head": H, "n_layer": L, "B": B, "T": T, "eps": eps,
                      "tied_embeddings": True, "positional": "learned p.wpe[0:T]",
                      "orientation": ORIENTATION, "loss": "mean cross-entropy over B*T, targets given explicitly (no shift)"},
              notes="grad_out = [1.0] so grad.* are the true gradients of the mean loss; aux.logits [B,T,V] for debugging")


def llama_tiny_case():
    """Arch::LLAMA with grouped-query attention, the whole model: RMSNorm, RoPE, SwiGLU, GQA, no biases."""
    name = "llama_tiny"
    V, ctx, C, H, KV, L, B, eps = 37, 8, 16, 4, 2, 2, 2, 1e-5
    hidden = 8 * ((C + 1) // 3)  # Ferrite's SwiGLU default 8*round(C/3) = 40
    T = ctx
    g = Gen(case_seed(name))
    p = init_params(g, R.llama_param_shapes(V, C, L, H, KV, hidden))
    ids, targets = g.ids(V, B, T), g.ids(V, B, T)
    inputs = [("in0", ids, False), ("in1", targets, False)] + [(n, x, True) for n, x in p.items()]

    def fn(t):
        loss, logits = R.llama_loss(t["in0"], t["in1"], t, L, H, KV, eps)
        return loss, {"aux.logits": logits}

    make_case(name, "llama_tiny", inputs, fn, grad_out=torch.ones(1),
              params={"vocab": V, "ctx": ctx, "C": C, "n_head": H, "n_kv_head": KV, "n_layer": L, "mlp_hidden": hidden,
                      "B": B, "T": T, "eps": eps, "rope_base": 10000.0, "tied_embeddings": True,
                      "norm": "rmsnorm", "positional": "rope on q,k; no wpe", "mlp": "swiglu: proj(silu(x@gate) * (x@up))",
                      "bias": False, "orientation": ORIENTATION, "qkv_split": "q (C) | k (KV*D) | v (KV*D)",
                      "loss": "mean cross-entropy over B*T, targets given explicitly (no shift)"},
              notes="grad_out = [1.0] so grad.* are the true gradients of the mean loss; aux.logits [B,T,V] for debugging")


def is_ours(path):
    """True for files this script wrote (they carry an `op`); others in golden/ (gpt2_124m_logits from
    make_gpt2_logits.py) are left alone."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n)).get("__metadata__", {})
    return "op" in meta


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for f in os.listdir(OUT_DIR):
        if f.endswith(".safetensors") and is_ours(os.path.join(OUT_DIR, f)):
            os.remove(os.path.join(OUT_DIR, f))
    elementwise_cases()
    matmul_cases()
    shape_cases()
    reduction_cases()
    softmax_cases()
    gelu_cases()
    layernorm_cases()
    embedding_cases()
    cross_entropy_cases()
    cross_entropy_masked_cases()
    attention_cases()
    rmsnorm_cases()
    silu_cases()
    rope_cases()
    repeat_cases()
    gqa_attention_cases()
    gpt_block_case()
    gpt_tiny_case()
    llama_tiny_case()

    total = sum(s[-1] for s in SUMMARY)
    print(f"{'case':28} {'op':17} {'max|f32-f64|':>13} {'max rel':>10} {'atol':>10} {'rtol':>10} {'bytes':>8}")
    for n, op, a, r, at, rt, sz in SUMMARY:
        print(f"{n:28} {op:17} {a:13.3e} {r:10.3e} {at:>10} {rt:>10} {sz:8d}")
    print(f"{len(SUMMARY)} cases, {total} bytes ({total / 1024:.1f} KiB)")
    assert total < 5 * 1024 * 1024
    write_manifest()


def write_manifest():
    """golden/MANIFEST.txt: every case this script wrote, one `<case> <op>` per line, sorted. The Rust
    golden test asserts that every listed op case ran, so a missing or unreadable file fails loudly
    instead of shrinking the test silently."""
    lines = [
        "# Written by reference/make_golden.py; do not edit. One `<case> <op>` per line.",
        "# ferrite-core/tests/golden.rs must run every case below whose op does not start with gpt_ or",
        "# llama_ (those whole-model cases are run by ferrite-nn/tests/gpt.rs).",
    ]
    lines += [f"{n} {op}" for n, op in sorted((s[0], s[1]) for s in SUMMARY)]
    with open(os.path.join(OUT_DIR, "MANIFEST.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote MANIFEST.txt ({len(SUMMARY)} cases)")


if __name__ == "__main__":
    main()
