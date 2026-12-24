"""Reference implementations of every Ferrite op, written out explicitly in PyTorch.

These are the semantics ferrite-core must reproduce (see GOLDEN_FORMAT.md). Each op is written
from its formula rather than by calling the fused torch kernel, so the maths is visible; make_golden.py
cross-checks each one against the corresponding torch built-in in float64.

Weight orientation: every Linear here is `y = x @ W + b` with W stored as [in, out]. That is the
orientation of Hugging Face GPT-2's Conv1D (c_attn, c_proj, c_fc), and the transpose of torch.nn.Linear
(which stores [out, in]).
"""

import math

import torch

GELU_C = math.sqrt(2.0 / math.pi)


def add(a, b):
    return a + b


def mul(a, b):
    return a * b


def matmul(a, b):
    return a @ b


def transpose(a, dim0, dim1):
    return a.transpose(dim0, dim1).contiguous()


def reshape(a, shape):
    return a.reshape(shape)


def sum_all(a):
    return a.sum().reshape(1)


def mean_all(a):
    return a.mean().reshape(1)


def softmax(x):
    # subtract the row max for stability; exact same maths as torch.softmax
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


def gelu(x):
    # GPT-2 tanh approximation ("gelu_new" in Hugging Face)
    return 0.5 * x * (1.0 + torch.tanh(GELU_C * (x + 0.044715 * x * x * x)))


def layernorm(x, w, b, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)  # biased variance, two-pass
    return xc * torch.rsqrt(var + eps) * w + b


def embedding(ids, table):
    return table[ids.long()]


def log_softmax(x):
    m = x.max(dim=-1, keepdim=True).values
    z = x - m
    return z - torch.log(torch.exp(z).sum(dim=-1, keepdim=True))


def cross_entropy(logits, targets):
    lp = log_softmax(logits)
    nll = -lp.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return nll.mean().reshape(1)


def cross_entropy_masked(logits, targets, ignore_index=-100):
    """Mean NLL over the rows whose target != ignore_index (F.cross_entropy(..., ignore_index))."""
    keep = targets != ignore_index
    lp = log_softmax(logits[keep])
    nll = -lp.gather(-1, targets[keep].long().unsqueeze(-1)).squeeze(-1)
    return nll.mean().reshape(1)


def causal_attention(q, k, v):
    """softmax(q k^T / sqrt(D) + causal mask) v, explicitly (mask = -inf above the diagonal)."""
    T, D = q.shape[-2], q.shape[-1]
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    att = att.masked_fill(mask, float("-inf"))
    att = softmax(att)
    return att @ v


# ----------------------------------------------------------------------------- tensor engine (M2)
# Binary ops broadcast with NumPy/PyTorch rules (add/mul above already do: torch's `+`/`*`).

def sub(a, b):
    return a - b


def div(a, b):
    return a / b


def matmul_t(a, b):
    """a @ b^T with b [N, K] (the tied LM head x @ wte^T)."""
    return a @ b.transpose(-2, -1)


def _keep(y, dim, keepdim):
    return y.unsqueeze(dim) if keepdim else y


def sum_dim(x, dim, keepdim):
    """Sum over one dim, written as an explicit left-to-right sum of the slices."""
    parts = x.unbind(dim)
    s = parts[0]
    for p in parts[1:]:
        s = s + p
    return _keep(s, dim, keepdim)


def mean_dim(x, dim, keepdim):
    return sum_dim(x, dim, keepdim) / x.shape[dim]


def first_argmax(x, dim):
    """Index of the first maximum along dim (ties -> lowest index; a NaN wins and the first NaN is kept)."""
    v = x.detach()
    best = v.select(dim, 0).clone()
    idx = torch.zeros(best.shape, dtype=torch.long)
    for j in range(1, v.shape[dim]):
        c = v.select(dim, j)
        take = (~best.isnan()) & ((c > best) | c.isnan())
        best = torch.where(take, c, best)
        idx = torch.where(take, torch.full_like(idx, j), idx)
    return idx


def max_dim(x, dim, keepdim):
    """Values of torch.max(x, dim); the gradient goes only to the first argmax (torch.max(dim)'s routing)."""
    y = x.gather(dim, first_argmax(x, dim).unsqueeze(dim))
    return y if keepdim else y.squeeze(dim)


def relu(x):
    return torch.where(x > 0, x, torch.zeros_like(x))


def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


UNARY = {  # explicit or primitive form used for the golden values
    "exp": torch.exp,
    "log": torch.log,
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": torch.tanh,
    "neg": torch.neg,
    "sqrt": torch.sqrt,
}


def concat(ts, dim):
    """torch.cat written as a sum of placements: piece t lands at rows off..off+n of dim via a 0/1
    selection matrix (eye(total)[:, off:off+n]), so every output is exactly one input value."""
    total = sum(t.shape[dim] for t in ts)
    eye = torch.eye(total, dtype=ts[0].dtype)
    out, off = None, 0
    for t in ts:
        n = t.shape[dim]
        y = torch.tensordot(eye[:, off:off + n], t.movedim(dim, 0), dims=1).movedim(0, dim)
        out = y if out is None else out + y
        off += n
    return out


def index_select(x, dim, idx):
    """torch.index_select written as a stack of single-index selects."""
    return torch.stack([x.select(dim, int(i)) for i in idx.long()], dim)


def gather(x, dim, idx):
    """torch.gather written with explicit index grids: out[p] = x[p with p[dim] := idx[p]]."""
    idx = idx.long()
    grids = list(torch.meshgrid(*[torch.arange(s) for s in idx.shape], indexing="ij"))
    grids[dim] = idx
    return x[tuple(grids)]


# ----------------------------------------------------------------------------- modern ops

def rmsnorm(x, w, eps=1e-5):
    """x / sqrt(mean(x^2) + eps) * w: no mean subtraction, no bias (Llama's norm)."""
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


def silu(x):
    return x / (1.0 + torch.exp(-x))


def rope_tables(pos0, T, D, base, dtype):
    """cos/sin [T, D/2] of (pos0 + p) * base^(-2i/D). Computed in float64 and rounded once, as Ferrite does."""
    two_i = torch.arange(0, D, 2, dtype=torch.float64)
    inv_freq = float(base) ** (-two_i / D)
    pos = torch.arange(pos0, pos0 + T, dtype=torch.float64)
    ang = pos[:, None] * inv_freq[None, :]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def rope(x, base=10000.0, pos0=0):
    """Rotary embedding, rotate-half (GPT-NeoX / Llama) convention, x [..., T, D]:
    out = x * cos + rotate_half(x) * sin with rotate_half(x) = cat(-x2, x1)."""
    T, D = x.shape[-2], x.shape[-1]
    cos, sin = rope_tables(pos0, T, D, base, x.dtype)
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rope_complex(x, base=10000.0, pos0=0):
    """The same rotation written as complex multiplication (x1 + i x2) * e^{i theta}; an independent cross-check."""
    T, D = x.shape[-2], x.shape[-1]
    cos, sin = rope_tables(pos0, T, D, base, torch.float64)
    z = torch.complex(x[..., : D // 2].to(torch.float64), x[..., D // 2:].to(torch.float64))
    r = z * torch.complex(cos, sin)
    return torch.cat([r.real, r.imag], dim=-1).to(x.dtype)


def repeat_interleave(x, dim, reps):
    """Each entry along `dim` repeated `reps` times in place (torch.repeat_interleave), written as expand + reshape."""
    shape = list(x.shape)
    y = x.unsqueeze(dim + 1).expand(*shape[: dim + 1], reps, *shape[dim + 1:])
    shape[dim] *= reps
    return y.reshape(shape)


def gqa_attention(q, k, v, base=10000.0):
    """Grouped-query causal attention with RoPE: q [B,H,T,D], k/v [B,KV,T,D]; query head i uses kv head i // (H/KV)."""
    rep = q.shape[1] // k.shape[1]
    return causal_attention(rope(q, base), repeat_interleave(rope(k, base), 1, rep), repeat_interleave(v, 1, rep))


# ----------------------------------------------------------------------------- GPT-2 reference

BLOCK_PARAM_SHAPES = {
    # name suffix -> shape as a function of C
    "ln1.w": lambda C: [C],
    "ln1.b": lambda C: [C],
    "attn.qkv.w": lambda C: [C, 3 * C],
    "attn.qkv.b": lambda C: [3 * C],
    "attn.proj.w": lambda C: [C, C],
    "attn.proj.b": lambda C: [C],
    "ln2.w": lambda C: [C],
    "ln2.b": lambda C: [C],
    "mlp.fc.w": lambda C: [C, 4 * C],
    "mlp.fc.b": lambda C: [4 * C],
    "mlp.proj.w": lambda C: [4 * C, C],
    "mlp.proj.b": lambda C: [C],
}


def gpt_block(x, p, prefix, n_head, eps=1e-5):
    """Pre-LN GPT-2 block. p maps full names (e.g. 'p.h0.ln1.w') to tensors."""
    B, T, C = x.shape
    D = C // n_head
    g = lambda s: p[prefix + s]

    h = layernorm(x, g("ln1.w"), g("ln1.b"), eps)
    qkv = h @ g("attn.qkv.w") + g("attn.qkv.b")  # [B,T,3C]; columns ordered q | k | v
    q, k, v = qkv.split(C, dim=-1)
    q = q.reshape(B, T, n_head, D).transpose(1, 2)  # [B,H,T,D]; head j = columns j*D:(j+1)*D
    k = k.reshape(B, T, n_head, D).transpose(1, 2)
    v = v.reshape(B, T, n_head, D).transpose(1, 2)
    y = causal_attention(q, k, v)
    y = y.transpose(1, 2).reshape(B, T, C)
    y = y @ g("attn.proj.w") + g("attn.proj.b")
    x = x + y

    h = layernorm(x, g("ln2.w"), g("ln2.b"), eps)
    h = gelu(h @ g("mlp.fc.w") + g("mlp.fc.b"))
    h = h @ g("mlp.proj.w") + g("mlp.proj.b")
    return x + h


def gpt_logits(ids, p, n_layer, n_head, eps=1e-5):
    T = ids.shape[1]
    pos = torch.arange(T)
    x = embedding(ids, p["p.wte"]) + p["p.wpe"][pos]
    for i in range(n_layer):
        x = gpt_block(x, p, f"p.h{i}.", n_head, eps)
    x = layernorm(x, p["p.lnf.w"], p["p.lnf.b"], eps)
    return x @ p["p.wte"].transpose(0, 1)  # tied LM head: logits = x @ wte^T


def gpt_loss(ids, targets, p, n_layer, n_head, eps=1e-5):
    logits = gpt_logits(ids, p, n_layer, n_head, eps)
    V = logits.shape[-1]
    return cross_entropy(logits.reshape(-1, V), targets.reshape(-1)), logits


# ----------------------------------------------------------------------------- Llama-style reference
# Ferrite's Arch::LLAMA with grouped-query attention: RMSNorm, RoPE (no wpe), SwiGLU, no Linear biases.
# Same residual layout and tied head as GPT-2; qkv columns are q (C) | k (KV*D) | v (KV*D).

def llama_block_shapes(C, n_head, n_kv_head, hidden):
    D = C // n_head
    return {
        "ln1.w": [C],
        "attn.qkv.w": [C, C + 2 * n_kv_head * D],
        "attn.proj.w": [C, C],
        "ln2.w": [C],
        "mlp.gate.w": [C, hidden],
        "mlp.up.w": [C, hidden],
        "mlp.proj.w": [hidden, C],
    }


def llama_block(x, p, prefix, n_head, n_kv_head, eps=1e-5, base=10000.0):
    B, T, C = x.shape
    D = C // n_head
    KW = n_kv_head * D
    g = lambda s: p[prefix + s]

    h = rmsnorm(x, g("ln1.w"), eps)
    q, k, v = (h @ g("attn.qkv.w")).split([C, KW, KW], dim=-1)
    q = q.reshape(B, T, n_head, D).transpose(1, 2)
    k = k.reshape(B, T, n_kv_head, D).transpose(1, 2)
    v = v.reshape(B, T, n_kv_head, D).transpose(1, 2)
    y = gqa_attention(q, k, v, base)
    x = x + y.transpose(1, 2).reshape(B, T, C) @ g("attn.proj.w")

    h = rmsnorm(x, g("ln2.w"), eps)
    h = (silu(h @ g("mlp.gate.w")) * (h @ g("mlp.up.w"))) @ g("mlp.proj.w")
    return x + h


def llama_loss(ids, targets, p, n_layer, n_head, n_kv_head, eps=1e-5):
    x = embedding(ids, p["p.wte"])
    for i in range(n_layer):
        x = llama_block(x, p, f"p.h{i}.", n_head, n_kv_head, eps)
    logits = rmsnorm(x, p["p.lnf.w"], eps) @ p["p.wte"].transpose(0, 1)
    V = logits.shape[-1]
    return cross_entropy(logits.reshape(-1, V), targets.reshape(-1)), logits


def llama_param_shapes(vocab, C, n_layer, n_head, n_kv_head, hidden):
    shapes = {"p.wte": [vocab, C]}
    for i in range(n_layer):
        for s, shp in llama_block_shapes(C, n_head, n_kv_head, hidden).items():
            shapes[f"p.h{i}.{s}"] = shp
    shapes["p.lnf.w"] = [C]
    return shapes


def gpt_param_shapes(vocab, ctx, C, n_layer):
    shapes = {"p.wte": [vocab, C], "p.wpe": [ctx, C]}
    for i in range(n_layer):
        for s, f in BLOCK_PARAM_SHAPES.items():
            shapes[f"p.h{i}.{s}"] = f(C)
    shapes["p.lnf.w"] = [C]
    shapes["p.lnf.b"] = [C]
    return shapes
