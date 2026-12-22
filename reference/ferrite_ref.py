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


def causal_attention(q, k, v):
    """softmax(q k^T / sqrt(D) + causal mask) v, explicitly (mask = -inf above the diagonal)."""
    T, D = q.shape[-2], q.shape[-1]
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    att = att.masked_fill(mask, float("-inf"))
    att = softmax(att)
    return att @ v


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


def gpt_param_shapes(vocab, ctx, C, n_layer):
    shapes = {"p.wte": [vocab, C], "p.wpe": [ctx, C]}
    for i in range(n_layer):
        for s, f in BLOCK_PARAM_SHAPES.items():
            shapes[f"p.h{i}.{s}"] = f(C)
    shapes["p.lnf.w"] = [C]
    shapes["p.lnf.b"] = [C]
    return shapes
