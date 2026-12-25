"""PyTorch side of the M6 benchmarks (eager mode, CPU, float32), and the exporter of the shared inputs.

Same flags and report shape as the Rust benchmark binaries (see common/src/lib.rs):

    python pytorch_bench.py --export --weights W.safetensors --batch B.bin [--seed 0]
    python pytorch_bench.py --bench sgemm   --n 1024 --warmup 3 --reps 20 --out r.json
    python pytorch_bench.py --bench forward --weights W --batch B --warmup 3 --reps 20 --out r.json
    python pytorch_bench.py --bench train   --weights W --batch B --warmup 3 --reps 12 --out r.json

`--attn math` (default) writes attention out as matmul / mask / softmax / matmul, the same
arithmetic the Rust frameworks run: that is the controlled comparison. `--attn sdpa` uses
F.scaled_dot_product_attention(is_causal=True), PyTorch's fused kernel; it is reported only in the
separate best-effort table.

The model is Ferrite's GPT-2 (ferrite-nn/src/gpt.rs): pre-LayerNorm (eps 1e-5), fused q|k|v with
head-major columns, GELU-tanh MLP of width 4C, learned positions, biases, head tied to `wte`.
Linear weights are stored [in, out] (y = x @ W + b), the orientation and names Ferrite loads.
"""

import argparse
import json
import math
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F

EPS = 1e-5


def threads_from_env():
    v = os.environ.get("RAYON_NUM_THREADS")
    return int(v) if v else (os.cpu_count() or 1)


def add_common(p):
    p.add_argument("--bench", default="")
    p.add_argument("--export", action="store_true")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--weights")
    p.add_argument("--batch")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-seed", type=int, default=1234)
    p.add_argument("--attn", choices=["math", "sdpa"], default="math")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.1)


def num_params(a):
    c = a.n_embd
    return a.vocab * c + a.ctx * c + a.n_layer * (12 * c * c + 13 * c) + 2 * c


def cfg_json(a):
    return {
        "arch": "gpt2: pre-LayerNorm (eps 1e-5), GELU-tanh MLP 4C, learned positions, biases, tied head",
        "vocab_size": a.vocab, "ctx_len": a.ctx, "n_embd": a.n_embd, "n_head": a.n_head,
        "n_layer": a.n_layer, "batch": a.batch_size, "seq_len": a.seq, "num_params": num_params(a),
    }


def optim_json(a):
    return {"lr": a.lr, "beta1": a.beta1, "beta2": a.beta2, "eps": a.eps,
            "weight_decay": a.weight_decay, "lr_schedule": "constant", "grad_clip": None}


# ---- shared inputs --------------------------------------------------------------------------

def param_shapes(a):
    c, v = a.n_embd, a.vocab
    shapes = {"wte": (v, c), "wpe": (a.ctx, c)}
    for i in range(a.n_layer):
        p = f"h{i}"
        shapes.update({
            f"{p}.ln1.w": (c,), f"{p}.ln1.b": (c,),
            f"{p}.attn.qkv.w": (c, 3 * c), f"{p}.attn.qkv.b": (3 * c,),
            f"{p}.attn.proj.w": (c, c), f"{p}.attn.proj.b": (c,),
            f"{p}.ln2.w": (c,), f"{p}.ln2.b": (c,),
            f"{p}.mlp.fc.w": (c, 4 * c), f"{p}.mlp.fc.b": (4 * c,),
            f"{p}.mlp.proj.w": (4 * c, c), f"{p}.mlp.proj.b": (c,),
        })
    shapes.update({"lnf.w": (c,), "lnf.b": (c,)})
    return shapes


def init_weights(a):
    """GPT-2-style init (N(0, 0.02) matrices, wpe 0.01, residual projections 0.02/sqrt(2L)), but
    with small random biases and LayerNorm parameters instead of zeros/ones, so the cross-framework
    loss check also catches a mis-loaded bias or norm."""
    g = torch.Generator().manual_seed(a.seed)
    resid = 0.02 / math.sqrt(2 * a.n_layer)
    out = {}
    for name, shape in param_shapes(a).items():
        r = torch.randn(shape, generator=g, dtype=torch.float32)
        if name == "wpe":
            t = r * 0.01
        elif name.endswith((".attn.proj.w", ".mlp.proj.w")):
            t = r * resid
        elif name.endswith(".w") and len(shape) == 1:  # LayerNorm gain
            t = 1.0 + 0.1 * r
        elif len(shape) == 1:  # biases, LayerNorm shift
            t = 0.02 * r
        else:
            t = 0.02 * r
        out[name] = t.contiguous()
    return out


def save_safetensors(path, tensors):
    """Minimal safetensors writer (f32 only), so the export needs no extra package."""
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        b = t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    header["__metadata__"] = {"producer": "benchmarks/pytorch_bench.py --export"}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def load_safetensors(path):
    import numpy as np
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: dtype {info['dtype']}, expected F32")
        s, e = info["data_offsets"]
        out[name] = torch.from_numpy(np.frombuffer(data[s:e], dtype="<f4").copy()).reshape(info["shape"])
    return out


def export(a):
    save_safetensors(a.weights, init_weights(a))
    g = torch.Generator().manual_seed(a.batch_seed)
    toks = torch.randint(0, a.vocab, (a.batch_size, a.seq + 1), generator=g, dtype=torch.int64)
    with open(a.batch, "wb") as f:
        f.write(toks.numpy().astype("<u4").tobytes())
    print(f"wrote {a.weights} and {a.batch}")


def read_batch(a):
    import numpy as np
    raw = np.fromfile(a.batch, dtype="<u4")
    if raw.size != a.batch_size * (a.seq + 1):
        raise ValueError(f"{a.batch}: {raw.size} tokens, expected {a.batch_size * (a.seq + 1)}")
    toks = torch.from_numpy(raw.astype("int64")).reshape(a.batch_size, a.seq + 1)
    return toks[:, :-1].reshape(-1).contiguous(), toks[:, 1:].reshape(-1).contiguous()


# ---- model ----------------------------------------------------------------------------------

class Gpt(torch.nn.Module):
    def __init__(self, a, weights):
        super().__init__()
        shapes = param_shapes(a)
        if set(weights) != set(shapes):
            raise ValueError(f"weights do not fit the model: missing {set(shapes) - set(weights)}, "
                             f"extra {set(weights) - set(shapes)}")
        for name, shape in shapes.items():
            if tuple(weights[name].shape) != shape:
                raise ValueError(f"{name}: file {tuple(weights[name].shape)}, model {shape}")
        # ParameterDict keys may not contain '.'
        self.p = torch.nn.ParameterDict({k.replace(".", "_"): torch.nn.Parameter(v.clone())
                                         for k, v in weights.items()})
        self.a = a
        t = a.seq
        self.register_buffer("mask", torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1))

    def w(self, name):
        return self.p[name.replace(".", "_")]

    def lin(self, x, pre):
        return torch.addmm(self.w(pre + ".b"), x, self.w(pre + ".w"))

    def ln(self, x, pre):
        return F.layer_norm(x, (x.shape[-1],), self.w(pre + ".w"), self.w(pre + ".b"), EPS)

    def forward(self, ids, attn="math"):
        a = self.a
        b, t, c, h = a.batch_size, a.seq, a.n_embd, a.n_head
        d = c // h
        x = (F.embedding(ids, self.w("wte")).view(b, t, c) + self.w("wpe")[:t]).view(b * t, c)
        for i in range(a.n_layer):
            p = f"h{i}"
            qkv = self.lin(self.ln(x, p + ".ln1"), p + ".attn.qkv")
            q, k, v = qkv.view(b, t, 3, h, d).permute(2, 0, 3, 1, 4)
            if attn == "sdpa":
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(d))
                att = att.masked_fill(self.mask, float("-inf")).softmax(dim=-1)
                y = att @ v
            y = y.transpose(1, 2).reshape(b * t, c)
            x = x + self.lin(y, p + ".attn.proj")
            m = F.gelu(self.lin(self.ln(x, p + ".ln2"), p + ".mlp.fc"), approximate="tanh")
            x = x + self.lin(m, p + ".mlp.proj")
        x = self.ln(x, "lnf")
        return x @ self.w("wte").t()


# ---- benchmarks -----------------------------------------------------------------------------

def peak_rss_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def time_reps(warmup, reps, fn):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(p)
    a = p.parse_args()
    if a.export:
        export(a)
        return
    threads = threads_from_env()
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    rep = {"framework": "pytorch", "backend": f"cpu eager, attention {a.attn}",
           "benchmark": a.bench, "threads": torch.get_num_threads(), "notes": []}
    if a.bench == "sgemm":
        n = a.n
        g = torch.Generator().manual_seed(1)
        x = torch.randn(n, n, generator=g)
        y = torch.randn(n, n, generator=g)
        rep.update(params={"m": n, "k": n, "n": n, "dtype": "f32"}, flops_per_rep=2.0 * n ** 3,
                   weights="random-per-framework")
        with torch.no_grad():
            times = time_reps(a.warmup, a.reps, lambda: torch.mm(x, y))
    elif a.bench in ("forward", "train"):
        model = Gpt(a, load_safetensors(a.weights))
        ids, tgt = read_batch(a)
        rep.update(params=cfg_json(a), weights="shared-safetensors")
        if a.bench == "forward":
            with torch.no_grad():
                logits = model(ids, a.attn)
                rep["forward_loss"] = F.cross_entropy(logits, tgt).item()
                rep["logits_head"] = logits.reshape(-1)[:8].tolist()
                times = time_reps(a.warmup, a.reps, lambda: model(ids, a.attn))
        else:
            decay = [q for q in model.parameters() if q.dim() >= 2]
            no_decay = [q for q in model.parameters() if q.dim() < 2]
            opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                                     {"params": no_decay, "weight_decay": 0.0}],
                                    lr=a.lr, betas=(a.beta1, a.beta2), eps=a.eps)
            rep.update(optimizer=optim_json(a), weight_decay_scope="ndim>=2",
                       tokens_per_rep=a.batch_size * a.seq)
            rep["notes"].append("torch.optim.AdamW with default implementation selection "
                                "(foreach/fused not forced)")
            losses = []

            def step():
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(ids, a.attn), tgt)
                losses.append(loss.item())
                loss.backward()
                opt.step()

            times = time_reps(a.warmup, a.reps, step)
            rep["losses"] = losses
    else:
        sys.exit(f"unknown --bench {a.bench!r} (sgemm, forward, train) and no --export")
    rep.update(warmup=a.warmup, reps=len(times), rep_times_s=times, peak_rss_kb=peak_rss_kb())
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
