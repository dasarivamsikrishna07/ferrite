"""Prove the reference GPT (ferrite_ref.gpt_*) is exactly Hugging Face's GPT-2 architecture.

No weights are downloaded: a randomly initialised GPT2LMHeadModel is built from a GPT2Config matching
gpt_tiny, the golden file's parameters are copied into it through the name map below (no transposes —
HF's Conv1D already stores [in, out]), and logits, loss and every parameter gradient are compared in float64.

Needs `transformers` in the venv (pip install transformers). Optional: the golden files do not depend on it.
"""

import json
import os
import sys

import torch
from safetensors import safe_open

import ferrite_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))


def hf_name(n):
    """ferrite reference name -> Hugging Face GPT2LMHeadModel state-dict name."""
    if n == "p.wte":
        return "transformer.wte.weight"
    if n == "p.wpe":
        return "transformer.wpe.weight"
    if n.startswith("p.lnf."):
        return "transformer.ln_f." + {"w": "weight", "b": "bias"}[n[-1]]
    _, h, rest = n.split(".", 2)  # p, h0, attn.qkv.w
    i = h[1:]
    mod, leaf = rest.rsplit(".", 1)
    mod = {"ln1": "ln_1", "ln2": "ln_2", "attn.qkv": "attn.c_attn", "attn.proj": "attn.c_proj",
           "mlp.fc": "mlp.c_fc", "mlp.proj": "mlp.c_proj"}[mod]
    return f"transformer.h.{i}.{mod}.{ {'w': 'weight', 'b': 'bias'}[leaf] }"


def main():
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        print("transformers not installed; skipping (pip install transformers)")
        return 0
    torch.manual_seed(0)
    with safe_open(os.path.join(HERE, "golden", "gpt_tiny.safetensors"), framework="pt") as f:
        prm = json.loads(f.metadata()["params"])
        data = {k: f.get_tensor(k).double() for k in f.keys()}

    cfg = GPT2Config(vocab_size=prm["vocab"], n_positions=prm["ctx"], n_embd=prm["C"], n_layer=prm["n_layer"],
                     n_head=prm["n_head"], activation_function="gelu_new", layer_norm_epsilon=prm["eps"],
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, tie_word_embeddings=True,
                     bos_token_id=0, eos_token_id=0)  # default 50256 is outside the tiny vocab
    try:
        model = GPT2LMHeadModel(cfg, attn_implementation="eager")
    except TypeError:
        cfg._attn_implementation = "eager"
        model = GPT2LMHeadModel(cfg)
    model = model.double().eval()
    sd = model.state_dict()
    names = [k for k in data if k.startswith("p.")]
    with torch.no_grad():
        for n in names:
            dst = sd[hf_name(n)]
            assert dst.shape == data[n].shape, (n, dst.shape, data[n].shape)
            dst.copy_(data[n])
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr(), "lm_head not tied"
    hf_params = dict(model.named_parameters())
    covered = {hf_name(n) for n in names}
    missing = set(hf_params) - covered - {"lm_head.weight"}
    assert not missing, f"HF params with no ferrite counterpart: {missing}"

    ids, targets = data["in0"].long(), data["in1"].long()
    logits_hf = model(input_ids=ids).logits
    loss_hf = torch.nn.functional.cross_entropy(logits_hf.reshape(-1, prm["vocab"]), targets.reshape(-1))
    loss_hf.backward()

    p = {n: data[n].clone().requires_grad_(True) for n in names}
    loss_ref, logits_ref = R.gpt_loss(data["in0"], data["in1"], p, prm["n_layer"], prm["n_head"], prm["eps"])
    loss_ref.backward()

    rows = [("logits", (logits_hf - logits_ref).abs().max().item()),
            ("loss", (loss_hf - loss_ref).abs().max().item())]
    for n in names:
        g_hf = hf_params[hf_name(n)].grad
        rows.append((f"grad.{n}", (g_hf - p[n].grad).abs().max().item()))
    worst = max(r[1] for r in rows)
    for n, d in rows:
        print(f"{n:28} -> {hf_name(n[5:]) if n.startswith('grad.') else '':38} max|hf-ref| = {d:.2e}")
    # also: stored float32 golden logits vs HF float64
    print(f"golden f32 aux.logits vs HF f64: {(data['aux.logits'] - logits_hf).abs().max().item():.2e}")
    print(f"loss hf={loss_hf.item():.10f} ref={loss_ref.item():.10f} golden(f32)={data['out'].item():.7f}")
    ok = worst < 1e-10
    print("MATCH (float64, < 1e-10)" if ok else f"MISMATCH worst={worst:.3e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
