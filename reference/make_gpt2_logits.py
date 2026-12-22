"""Golden logits of OpenAI's GPT-2 124M (Hugging Face transformers) for ferrite-nn/tests/gpt2_weights.rs.

Input: the Hugging Face `model.safetensors` of `openai-community/gpt2` (F32, 548 MB), the SAME file the Rust test
loads. Nothing is downloaded by this script: the weights are read from disk into a GPT2LMHeadModel built from the
default GPT2Config (= GPT-2 small), and the prompt is tokenized with the GPT-2 vocab/merges files already in
ferrite-tok/testdata/gpt2/.

    download (once, 548 MB):
      https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
      -> ferrite-nn/testdata/gpt2/model.safetensors   (or anywhere, and set FERRITE_GPT2_WEIGHTS)
    run (from reference/):
      .venv\\Scripts\\python.exe make_gpt2_logits.py [--weights PATH] [--out PATH]

Output: reference/golden/gpt2_124m_logits.safetensors (~250 KB), tensors (all F32, integers stored as F32):
  ids            [T]       prompt token ids
  logits_last    [V]       all 50257 logits at the last prompt position
  cols           [K]       a fixed spread of vocab ids (every 97th id)
  logits_cols    [T, K]    logits at those ids for every prompt position
  greedy         [N]       greedy continuation (argmax, full forward every step, float32)
  greedy_margin  [N]       top-1 minus top-2 logit at each greedy step (a near-tie can legitimately flip)
metadata: prompt, sha256 of the weights file, torch/transformers versions, f32_vs_f64 (max |f32 - f64| of the
logits), and the suggested check |ferrite - golden| <= atol + rtol*|golden| with atol = max(10 * f32_vs_f64, 1e-4),
rtol = 1e-5 (the GOLDEN_FORMAT.md rule).
"""

import argparse
import hashlib
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_WEIGHTS = os.environ.get("FERRITE_GPT2_WEIGHTS") or os.path.join(
    ROOT, "ferrite-nn", "testdata", "gpt2", "model.safetensors")
VOCAB_DIR = os.path.join(ROOT, "ferrite-tok", "testdata", "gpt2")
OUT = os.path.join(HERE, "golden", "gpt2_124m_logits.safetensors")

PROMPT = "The quick brown fox jumps over the lazy dog. Rust is a systems programming language that"
N_GREEDY = 16
COL_STEP = 97

torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.use_deterministic_algorithms(True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_buffer(k):
    """The causal-mask buffers stored in HF GPT-2 files: not parameters."""
    return k.endswith(".attn.bias") or k.endswith(".attn.masked_bias")


def build_model(weights):
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config()  # GPT-2 small: vocab 50257, ctx 1024, 12 layers, 12 heads, 768 wide, gelu_new
    try:
        model = GPT2LMHeadModel(cfg, attn_implementation="eager")
    except TypeError:
        cfg._attn_implementation = "eager"
        model = GPT2LMHeadModel(cfg)
    sd = load_file(weights)
    bad = [k for k, v in sd.items() if v.dtype != torch.float32 and not is_buffer(k)]
    assert not bad, f"expected an F32 file, these are not: {bad[:5]}"
    sd = {(k[len("transformer."):] if k.startswith("transformer.") else k): v for k, v in sd.items()}
    sd.pop("lm_head.weight", None)  # tied to wte
    sd = {k: v for k, v in sd.items() if not is_buffer(k)}
    missing, unexpected = model.transformer.load_state_dict(sd, strict=False)
    # only the mask buffers may be missing (persistent or not, depending on the transformers version)
    assert all(is_buffer(k) for k in missing), f"missing parameters: {[k for k in missing if not is_buffer(k)]}"
    assert not unexpected, f"unexpected tensors: {unexpected}"
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr(), "lm_head not tied"
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", default=OUT, help="output path (default: the golden file the Rust test reads)")
    args = ap.parse_args()
    if not os.path.exists(args.weights):
        print(f"weights not found: {args.weights}\n"
              "download https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors first")
        return 1

    import transformers
    from transformers import GPT2Tokenizer

    tok = GPT2Tokenizer(os.path.join(VOCAB_DIR, "vocab.json"), os.path.join(VOCAB_DIR, "merges.txt"))
    ids = tok.encode(PROMPT)
    print(f"prompt: {PROMPT!r}\nids ({len(ids)}): {ids}")

    model = build_model(args.weights)
    x = torch.tensor([ids])
    with torch.no_grad():
        logits32 = model(input_ids=x).logits[0]                    # [T, V] float32
        logits64 = model.double()(input_ids=x).logits[0]           # same weights, float64 arithmetic
        model.float()
        f32_vs_f64 = (logits32.double() - logits64).abs().max().item()

        seq, greedy, margin = list(ids), [], []
        for _ in range(N_GREEDY):
            last = model(input_ids=torch.tensor([seq])).logits[0, -1]
            top2 = torch.topk(last, 2)
            nxt = int(top2.indices[0])
            greedy.append(nxt)
            margin.append(float(top2.values[0] - top2.values[1]))
            seq.append(nxt)
    print(f"greedy: {tok.decode(greedy)!r}  (min margin {min(margin):.4f})")
    print(f"max |logits f32 - f64| = {f32_vs_f64:.3e}")

    cols = torch.arange(0, logits32.shape[1], COL_STEP)
    out = {
        "ids": torch.tensor(ids, dtype=torch.float32),
        "logits_last": logits32[-1].contiguous(),
        "cols": cols.to(torch.float32),
        "logits_cols": logits32[:, cols].contiguous(),
        "greedy": torch.tensor(greedy, dtype=torch.float32),
        "greedy_margin": torch.tensor(margin, dtype=torch.float32),
    }
    meta = {
        "model": "openai-community/gpt2 (GPT-2 124M), F32 model.safetensors",
        "weights_sha256": sha256(args.weights),
        "prompt": PROMPT,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "attn_implementation": "eager",
        "f32_vs_f64": json.dumps({"logits": f32_vs_f64}),
        "atol": repr(max(10 * f32_vs_f64, 1e-4)),
        "rtol": repr(1e-5),
        "tolerance_rule": "|ferrite - golden| <= atol + rtol*|golden|; atol = max(10 * f32_vs_f64, 1e-4), rtol 1e-5",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(out, args.out, metadata=meta)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
