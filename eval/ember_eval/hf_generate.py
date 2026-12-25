"""Reference generator: the same problems, stop sequences and truncation as the Ferrite path, but
with a Hugging Face model through transformers. Used to validate the harness against a published
number (and to cross-check Ferrite's GPT-2 against Hugging Face's GPT-2).

Writes completions JSONL + `<out>.meta.json` (model id and the exact resolved revision, dtype,
sampling settings, library versions, timing). Runs on Kaggle (downloads the model).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

from .datasets import read_jsonl
from .stops import first_stop, truncate


def main(argv=None):
    ap = argparse.ArgumentParser(description="generate completions with a Hugging Face model")
    ap.add_argument("--model", required=True, help="Hub model id, e.g. Salesforce/codegen-350M-mono")
    ap.add_argument("--revision", default=None, help="commit sha (default: resolve current main)")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all)")
    a = ap.parse_args(argv)

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    rev = HfApi().model_info(a.model, revision=a.revision).sha
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    try:  # transformers >= 4.56 names it dtype; older versions only know torch_dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, torch_dtype=dtype)
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    problems = read_jsonl(a.problems)
    if a.limit:
        problems = problems[: a.limit]
    greedy = a.temperature <= 0
    if greedy and a.n != 1:
        raise SystemExit("greedy decoding gives one sample; use --n 1")

    class StopOnSequences(StoppingCriteria):
        """Per-row early stop once the new text holds a stop sequence (truncated post hoc)."""

        def __init__(self, start: int, stops: list[str]):
            self.start, self.stops = start, stops

        def __call__(self, input_ids, scores, **kw):
            texts = tok.batch_decode(input_ids[:, self.start:], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
            done = [first_stop(t, self.stops) is not None for t in texts]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    t0 = time.time()
    new_tokens_total = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i, p in enumerate(problems):
            enc = tok(p["prompt"], return_tensors="pt").to(device)
            start = enc["input_ids"].shape[1]
            stops = list(p["stop"]) + ([tok.eos_token] if tok.eos_token else [])
            kw = dict(max_new_tokens=a.max_new_tokens, pad_token_id=pad,
                      stopping_criteria=StoppingCriteriaList([StopOnSequences(start, stops)]))
            if greedy:
                kw.update(do_sample=False, num_beams=1)
            else:
                torch.manual_seed(a.seed + i)
                kw.update(do_sample=True, temperature=a.temperature, top_p=a.top_p,
                          top_k=a.top_k, num_return_sequences=a.n)
            with torch.no_grad():
                out = model.generate(**enc, **kw)
            for s in range(out.shape[0]):
                ids = out[s, start:].tolist()
                # drop the padding of rows that finished before the longest one (pad is eos for
                # these models; eos is a stop sequence anyway, so the completion is unaffected)
                while ids and ids[-1] == pad:
                    ids.pop()
                raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                comp = truncate(raw, stops)
                hit = first_stop(raw, stops) is not None
                new_tokens_total += len(ids)
                f.write(json.dumps({"task_id": p["task_id"], "sample": s, "completion": comp,
                                    "raw_completion": raw, "new_tokens": len(ids),
                                    "finish_reason": "stop_sequence" if hit else "length"},
                                   ensure_ascii=False) + "\n")
            if i % 20 == 0:
                print(f"[{a.model}] {i + 1}/{len(problems)} problems, {time.time() - t0:.0f}s", flush=True)
    gen_s = time.time() - t0
    meta = {
        "model": {"kind": "huggingface", "id": a.model, "revision": rev, "params": n_params,
                  "dtype": a.dtype},
        "generation": {"generator": "ember_eval.hf_generate", "n": a.n,
                       "decoding": "greedy" if greedy else "sampling",
                       "temperature": a.temperature if not greedy else 0.0,
                       "top_p": a.top_p if not greedy else None, "top_k": a.top_k if not greedy else None,
                       "max_new_tokens": a.max_new_tokens, "seed": a.seed,
                       "seed_rule": "torch.manual_seed(seed + problem_index) before each problem",
                       "stop_sequences": "per problem (problems file) + tokenizer eos; truncated post hoc",
                       "prompt": "problem prompt verbatim, no added BOS",
                       "limit": a.limit or None,
                       "libraries": {"torch": torch.__version__, "transformers": transformers.__version__}},
        "timing": {"seconds": round(gen_s, 1), "new_tokens": new_tokens_total,
                   "problems": len(problems)},
        "machine": {"device": device,
                    "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                    "cuda": torch.version.cuda, "os": platform.platform(), "threads": os.cpu_count()},
    }
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[{a.model}@{rev[:10]}] done: {len(problems)} problems in {gen_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
