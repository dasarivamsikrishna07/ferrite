"""Build the Hugging Face upload folder for Ember, and (only with --upload) push it.

    python ember/release/export.py --ckpt best.safetensors --tokenizer tokenizer.json \
        --card docs/ember/MODEL_CARD.md --results eval/results/<final run> \
        [--int4 model-int4.safetensors] [--int8 model-int8.safetensors] --out release/ember

    # later, by the owner, once the card has no placeholders left:
    python ember/release/export.py ... --out release/ember --upload --repo-id USER/ember-100m

The folder holds:

    model.safetensors          the ferrite-train checkpoint, byte-identical (sha256 checked)
    model-int4.safetensors     optional, `ferrite-train quantize --bits 4` of it
    model-int8.safetensors     optional, `--bits 8`
    tokenizer.json             ferrite-tok v1 JSON (byte-level BPE), the one the model was trained with
    config.json                the model shape and provenance, read from the checkpoint's metadata
    README.md                  the model card
    eval/summary.{json,md}     the release evaluation (ember/release/modal_eval.py)
    SHA256SUMS                 sha256 of every file above

Without --upload nothing leaves the machine. With --upload the card must contain no
`{{PLACEHOLDER}}`, the results must be marked final, and the token is read from HF_TOKEN in the
environment or the ai-projects .env (never printed). The repo is created private; making it
public is a separate, manual step on the Hub.

Stdlib only, except huggingface_hub for --upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys

PLACEHOLDER = re.compile(r"\{\{[A-Z0-9_]+\}\}")
ENV_TOKEN = re.compile(r"^HF_TOKEN *= *(.*)$")


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safetensors_header(path: str | os.PathLike) -> dict:
    """The JSON header of a safetensors file (tensor table + `__metadata__`)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        n = int.from_bytes(raw, "little")
        if not 2 <= n <= 100 << 20:
            raise ValueError(f"{path}: implausible header length {n}")
        return json.loads(f.read(n))


def parse_conf(text: str) -> dict:
    """ferrite-train config text (`key = value` lines, `#` comments) -> dict of typed values."""
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = (x.strip() for x in line.split("=", 1))
        if v.startswith('"') and v.endswith('"') and len(v) >= 2:
            out[k] = v[1:-1]
        elif v in ("true", "false"):
            out[k] = v == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def count_params(header: dict) -> int:
    n = 0
    for name, t in header.items():
        if name == "__metadata__":
            continue
        p = 1
        for d in t["shape"]:
            p *= d
        n += p
    return n


def resolved_shape(spec: dict) -> dict:
    """The model shape with ferrite-train's defaults filled in. In the checkpoint an empty value
    (and mlp_hidden = 0) means "the preset's default"; `llama = true` selects RMSNorm, RoPE,
    SwiGLU and no biases (ferrite-train/src/config.rs, ferrite-nn/src/gpt.rs)."""
    shape = {k: v for k, v in spec.items() if v != "" and not (k == "mlp_hidden" and v == 0)}
    llama = bool(shape.get("llama"))
    shape.setdefault("norm", "rmsnorm" if llama else "layernorm")
    shape.setdefault("pos", "rope" if llama else "learned")
    shape.setdefault("mlp", "swiglu" if llama else "gelu")
    shape.setdefault("bias", not llama)
    c = int(shape["n_embd"])
    if "mlp_hidden" not in shape:  # Config::mlp_hidden
        shape["mlp_hidden"] = 8 * max(1, (c + 1) // 3) if shape["mlp"] == "swiglu" else 4 * c
    shape.setdefault("n_kv_head", shape.get("n_head"))
    shape["head_dim"] = c // int(shape["n_head"])
    return shape


def model_config(header: dict, ckpt_sha256: str, train_config: dict | None = None) -> dict:
    """config.json: the model shape from the checkpoint's `ferrite_train.model` metadata, plus
    provenance. Ferrite tensor names; this is not a transformers config."""
    meta = header.get("__metadata__", {})
    if "ferrite_train.model" not in meta:
        raise ValueError("checkpoint has no ferrite_train.model metadata (not from ferrite-train?)")
    shape = resolved_shape(parse_conf(meta["ferrite_train.model"]))
    vocab = int(meta["ferrite_train.vocab_size"])

    def num(k):
        v = meta.get(k)
        try:
            return float(v) if v is not None else None
        except ValueError:
            return None

    step = meta.get("ferrite_train.step")
    training = {"step": int(step) if step and step.isdigit() else step,
                "val_loss": num("ferrite_train.val_loss")}
    if train_config:
        skip = {"device", "data", "out", "devices"}
        training["config"] = {k: v for k, v in train_config.items() if k not in skip}
    return {
        "library": "ferrite",
        "model_type": "ferrite-gpt",
        "architecture": ("decoder-only transformer, pre-norm, RMSNorm, RoPE, SwiGLU, GQA, "
                         "no bias, tied embeddings" if shape.get("llama") else
                         "decoder-only transformer (GPT-2 style)"),
        **shape,
        "vocab_size": vocab,
        "num_parameters": count_params(header),
        "tensor_dtype": sorted({t["dtype"] for k, t in header.items() if k != "__metadata__"}),
        "ferrite_config": meta.get("model_config"),
        "tokenizer": {"file": "tokenizer.json", "format": "ferrite-tok v1",
                      "sha256_canonical": meta.get("ferrite_train.tokenizer_sha256")},
        "training": training,
        "source_checkpoint_sha256": ckpt_sha256,
    }


def card_problems(card: str) -> list[str]:
    """Why a card may not be uploaded yet: placeholders, or a missing YAML front matter."""
    issues = [f"placeholder {m}" for m in sorted(set(PLACEHOLDER.findall(card)))]
    if not card.startswith("---\n") or "\n---\n" not in card[4:]:
        issues.append("no YAML front matter (--- ... ---) at the top")
    return issues


def build(ckpt: str, tokenizer: str, card: str, out: str, results: str | None = None,
          int4: str | None = None, int8: str | None = None, force: bool = False,
          train_config: str | None = None) -> dict:
    final = pathlib.Path(out)
    if final.exists() and any(final.iterdir()):
        if not force:
            raise SystemExit(f"{out} is not empty (use --force to replace its contents)")
        if not (final / "SHA256SUMS").exists():
            raise SystemExit(f"{out} is not empty and is not an export folder; refusing --force")
    # build in a staging folder and move it into place at the end: a failed export leaves
    # nothing half-written under --out
    outp = final.with_name(final.name + ".partial")
    if outp.exists():
        shutil.rmtree(outp)
    outp.mkdir(parents=True)
    try:
        tc = parse_conf(pathlib.Path(train_config).read_text(encoding="utf-8")) \
            if train_config else None
        res = _fill(outp, ckpt, tokenizer, card, results, int4, int8, tc)
    except BaseException:
        shutil.rmtree(outp, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    outp.rename(final)
    return {**res, "out": str(final)}


def _fill(outp: pathlib.Path, ckpt, tokenizer, card, results, int4, int8, train_config) -> dict:
    header = safetensors_header(ckpt)
    src_sha = sha256(ckpt)
    cfg = model_config(header, src_sha, train_config)
    files = {"model.safetensors": ckpt, "tokenizer.json": tokenizer}
    for name, path in (("model-int4.safetensors", int4), ("model-int8.safetensors", int8)):
        if path:
            qmeta = safetensors_header(path).get("__metadata__", {})
            if qmeta.get("format") != "ferrite-quant":
                raise SystemExit(f"{path}: not a ferrite-quant file")
            files[name] = path
    for dst, src in files.items():
        shutil.copyfile(src, outp / dst)
    if sha256(outp / "model.safetensors") != src_sha:
        raise SystemExit("copied model differs from the checkpoint")
    tok = json.loads((outp / "tokenizer.json").read_text(encoding="utf-8"))
    if tok.get("format") != "ferrite-tok":
        raise SystemExit(f"{tokenizer}: not a ferrite-tok JSON file")
    (outp / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (outp / "README.md").write_text(pathlib.Path(card).read_text(encoding="utf-8"),
                                    encoding="utf-8", newline="\n")
    summary = None
    if results:
        (outp / "eval").mkdir()
        for n in ("summary.json", "summary.md"):
            shutil.copyfile(pathlib.Path(results) / n, outp / "eval" / n)
        summary = json.loads((outp / "eval" / "summary.json").read_text(encoding="utf-8"))
        if summary.get("checkpoint", {}).get("sha256") != src_sha:
            raise SystemExit("the results are for a different checkpoint than --ckpt")
    sums = []
    for p in sorted(outp.rglob("*")):
        if p.is_file():
            sums.append(f"{sha256(p)}  {p.relative_to(outp).as_posix()}")
    (outp / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {"config": cfg, "files": sums, "summary": summary}


def read_token(env_file: str | None) -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    if env_file and os.path.exists(env_file):
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                m = ENV_TOKEN.match(line.strip())
                if m:
                    return m.group(1).strip().strip('"').strip("'")
    raise SystemExit("no HF_TOKEN in the environment or the .env file")


def upload_blockers(res: dict) -> list[str]:
    readme = (pathlib.Path(res["out"]) / "README.md").read_text(encoding="utf-8")
    issues = card_problems(readme)
    s = res.get("summary")
    if s is None:
        issues.append("no --results: the card's numbers would have no results file behind them")
    elif not s.get("final"):
        issues.append(f"results are not marked final (label {s.get('label')!r})")
    return issues


def upload(out: str, repo_id: str, token: str) -> str:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=False)
    info = api.upload_folder(folder_path=out, repo_id=repo_id, repo_type="model",
                             commit_message="Ember: initial release")
    return str(info)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="f32 ferrite-train checkpoint (best.safetensors)")
    ap.add_argument("--tokenizer", required=True, help="the dataset's tokenizer.json")
    ap.add_argument("--card", required=True, help="model card markdown with YAML front matter")
    ap.add_argument("--results", help="directory with summary.json / summary.md")
    ap.add_argument("--train-config", help="the run's config file (ember/main/ember-100m.conf), "
                    "recorded in config.json")
    ap.add_argument("--int4")
    ap.add_argument("--int8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="replace an earlier export folder")
    ap.add_argument("--upload", action="store_true",
                    help="PUBLISH: create a private HF model repo and upload the folder")
    ap.add_argument("--repo-id", help="USER/NAME, needed with --upload")
    ap.add_argument("--env-file", default=str(pathlib.Path(__file__).resolve().parents[3] / ".env"))
    a = ap.parse_args(argv)
    res = build(a.ckpt, a.tokenizer, a.card, a.out, a.results, a.int4, a.int8, a.force,
                a.train_config)
    for line in res["files"]:
        print(line)
    blockers = upload_blockers(res)
    print(f"export folder: {res['out']} ({res['config']['num_parameters']:,} params, step "
          f"{res['config']['training']['step']})")
    if blockers:
        print("not ready to upload:\n  - " + "\n  - ".join(blockers))
    if not a.upload:
        print("dry run: nothing uploaded (pass --upload --repo-id USER/NAME to publish)")
        return 0
    if blockers:
        print("refusing --upload until the issues above are fixed", file=sys.stderr)
        return 2
    if not a.repo_id or a.repo_id.count("/") != 1:
        print("--upload needs --repo-id USER/NAME", file=sys.stderr)
        return 2
    print(upload(res["out"], a.repo_id, read_token(a.env_file)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
