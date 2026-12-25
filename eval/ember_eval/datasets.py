"""Fetch HumanEval and MBPP (sanitized) from the Hugging Face Hub and write the harness's
problem files.

Run this only where downloading is allowed (a Kaggle session); the laptop never downloads
datasets. The dataset revision (commit sha) is resolved once and every file is fetched at that
exact revision; the parquet sha256 and the sha256 of the written problems file are recorded in
`data_manifest.json`, and every results file copies them.

Problem file (JSONL), one object per problem:
    task_id              e.g. "HumanEval/0", "Mbpp/2"
    prompt               the exact text given to the model
    stop                 stop sequences (see stops.py)
    canonical_completion the reference solution, in completion form (prompt + it = a program;
                         for humaneval-stripped it starts with the stripped trailing newline)
    test_prefix          code placed before prompt + completion when executing (MBPP imports)
    test_suffix          code placed after prompt + completion (the tests)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Iterable

from .stops import HUMANEVAL_STOPS, MBPP_STOPS

HUMANEVAL_REPO = "openai/openai_humaneval"
MBPP_REPO = "google-research-datasets/mbpp"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def humaneval_problem(row: dict) -> dict:
    return {
        "task_id": row["task_id"],
        "prompt": row["prompt"],
        "stop": HUMANEVAL_STOPS,
        "canonical_completion": row["canonical_solution"],
        "test_prefix": "",
        "test_suffix": "\n\n" + row["test"] + "\n\n" + f"check({row['entry_point']})\n",
        "entry_point": row["entry_point"],
    }


def mbpp_prompt(description: str, first_test: str) -> str:
    # bigcode-evaluation-harness's zero-shot MBPP prompt: the description and one test in a
    # docstring; the model writes the whole function after it.
    return f'"""\n{description.strip()}\n{first_test.strip()}\n"""\n'


def mbpp_problem(row: dict) -> dict:
    tests = [str(t) for t in row["test_list"]]
    ti = row.get("test_imports")  # a numpy array from parquet: no truthiness test
    imports = [] if ti is None else [str(t) for t in ti]
    # the sanitized config names the description "prompt", the full config "text"
    desc = row.get("prompt") or row.get("text")
    return {
        "task_id": f"Mbpp/{int(row['task_id'])}",
        "prompt": mbpp_prompt(desc, tests[0]),
        "stop": MBPP_STOPS,
        "canonical_completion": row["code"],
        "test_prefix": "\n".join(imports) + ("\n" if imports else ""),
        "test_suffix": "\n\n" + "\n".join(tests) + "\n",
    }


PROMPT_STYLE = {
    "humaneval": "verbatim (Codex paper)",
    "mbpp": "zero-shot docstring with the first test (bigcode-evaluation-harness)",
}


def stripped(problem: dict) -> dict:
    """HumanEval with the prompt's surrounding whitespace removed, as bigcode-evaluation-harness
    does: models whose tokenizer merges newlines with indentation (StarCoder family) emit
    end-of-text after a prompt ending in a bare newline. The program is still prompt +
    completion, so execution sees exactly what the model saw."""
    p = problem["prompt"]
    lead = len(p) - len(p.lstrip())
    core = p.strip()
    trailing = p[lead + len(core):]  # the whitespace the canonical solution expects first
    return {**problem, "prompt": core,
            "canonical_completion": trailing + problem["canonical_completion"]}


def fetch(out_dir: str, humaneval_rev: str | None, mbpp_rev: str | None) -> dict:
    import pandas as pd  # Kaggle has pandas + pyarrow
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    specs = [
        ("humaneval", HUMANEVAL_REPO, humaneval_rev, "openai_humaneval/test-", humaneval_problem),
        ("mbpp", MBPP_REPO, mbpp_rev, "sanitized/test-", mbpp_problem),
    ]
    for name, repo, rev, prefix, convert in specs:
        sha = api.dataset_info(repo, revision=rev).sha
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=sha)
                       if f.startswith(prefix) and f.endswith(".parquet"))
        if not files:
            raise SystemExit(f"{repo}@{sha}: no {prefix}*.parquet file")
        rows, file_hashes = [], {}
        for fn in files:
            p = hf_hub_download(repo, fn, repo_type="dataset", revision=sha)
            file_hashes[fn] = sha256_file(p)
            rows.extend(pd.read_parquet(p).to_dict("records"))
        problems = [convert(r) for r in rows]
        variants = [(name, problems, PROMPT_STYLE[name])]
        if name == "humaneval":
            variants.append(("humaneval-stripped", [stripped(p) for p in problems],
                             "prompt.strip() (bigcode-evaluation-harness)"))
        for vname, vprobs, style in variants:
            path = os.path.join(out_dir, f"{vname}.jsonl")
            write_jsonl(path, vprobs)
            manifest[vname] = {
                "repo": repo,
                "revision": sha,
                "split": "test",
                "config": "sanitized" if name == "mbpp" else "openai_humaneval",
                "files": file_hashes,
                "prompt_style": style,
                "problems_file": os.path.basename(path),
                "problems_sha256": sha256_file(path),
                "n_problems": len(vprobs),
            }
            print(f"{vname}: {repo}@{sha}, {len(vprobs)} problems -> {path}", flush=True)
    with open(os.path.join(out_dir, "data_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="directory for humaneval.jsonl, mbpp.jsonl, data_manifest.json")
    ap.add_argument("--humaneval-revision", default=None, help="dataset commit sha (default: current main)")
    ap.add_argument("--mbpp-revision", default=None, help="dataset commit sha (default: current main)")
    a = ap.parse_args(argv)
    fetch(a.out, a.humaneval_revision, a.mbpp_revision)


if __name__ == "__main__":
    main()
