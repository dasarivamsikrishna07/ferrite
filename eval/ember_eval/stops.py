"""Stop sequences and post-hoc truncation, shared by every generator so all models are cut the
same way.

A generator may stop early when it sees a stop sequence (to save compute), but the completion
that is scored is always `truncate(raw, stops)`: everything before the earliest occurrence of any
stop sequence. Generators record the raw text too, so truncation can be audited or redone.
"""

from __future__ import annotations

from typing import Sequence

# HumanEval: the Codex paper's list ("\nclass", "\ndef", "\n#", "\nif", "\nprint") plus the
# decorator and markdown-fence stops used by bigcode-evaluation-harness. A completion is the
# function body, so any new top-level statement ends it. Indented lines ("\n    if") never match.
HUMANEVAL_STOPS = ["\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<|endoftext|>"]

# MBPP: the completion is a whole program after a docstring prompt, so "\ndef" must NOT stop it
# (helper functions are allowed). This is bigcode-evaluation-harness's MBPP list.
MBPP_STOPS = ["\nclass", "\nassert", '\n"""', "\nprint", "\nif", "\n<|/", "\n```", "<|endoftext|>"]


def first_stop(text: str, stops: Sequence[str]) -> int | None:
    """Index of the earliest stop sequence in text, or None."""
    best = None
    for s in stops:
        i = text.find(s)
        if i != -1 and (best is None or i < best):
            best = i
    return best


def truncate(text: str, stops: Sequence[str]) -> str:
    """Text before the earliest stop sequence (the whole text if none occurs)."""
    i = first_stop(text, stops)
    return text if i is None else text[:i]
