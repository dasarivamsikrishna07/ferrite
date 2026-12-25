"""python -m ember_eval {fetch|sanity|gen-hf|evaluate} ..."""

import sys


def main():
    cmds = ("fetch", "sanity", "gen-hf", "evaluate")
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(f"usage: python -m ember_eval {{{'|'.join(cmds)}}} ...")
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "fetch":
        from .datasets import main as m
        m(rest)
    elif cmd == "gen-hf":
        from .hf_generate import main as m
        m(rest)
    elif cmd == "evaluate":
        from .evaluate import main as m
        m(rest)
    else:
        import argparse

        from .evaluate import sanity_completions
        ap = argparse.ArgumentParser(prog="ember_eval sanity")
        ap.add_argument("--problems", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--kind", choices=["canonical", "empty"], required=True)
        a = ap.parse_args(rest)
        sanity_completions(a.problems, a.out, a.kind)


if __name__ == "__main__":
    main()
