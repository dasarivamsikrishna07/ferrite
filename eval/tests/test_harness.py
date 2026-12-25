"""Unit tests (stdlib only): pass@k against the closed form, truncation, program assembly.

    python -m unittest discover -s eval/tests -t eval
"""

import math
import unittest

from ember_eval import metrics
from ember_eval.datasets import humaneval_problem, mbpp_problem
from ember_eval.execution import program
from ember_eval.stops import HUMANEVAL_STOPS, MBPP_STOPS, truncate


def closed_form(n, c, k):
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


class PassAtK(unittest.TestCase):
    def test_matches_closed_form(self):
        for n in (1, 2, 5, 10, 20, 200):
            for c in range(n + 1):
                for k in (1, 10, 100):
                    if k <= n:
                        self.assertAlmostEqual(metrics.pass_at_k(n, c, k), closed_form(n, c, k), 12)

    def test_pass_at_1_is_fraction_correct(self):
        self.assertAlmostEqual(metrics.pass_at_k(20, 7, 1), 7 / 20)

    def test_extremes(self):
        self.assertEqual(metrics.pass_at_k(10, 0, 10), 0.0)
        self.assertEqual(metrics.pass_at_k(10, 1, 10), 1.0)

    def test_k_above_n_refused(self):
        with self.assertRaises(ValueError):
            metrics.pass_at_k(5, 1, 10)
        self.assertEqual(set(metrics.scores([(5, 1), (5, 0)])), {"pass@1"})

    def test_mean(self):
        self.assertAlmostEqual(metrics.mean_pass_at_k([(1, 1), (1, 0)], 1), 0.5)


class Truncation(unittest.TestCase):
    def test_earliest_stop_wins(self):
        t = "    return x\n\nprint(f(1))\ndef g():\n"
        self.assertEqual(truncate(t, HUMANEVAL_STOPS), "    return x\n")

    def test_indented_not_cut(self):
        t = "    if x:\n        return 1\n    # note\n    return 2\n"
        self.assertEqual(truncate(t, HUMANEVAL_STOPS), t)

    def test_mbpp_keeps_helpers(self):
        t = "def a():\n    return 1\ndef b():\n    return a()\nassert b() == 1\n"
        self.assertEqual(truncate(t, MBPP_STOPS), "def a():\n    return 1\ndef b():\n    return a()")

    def test_eos(self):
        self.assertEqual(truncate("    return 1<|endoftext|>junk", HUMANEVAL_STOPS), "    return 1")


class Programs(unittest.TestCase):
    def test_humaneval_program(self):
        p = humaneval_problem({"task_id": "HumanEval/x", "prompt": "def f(a):\n",
                               "canonical_solution": "    return a\n",
                               "test": "def check(c):\n    assert c(1) == 1\n", "entry_point": "f"})
        code = program(p, p["canonical_completion"])
        ns = {}
        exec(compile(code, "prog", "exec"), ns)  # trusted literal code, not model output
        self.assertIn("check(f)", code)

    def test_stripped_canonical_still_runs(self):
        from ember_eval.datasets import stripped
        p = stripped(humaneval_problem({"task_id": "HumanEval/x", "prompt": "def f(a):\n    \"\"\"doc\"\"\"\n",
                                        "canonical_solution": "    return a\n",
                                        "test": "def check(c):\n    assert c(1) == 1\n",
                                        "entry_point": "f"}))
        self.assertTrue(p["prompt"].endswith('"""'))
        exec(compile(program(p, p["canonical_completion"]), "prog", "exec"), {})

    def test_mbpp_program(self):
        p = mbpp_problem({"task_id": 7, "prompt": "Add one.", "code": "def inc(x):\n    return x + 1",
                          "test_imports": ["import math"], "test_list": ["assert inc(1) == 2"]})
        self.assertTrue(p["prompt"].startswith('"""\nAdd one.\nassert inc(1) == 2\n"""\n'))
        code = program(p, p["canonical_completion"])
        self.assertTrue(code.startswith("import math\n"))
        exec(compile(code, "prog", "exec"), {})


if __name__ == "__main__":
    unittest.main()
