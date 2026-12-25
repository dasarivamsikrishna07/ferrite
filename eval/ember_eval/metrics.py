"""pass@k (Chen et al. 2021, "Evaluating Large Language Models Trained on Code", eq. 1).

For one problem with n samples of which c pass, the unbiased estimator of pass@k is

    1 - C(n - c, k) / C(n, k)

computed in the numerically stable product form from the paper's Figure 3:

    1 - prod_{i = n - c + 1}^{n} (1 - k / i)

The benchmark score is the mean over problems. pass@k is only defined for k <= n; this module
refuses to report it otherwise instead of silently returning a biased number.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem: n samples, c of them correct."""
    if not (0 <= c <= n):
        raise ValueError(f"need 0 <= c <= n, got n={n} c={c}")
    if not (1 <= k <= n):
        raise ValueError(f"pass@{k} needs at least k samples per problem, got n={n}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def mean_pass_at_k(counts: Sequence[tuple[int, int]], k: int) -> float:
    """Mean pass@k over problems given (n, c) per problem."""
    if not counts:
        raise ValueError("no problems")
    return sum(pass_at_k(n, c, k) for n, c in counts) / len(counts)


def scores(counts: Sequence[tuple[int, int]], ks: Iterable[int] = (1, 10, 100)) -> dict:
    """pass@k for every k in ks that every problem has enough samples for."""
    n_min = min(n for n, _ in counts)
    return {f"pass@{k}": mean_pass_at_k(counts, k) for k in ks if k <= n_min}
