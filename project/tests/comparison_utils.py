
import math

from checks import check_quantization_output
from utils import _overhead

from typing import Callable, Iterable, Sequence


Quantizer = Callable[[Sequence[float], int], list[int]]


def compare_quantizers(
    candidate: Quantizer,
    reference: Quantizer,
    cases: Iterable[tuple[list[float], int]],
    expect: str = "equal",
    exact_f: bool = False,
    tol: float = 1e-12,
) -> dict:
    """
    expect (relationship between overheads):
      'equal'      candidate == reference
      'not_better' candidate >= reference
      'not_worse'  candidate <= reference

    exact_f: also require identical f vectors.
    """

    assert expect in ("equal", "not_better", "not_worse")

    n = n_exact = 0
    gaps = []

    for p, M in cases:
        f_c = candidate(p, M)
        f_r = reference(p, M)

        # Contract + determinism
        check_quantization_output(p, f_c, M)

        assert candidate(p, M) == f_c, (
            f"Non-deterministic output for p={p}, M={M}"
        )

        o_c = _overhead(p, f_c, M)
        o_r = _overhead(p, f_r, M)

        gap = o_c - o_r

        ok = {
            "equal": abs(gap) <= tol,
            "not_better": gap >= -tol,
            "not_worse": gap <= tol,
        }[expect]

        if exact_f:
            ok = ok and f_c == f_r

        if not ok:
            raise AssertionError(
                f"Expectation '{expect}' failed\n"
                f"  p = {p}\n"
                f"  M = {M}\n"
                f"  candidate f = {f_c}, overhead = {o_c:.12f}\n"
                f"  reference f = {f_r}, overhead = {o_r:.12f}"
            )

        n += 1
        n_exact += abs(gap) <= tol
        gaps.append(gap)

    return {
        "cases": n,
        "matched_reference": n_exact,
        "max_gap": max(gaps, default=0.0),
        "mean_gap": math.fsum(gaps) / n if n else 0.0,
    }
