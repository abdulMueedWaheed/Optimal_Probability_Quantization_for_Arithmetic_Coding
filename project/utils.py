from typing import Sequence
import math

from checks import check_probability_distribution, check_quantization_output

def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p || q) in bits. Returns inf if q_i = 0 where p_i > 0."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    
    check_probability_distribution(p, "p")
    check_probability_distribution(q, "q")
    
    terms = []
    
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            return math.inf
        terms.append(pi * math.log2(pi / qi))
    
    return max(0.0, math.fsum(terms))


def quantization_overhead(p: Sequence[float], f: Sequence[int], M: int) -> int:
    check_quantization_output(p, f, M)

    return kl_divergence(p, [x / M for x in f])


def approx(a, b, tol=1e-3):
    return abs(a - b) < tol


def _overhead(p, f, M) -> float:
    return math.fsum(pi * math.log2(pi * M / fi) for pi, fi in zip(p, f) if pi > 0)
