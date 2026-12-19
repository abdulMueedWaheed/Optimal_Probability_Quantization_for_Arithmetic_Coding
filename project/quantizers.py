import math, heapq
from typing import Sequence, Iterator
from itertools import combinations

from checks import *
from utils import _overhead

def naive_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")

    f = [max(1, math.floor(pi * M + 0.5)) for pi in p]

    diff = sum(f) - M
    
    if diff > 0:
        # Same largest-first repair, without rescanning a large vocabulary per tick.
        heap = [(-n, i) for i, n in enumerate(f) if n > 1]
        heapq.heapify(heap)
        for _ in range(diff):
            _, i = heap[0]
            f[i] -= 1
            if f[i] == 1:
                heapq.heappop(heap)
            else:
                heapq.heapreplace(heap, (-f[i], i))
    elif diff < 0:
        # The first winner stays largest after every increment.
        f[max(range(sigma), key=f.__getitem__)] -= diff

    return f


def largest_remainder_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")

    x = [pi * M for pi in p]                       # compute each product once
    f = [max(1, math.floor(xi)) for xi in x]
    diff = sum(f) - M

    if diff < 0:
        winners = heapq.nsmallest(-diff, range(sigma),
                                  key=lambda j: (-(x[j] - f[j]), j))
        for j in winners:
            f[j] += 1
    
    elif diff > 0:
        heap = [(x[j] - f[j], j) for j in range(sigma) if f[j] > 1]
        heapq.heapify(heap)
        while diff > 0:
            _, j = heapq.heappop(heap)
            f[j] -= 1
            diff -= 1
            if f[j] > 1:
                heapq.heappush(heap, (x[j] - f[j], j))

    #check_quantization_output(p, f, M)
    return f


def greedy_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")
    
    f = [1] * sigma

    # max-heap via negated gain; ties break on lowest index automatically
    heap = [(-p[j] * math.log1p(1.0 / f[j]), j) for j in range(sigma) if p[j] > 0]
    heapq.heapify(heap)

    for _ in range(M - sigma):
        _, j = heap[0]
        f[j] += 1
        heapq.heapreplace(heap, (-p[j] * math.log1p(1.0 / f[j]), j))

    check_quantization_output(p, f, M)
    return f


def all_valid_f(sigma: int, M: int) -> Iterator[tuple]:
    """Every tuple of sigma integers >= 1 summing to M (stars and bars)."""

    for cuts in combinations(range(1, M), sigma - 1):
    
        edges = (0, *cuts, M)
        yield tuple(edges[i + 1] - edges[i] for i in range(sigma))


def brute_force_quantizer(p: Sequence[float], M: int) -> list[int]:

    check_probability_distribution(p, "p")
    sigma = len(p)

    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")
    
    best = min(all_valid_f(sigma, M), key=lambda f: _overhead(p, f, M))
    return list(best)


def _ticks_above(pi: float, lam: float, cap: int) -> int:
    """Number of integers k >= 1 with pi*ln(1+1/k) > lam, i.e. k < 1/expm1(lam/pi)."""
    if pi <= 0:
        return 0
    x = lam / pi
    if x > 700:                  # expm1 would overflow; no tick can beat lam
        return 0
    e = math.expm1(x)
    if e <= 0:                   # lam so small that 1/e is infinite
        return cap
    kmax = 1.0 / e
    if kmax > cap + 1:           # never need more than cap extra ticks
        return cap
    return max(0, math.ceil(kmax) - 1)

def _counts(p, lam, cap):
    return [1 + _ticks_above(pi, lam, cap) for pi in p]

def threshold_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")
    cap = M - sigma + 1          # one more than any symbol can legally get

    hi = max(p) * math.log(2.0)  # no gain exceeds this, so T(hi) = sigma <= M
    f = [1] * sigma
    if M > sigma:
        lo = hi / 2.0            # exponential search: halve until T(lo) > M
        while sum(_counts(p, lo, cap)) <= M:
            lo /= 2.0
        for _ in range(200):     # bisect, invariant T(lo) > M >= T(hi)
            mid = (lo + hi) / 2.0
            if mid <= lo or mid >= hi:
                break
            if sum(_counts(p, mid, cap)) <= M:
                hi = mid
            else:
                lo = mid
        f = _counts(p, hi, cap)

    # spend leftover ticks with the greedy rule (also absorbs float error near ties)
    leftover = M - sum(f)
    if leftover > 0:
        heap = [(-p[j] * math.log1p(1.0 / f[j]), j) for j in range(sigma) if p[j] > 0]
        heapq.heapify(heap)
        for _ in range(leftover):
            _, j = heap[0]
            f[j] += 1
            heapq.heapreplace(heap, (-p[j] * math.log1p(1.0 / f[j]), j))

    check_quantization_output(p, f, M)
    return f