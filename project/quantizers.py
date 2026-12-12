import math, heapq
from typing import Sequence

from checks import check_probability_distribution, check_quantization_output

def naive_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")

    f = [max(1, math.floor(pi * M + 0.5)) for pi in p]

    diff = sum(f) - M
    
    # too many ticks: take from the largest that can spare one
    while diff > 0: 
        i = max((j for j in range(sigma) if f[j] > 1), key=lambda j: (f[j], -j))
        f[i] -= 1
        diff -= 1
    
    # too few ticks: give to the largest
    while diff < 0:
        i = max(range(sigma), key=lambda j: (f[j], -j))
        f[i] += 1
        diff += 1

    # the contract, asserted every time
    #check_quantization_output(p, f, M)
    return f


def largest_remainder_quantizer(p, M):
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
    pass