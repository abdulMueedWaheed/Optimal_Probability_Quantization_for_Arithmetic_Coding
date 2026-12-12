import math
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
    check_quantization_output(p, f, M)
    return f


def largest_remainder_quantizer(p: Sequence[float], M: int) -> list[int]:
    check_probability_distribution(p, "p")
    sigma = len(p)
    if M < sigma:
        raise ValueError(f"infeasible: M = {M} < alphabet size {sigma}")

    f = [max(1, math.floor(pi * M)) for pi in p]
    print("Floors: ", f)

    diff = sum(f) - M

    # too few ticks: give to the largest
    if diff < 0:
        i = max(range(sigma), key=lambda j: (((p[j] * M) - f[j]), -j))
        f[i] += 1
        diff += 1
    
    # too many ticks: take from the largest that can spare one
    if diff > 0:
        i = min(range(sigma), key=lambda j: (((p[j] * M) - f[j]), -j))
        f[i] -= 1
        diff -= 1
    
    check_quantization_output(p, f, M)
    return f



p = [0.4, 0.3, 0.3]
M = 8

print("testing on: ", p)
print("output: ", largest_remainder_quantizer(p, M))

q = [0.97, 0.1, 0.1, 0.1]
print("\ntesting on: ", q)
print("output: ", largest_remainder_quantizer(q, M))

def greedy_quantizer(p: Sequence[float], M: int) -> list[int]:
    pass