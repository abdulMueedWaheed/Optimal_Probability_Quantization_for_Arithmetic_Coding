from typing import Sequence
import math

TOL = 1e-9

def check_probability_distribution(A: Sequence[float], name: str = "p", tol: float = TOL) -> None:
    # check empty distribution
    if(len(A) == 0):
        raise ValueError(f"The given distribution {name}, can not be empty!");
    # check values
    for i, x in enumerate(A):
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"{name}[{i}] = {x} is not a finite non-negative number")
    
    # check sum to 1
    s = math.fsum(A)
    if abs(s - 1.0) > tol:
        raise ValueError(f"{name} sums to {s!r}, expected 1")


def check_quantization_output(A: Sequence[float], f: Sequence[int], M: int) -> None:
    sigma = len(A)
    check_probability_distribution(A, "A")

    if M <= 0 or (M & (M - 1)) != 0:
        raise ValueError(f"M = {M} should be a positive power of 2")
    
    if M < sigma:
        raise ValueError(f"Value of M = {M} is smaller than alphabet size {sigma}")
    
    for i, x in enumerate(f):
        if not isinstance(x, int):
            raise TypeError(f"f[{i}] = {x!r} is not an int")
        if x < 1:
            raise ValueError(f"f[{i}] = {x} < 1: symbol would be unencodable")
    
    if sum(f) != M:
        raise ValueError(f"sum(f) = {sum(f)}, expected {M}")



