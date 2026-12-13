import math
import random
from itertools import combinations
from typing import Iterator


def random_cases(
    n: int,
    max_sigma: int = 5,
    max_M: int = 32,
    seed: int = 0,
    zero_prob: float = 0.1,
) -> Iterator[tuple[list[float], int]]:

    rng = random.Random(seed)
    produced = 0

    while produced < n:
        sigma = rng.randint(2, max_sigma)

        Ms = [
            1 << k
            for k in range(1, 40)
            if sigma <= (1 << k) <= max_M
        ]

        if not Ms:
            raise ValueError("No valid quantization levels for sigma")

        M = rng.choice(Ms)

        alpha = rng.choice([0.3, 1.0, 3.0])

        w = [
            rng.gammavariate(alpha, 1.0)
            for _ in range(sigma)
        ]

        w = [
            0.0 if rng.random() < zero_prob else x
            for x in w
        ]

        total = math.fsum(w)

        if total == 0:
            continue

        produced += 1
        yield [x / total for x in w], M