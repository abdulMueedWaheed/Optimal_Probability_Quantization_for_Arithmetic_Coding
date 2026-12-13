import math

from utils import (
    approx,
    kl_divergence,
    quantization_overhead,
)


def test_kl_divergence():

    # Identical distributions
    p = [0.4, 0.2, 0.1, 0.25, 0.05]
    assert kl_divergence(p, p) == 0.0

    # Hand-computed value
    assert approx(
        kl_divergence([0.5, 0.5], [0.25, 0.75]),
        0.2075,
        1e-4
    )

    # Asymmetry
    assert (
        kl_divergence([0.5, 0.5], [0.25, 0.75])
        !=
        kl_divergence([0.25, 0.75], [0.5, 0.5])
    )

    # Infinite divergence
    assert kl_divergence(
        [0.5, 0.5],
        [1.0, 0.0]
    ) == math.inf


def test_quantization_overhead():

    p = [0.7, 0.2, 0.1]

    assert approx(
        quantization_overhead(p, [5, 2, 1], 8),
        0.0179,
        1e-4
    )

    assert approx(
        quantization_overhead(p, [6, 1, 1], 8),
        0.0337,
        1e-4
    )