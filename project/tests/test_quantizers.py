from quantizers import (
    naive_quantizer,
    largest_remainder_quantizer,
)


def test_naive_quantizer():

    assert naive_quantizer(
        [0.7, 0.2, 0.1], 8
    ) == [5, 2, 1]

    assert naive_quantizer(
        [0.4, 0.3, 0.3], 8
    ) == [4, 2, 2]


def test_largest_remainder_quantizer():

    p = [0.4, 0.3, 0.3]
    M = 8

    assert largest_remainder_quantizer(p, M) == [3, 3, 2]

    q = [0.97, 0.01, 0.01, 0.01]

    result = largest_remainder_quantizer(q, 8)

    assert sum(result) == 8