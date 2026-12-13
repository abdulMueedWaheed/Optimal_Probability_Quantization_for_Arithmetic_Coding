import pytest

from checks import check_quantization_output
from quantizers import (
    naive_quantizer,
    largest_remainder_quantizer,
    greedy_quantizer,
    brute_force_quantizer,
    threshold_quantizer,
)

QUANTIZERS = [
    naive_quantizer,
    largest_remainder_quantizer,
    greedy_quantizer,
    brute_force_quantizer,
    threshold_quantizer,
]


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


@pytest.mark.parametrize(
    "quantizer",
    QUANTIZERS,
    ids=lambda quantizer: quantizer.__name__,
)
@pytest.mark.parametrize(
    ("p", "M"),
    [
        ([0.7, 0.2, 0.1], 8),
        ([0.0, 0.5, 0.5], 8),
        ([1.0], 1),
        ([0.1, 0.2, 0.3, 0.4], 4),
    ],
)
def test_quantizers_satisfy_output_contract(quantizer, p, M):
    result = quantizer(p, M)

    check_quantization_output(p, result, M)


@pytest.mark.parametrize(
    "quantizer",
    QUANTIZERS,
    ids=lambda quantizer: quantizer.__name__,
)
def test_quantizers_reject_invalid_distribution(quantizer):
    with pytest.raises(ValueError):
        quantizer([0.2, 0.2], 8)


@pytest.mark.parametrize(
    "quantizer",
    QUANTIZERS,
    ids=lambda quantizer: quantizer.__name__,
)
def test_quantizers_reject_infeasible_alphabet(quantizer):
    with pytest.raises(ValueError, match="infeasible"):
        quantizer([0.5, 0.3, 0.2], 2)
