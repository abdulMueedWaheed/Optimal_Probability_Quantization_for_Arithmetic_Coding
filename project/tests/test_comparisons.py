from tests.generators import random_cases
from quantizers import (
    greedy_quantizer,
    brute_force_quantizer,
    largest_remainder_quantizer,
    naive_quantizer,
    threshold_quantizer,
)

from tests.comparison_utils import compare_quantizers


def test_greedy_optimality():

    cases = random_cases(500, seed=1)

    compare_quantizers(
        candidate=greedy_quantizer,
        reference=brute_force_quantizer,
        cases=cases,
        expect="equal",
    )


def test_heuristics_against_optimum():

    for quantizer in (
        largest_remainder_quantizer,
        naive_quantizer,
    ):

        compare_quantizers(
            candidate=quantizer,
            reference=brute_force_quantizer,
            cases=random_cases(500, seed=1),
            expect="not_better",
        )


def test_greedy_against_baselines():

    compare_quantizers(
        candidate=greedy_quantizer,
        reference=largest_remainder_quantizer,
        cases=random_cases(
            300,
            max_sigma=40,
            max_M=1024,
            seed=2,
        ),
        expect="not_worse",
    )


def test_threshold_matches_greedy():

    compare_quantizers(
        candidate=threshold_quantizer,
        reference=greedy_quantizer,
        cases=random_cases(
            300,
            max_sigma=40,
            max_M=1024,
            seed=2,
        ),
        expect="equal",
    )