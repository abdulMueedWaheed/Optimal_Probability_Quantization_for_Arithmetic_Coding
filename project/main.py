from tests.test_math import *
from tests.test_contracts import *
from tests.test_quantizers import *
from tests.test_properties import *
from tests.test_comparisons import *


def main():

    test_kl_divergence()
    test_quantization_overhead()

    test_invalid_quantization_outputs()

    test_naive_quantizer()
    test_largest_remainder_quantizer()

    test_kl_non_negative()
    test_random_quantization_contracts()

    test_greedy_optimality()
    test_heuristics_against_optimum()
    test_greedy_against_baselines()
    test_threshold_matches_greedy()

    print("All tests passed!")


if __name__ == "__main__":
    main()