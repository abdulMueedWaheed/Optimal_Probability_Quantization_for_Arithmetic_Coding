import random

from utils import kl_divergence
from tests.generators import random_cases


def test_kl_non_negative():

    rng = random.Random(42)

    for _ in range(1000):

        a = [rng.random() for _ in range(5)]
        b = [rng.random() for _ in range(5)]

        a = [x / sum(a) for x in a]
        b = [x / sum(b) for x in b]

        assert kl_divergence(a, b) >= 0


def test_random_quantization_contracts():

    from checks import check_quantization_output
    from quantizers import greedy_quantizer

    for p, M in random_cases(500):

        result = greedy_quantizer(p, M)

        check_quantization_output(p, result, M)