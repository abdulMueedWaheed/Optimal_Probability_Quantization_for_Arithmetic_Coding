import math

from checks import check_probability_distribution, check_quantization_output
from utils import quantization_overhead, kl_divergence, approx
from quantizers import naive_quantizer, largest_remainder_quantizer

def all_tests():
    # 1. identical distributions -> exactly 0
    p = [0.4, 0.2, 0.1, 0.25, 0.05]
    assert kl_divergence(p, p) == 0.0

    # 2. hand-computed value: KL((.5,.5) || (.25,.75)) = 0.2075 bits
    assert approx(kl_divergence([0.5, 0.5], [0.25, 0.75]), 0.2075, 1e-4)

    # 3. asymmetry: KL(p||q) != KL(q||p) in general
    assert kl_divergence([0.5, 0.5], [0.25, 0.75]) != kl_divergence([0.25, 0.75], [0.5, 0.5])

    # 4. never negative, even on random inputs
    import random
    for _ in range(1000):
        a = [random.random() for _ in range(5)]; b = [random.random() for _ in range(5)]
        a = [x / sum(a) for x in a]; b = [x / sum(b) for x in b]
        assert kl_divergence(a, b) >= 0

    # 5. infinite when q rules out something p allows
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == math.inf

    # 6. the worked example from before: (5,2,1) vs (6,1,1) with M = 8
    p3 = [0.7, 0.2, 0.1]
    assert approx(quantization_overhead(p3, [5, 2, 1], 8), 0.0179, 1e-4)
    assert approx(quantization_overhead(p3, [6, 1, 1], 8), 0.0337, 1e-4)

    # 7. the contract rejects bad outputs
    for bad in ([6, 2, 1], [5, 3, 0], [5.0, 2, 1]):   # wrong sum, zero, float
        try:
            check_quantization_output(p3, bad, 8); raise AssertionError("should have failed")
        except (ValueError, TypeError):
            pass
    
    assert naive_quantizer([0.7, 0.2, 0.1], 8) == [5, 2, 1]
    assert naive_quantizer([0.4, 0.3, 0.3], 8) == [4, 2, 2]

    p = [0.4, 0.3, 0.3]
    M = 8

    print("testing on: ", p)
    print("output: ", largest_remainder_quantizer(p, M))

    q = [0.97, 0.01, 0.01, 0.01]
    print("\ntesting on: ", q)
    print("output: ", largest_remainder_quantizer(q, M))
    
    print("all tests passed")