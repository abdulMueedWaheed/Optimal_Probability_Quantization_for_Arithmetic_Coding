import math, random
import pytest

from distributions.synthetic import (
    DEFAULT_GRID, FAMILIES, NotApplicable, dyadic, dyadic_exact_M,
    generate, iter_distributions, near_half_integer
)

from checks import check_probability_distribution
from quantizers import greedy_quantizer
from utils import _overhead

SIGMAS = [2, 3, 16, 64, 256]


def test_every_family_valid_for_every_applicable_sigma():
    count = 0
    for inst in iter_distributions(SIGMAS, instances=5, seed=1):
        check_probability_distribution(inst.p, inst.dist_id)
        assert len(inst.p) == inst.sigma
        count += 1
    assert count > 100


def test_reproducible_and_order_independent():
    a = [i.p for i in iter_distributions([16], instances=3, seed=7)]
    b = [i.p for i in iter_distributions([16], instances=3, seed=7)]
    assert a == b
    # one cell alone gives the same draw as inside the full grid
    full = {i.dist_id: i.p for i in iter_distributions([16], instances=3, seed=7)}
    key = "dirichlet|alpha=1.0|sigma=16|i=2"
    assert generate("dirichlet", 16, seed_key=f"7|{key}", alpha=1.0) == full[key]


def test_different_seeds_differ():
    a = generate("dirichlet", 16, seed_key="a")
    b = generate("dirichlet", 16, seed_key="b")
    assert a != b


def test_shapes():
    assert generate("uniform", 8) == [0.125] * 8
    z = generate("zipf", 100, s=1.0)
    assert all(z[i] >= z[i + 1] for i in range(99))
    g = generate("geometric", 10, r=0.5)
    assert all(abs(g[i] / g[i + 1] - 2.0) < 1e-9 for i in range(9))
    nd = generate("near_deterministic", 5, dominant=0.999)
    assert nd[0] == pytest.approx(0.999) and nd[1] == pytest.approx(0.00025)


def test_not_applicable_raises():
    with pytest.raises(NotApplicable):
        generate("head_tail", 5, head=5)
    with pytest.raises(NotApplicable):
        generate("dyadic", 100, mode="random")


@pytest.mark.parametrize("mode", ["random", "balanced"])
def test_dyadic_is_exactly_powers_of_two_and_sums_to_one(mode):
    for seed in range(20):
        p = dyadic(20, random.Random(seed), mode=mode)
        assert math.fsum(p) == 1.0                     # exact, not approximate
        for x in p:
            m, e = math.frexp(x)
            assert m == 0.5                            # mantissa 0.5 means x = 2^(e-1)


def test_dyadic_has_zero_overhead_when_M_is_large_enough():
    for seed in range(30):
        p = dyadic(12, random.Random(seed), mode="random")
        M = dyadic_exact_M(p)
        f = greedy_quantizer(p, M)
        assert f == [round(x * M) for x in p]
        assert _overhead(p, f, M) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("sigma", [2, 3, 7, 8])
def test_near_half_integer_targets(sigma):
    rng = random.Random(sigma)
    for M in [16, 64, 1024, 1 << 20]:
        p = near_half_integer(sigma, M, rng)
        check_probability_distribution(p)
        assert all(x > 0 for x in p)
        frac = [(x * M) % 1.0 for x in p]
        n_half = sigma - sigma % 2
        assert all(f == 0.5 for f in frac[:n_half])
        assert all(f == 0.0 for f in frac[n_half:])