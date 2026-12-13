"""
Tier 0: synthetic probability distributions.

Every generator returns a list[float] of length sigma that sums to 1 (within float error).
Random families take an explicit random.Random, so results never depend on global state.
Exact zeros can appear (underflow, or very spiky Dirichlet draws). The quantizers' policy is
that a p_i = 0 symbol keeps one tick, so zeros are part of the test, not an error.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterator

from checks import check_probability_distribution

Dist = list[float]


class NotApplicable(ValueError):
    """This family cannot produce a distribution for the requested sigma/params."""


def _normalize(weights: list[float]) -> Dist:
    for i, w in enumerate(weights):
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"weight[{i}] = {w} is not finite and non-negative")
    total = math.fsum(weights)
    
    if not total > 0:
        raise ValueError("weights sum to zero")
    return [w / total for w in weights]


def _dirichlet(k: int, alpha: float, rng: random.Random) -> Dist:
    
    while True:
        w = [rng.gammavariate(alpha, 1.0) for _ in range(k)]
        if math.fsum(w) > 0:
            return _normalize(w)


# deterministic families

def uniform(sigma: int, rng=None) -> Dist:
    return [1.0 / sigma] * sigma


def zipf(sigma: int, rng=None, s: float = 1.0) -> Dist:
    """p_i proportional to i^(-s), i = 1..sigma."""
    return _normalize([(i + 1) ** (-s) for i in range(sigma)])


def geometric(sigma: int, rng=None, r: float = 0.5) -> Dist:
    """p_i proportional to r^i. Underflows to exact 0.0 when i*log(r) is below about -745."""
    if not 0 < r < 1:
        raise ValueError("r must be in (0, 1)")
    return _normalize([r ** i for i in range(sigma)])


def near_deterministic(sigma: int, rng=None, dominant: float = 0.999) -> Dist:
    """One symbol holds `dominant`, the rest share the remainder equally."""
    if sigma < 2:
        raise NotApplicable("needs sigma >= 2")
    if not 0 < dominant < 1:
        raise ValueError("dominant must be in (0, 1)")
    rest = (1.0 - dominant) / (sigma - 1)
    return _normalize([dominant] + [rest] * (sigma - 1))


# random families

def dirichlet(sigma: int, rng: random.Random, alpha: float = 1.0) -> Dist:
    """alpha < 1: spiky, alpha = 1: uniform over the simplex, alpha > 1: smooth."""
    return _dirichlet(sigma, alpha, rng)


def softmax_logits(sigma: int, rng: random.Random, scale: float = 3.0, temp: float = 1.0) -> Dist:
    """softmax(z / temp) with z ~ N(0, scale^2): a cheap imitation of a neural model's output."""
    z = [rng.gauss(0.0, scale) / temp for _ in range(sigma)]
    zmax = max(z)
    return _normalize([math.exp(x - zmax) for x in z])


def head_tail(sigma: int, rng: random.Random, head: int = 5,
              head_mass: float = 0.9, s: float = 1.0) -> Dist:
    """`head` confident symbols share head_mass (random split); a Zipf(s) tail shares the rest."""
    if sigma <= head:
        raise NotApplicable(f"needs sigma > head ({head})")
    if not 0 < head_mass < 1:
        raise ValueError("head_mass must be in (0, 1)")
    head_p = [head_mass * x for x in _dirichlet(head, 1.0, rng)]
    tail_p = [(1.0 - head_mass) * x for x in zipf(sigma - head, s=s)]
    return _normalize(head_p + tail_p)


def dyadic(sigma: int, rng: random.Random, mode: str = "random") -> Dist:
    """
    Every p_i is an exact power of two (1/2, 1/4, ...). Built by repeatedly splitting one
    probability into two equal halves (floating-point halving is exact).
    mode='random': split a random entry (skewed, deep). mode='balanced': split the largest.
    Depth reaches sigma-1 in the worst case, so keep sigma <= ~60 for 'random'.
    """
    if mode not in ("random", "balanced"):
        raise ValueError("mode must be 'random' or 'balanced'")
    if mode == "random" and sigma > 60:
        raise NotApplicable("random dyadic gets too deep for sigma > 60")
    p = [1.0]
    while len(p) < sigma:
        i = rng.randrange(len(p)) if mode == "random" else max(range(len(p)), key=lambda j: (p[j], -j))
        half = p[i] / 2.0
        p[i] = half
        p.append(half)
    rng.shuffle(p)
    return p


def dyadic_exact_M(p: Dist) -> int:
    """Smallest power-of-two M for which a dyadic p can be represented exactly (overhead 0)."""
    return 1 << math.ceil(math.log2(1.0 / min(p)))


# ---------------------------------------------------------------- adversarial (depends on M)

def near_half_integer(sigma: int, M: int, rng: random.Random) -> Dist:
    """
    Every M*p_i is an integer + 0.5 (the worst case for rounding). If sigma is odd, one
    symbol gets an integer target. Needs M >= sigma.
    """
    if M < sigma:
        raise NotApplicable("needs M >= sigma")
    n_half = sigma - (sigma % 2)                 # number of symbols with a .5 target
    total = M - n_half // 2                      # integer parts must sum to this
    # random split of `total` into sigma non-negative integers (stars and bars)
    cuts = sorted(rng.sample(range(1, total + sigma), sigma - 1))
    edges = [0, *cuts, total + sigma]
    parts = [edges[i + 1] - edges[i] - 1 for i in range(sigma)]
    targets = [k + 0.5 for k in parts[:n_half]] + [float(k) for k in parts[n_half:]]
    if sigma % 2 and targets[-1] == 0:           # an integer target of 0 would make p = 0
        j = max(range(sigma - 1), key=lambda i: targets[i])
        targets[j] -= 1.0
        targets[-1] = 1.0
    return [t / M for t in targets]              # exact when M is a power of two


# ---------------------------------------------------------------- registry and grid

FAMILIES: dict[str, tuple[Callable[..., Dist], bool]] = {
    # name: (function, uses_randomness)
    "uniform": (uniform, False),
    "zipf": (zipf, False),
    "geometric": (geometric, False),
    "near_deterministic": (near_deterministic, False),
    "dirichlet": (dirichlet, True),
    "softmax_logits": (softmax_logits, True),
    "head_tail": (head_tail, True),
    "dyadic": (dyadic, True),
}

DEFAULT_GRID: list[tuple[str, dict]] = [
    ("uniform", {}),
    ("zipf", {"s": 0.8}), ("zipf", {"s": 1.0}), ("zipf", {"s": 1.5}),
    ("geometric", {"r": 0.5}), ("geometric", {"r": 0.9}), ("geometric", {"r": 0.99}),
    ("near_deterministic", {"dominant": 0.9}), ("near_deterministic", {"dominant": 0.999}),
    ("dirichlet", {"alpha": 0.1}), ("dirichlet", {"alpha": 1.0}), ("dirichlet", {"alpha": 10.0}),
    ("softmax_logits", {"scale": 1.0}), ("softmax_logits", {"scale": 3.0}), ("softmax_logits", {"scale": 6.0}),
    ("head_tail", {"head_mass": 0.9}), ("head_tail", {"head_mass": 0.99}),
    ("dyadic", {"mode": "random"}), ("dyadic", {"mode": "balanced"}),
]


def _params_label(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "-"


@dataclass(frozen=True)
class Instance:
    dist_id: str
    family: str
    params: dict
    sigma: int
    index: int
    p: Dist


def generate(family: str, sigma: int, seed_key: str = "0", **params) -> Dist:
    """One validated distribution. The rng is derived from seed_key, so it is reproducible."""
    fn, _ = FAMILIES[family]
    p = fn(sigma, random.Random(seed_key), **params)
    check_probability_distribution(p, f"{family}({_params_label(params)}, sigma={sigma})")
    if len(p) != sigma:
        raise AssertionError(f"{family} returned {len(p)} symbols, expected {sigma}")
    return p


def iter_distributions(sigmas, grid=DEFAULT_GRID, instances: int = 50, seed: int = 0) -> Iterator[Instance]:
    """
    Yield every (family, params, sigma) cell. Random families give `instances` draws each,
    deterministic ones give one. Each draw has its own seed string, so results do not depend
    on iteration order or on which other cells you run.
    """
    for family, params in grid:
        _, is_random = FAMILIES[family]
        for sigma in sigmas:
            for i in range(instances if is_random else 1):
                dist_id = f"{family}|{_params_label(params)}|sigma={sigma}|i={i}"
                try:
                    p = generate(family, sigma, seed_key=f"{seed}|{dist_id}", **params)
                except NotApplicable:
                    break                                  # this cell does not exist; skip it
                yield Instance(dist_id, family, dict(params), sigma, i, p)