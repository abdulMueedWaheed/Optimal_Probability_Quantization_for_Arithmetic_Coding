import math
import pytest

import runner_core as rt
from distributions.synthetic import generate
from quantizers import _overhead, greedy_quantizer     # adjust if your oracle's KL lives elsewhere


def test_overhead_zero_when_exactly_representable():
    assert rt.overhead_bits([0.5, 0.25, 0.25], [2, 1, 1], 4) == 0.0


def test_overhead_matches_hand_computed_values():
    p = [0.7, 0.2, 0.1]
    assert rt.overhead_bits(p, [5, 2, 1], 8) == pytest.approx(0.0179, abs=1e-4)
    assert rt.overhead_bits(p, [6, 1, 1], 8) == pytest.approx(0.0337, abs=1e-4)


@pytest.mark.parametrize("family,params", [
    ("dirichlet", {"alpha": 0.1}), ("dirichlet", {"alpha": 1.0}), ("zipf", {"s": 1.5}),
    ("geometric", {"r": 0.5}), ("softmax_logits", {"scale": 6.0}), ("head_tail", {"head_mass": 0.99}),
])
def test_stable_overhead_agrees_with_textbook_formula(family, params):
    for seed in range(5):
        p = generate(family, 64, seed_key=str(seed), **params)
        for M in (64, 1024, 1 << 14):
            f = greedy_quantizer(p, M)
            assert rt.overhead_bits(p, f, M) == pytest.approx(_overhead(p, f, M), abs=1e-12)


def test_tiny_probabilities_do_not_crash():
    """Regression: p*M/f below ~1e-16 made log1p(-1) raise 'math domain error'."""
    p = [1.0 - 3e-300, 1e-300, 1e-300, 1e-300]
    f = [1021, 1, 1, 1]
    assert math.isfinite(rt.overhead_bits(p, f, 1024))
    assert rt.overhead_bits([1.0, 0.0], [1023, 1], 1024) > 0       # exact zero: mass given to a p=0 symbol


def test_overhead_is_never_negative_even_when_tiny():
    p = generate("zipf", 256, s=1.0)
    for k in range(10, 36, 4):
        f = rt.threshold_quantizer(p, 1 << k)
        assert rt.overhead_bits(p, f, 1 << k) >= 0.0


def test_m_values():
    assert rt.m_values(2, 5) == [2, 4, 8, 16, 32]
    assert rt.m_values(5, 5) == [8, 16, 32]
    assert rt.m_values(256, 8) == [256]
    assert rt.m_values(300, 8) == []


def test_floor_stats():
    n, mass = rt.floor_stats([0.97, 0.01, 0.01, 0.01], [5, 1, 1, 1], 8)
    assert n == 3 and mass == pytest.approx(3 * (1 / 8 - 0.01))


def test_consistency_checks():
    assert rt.consistency_errors({"naive": 0.3, "greedy": 0.1, "threshold": 0.1}) == []
    assert rt.consistency_errors({"greedy": 0.1, "threshold": 0.2})
    assert rt.consistency_errors({"naive": 0.05, "greedy": 0.1, "threshold": 0.1})


def test_a_failing_quantizer_is_recorded_not_raised(monkeypatch):
    def broken(p, M):
        raise RuntimeError("boom")
    monkeypatch.setitem(rt.QUANTIZERS, "naive", broken)
    rows, overheads = rt.run_group([0.5, 0.5], 4, ["naive", "greedy"], 1, 18)
    assert "boom" in rows[0]["error"] and "naive" not in overheads
    assert rows[1]["error"] == "" and "greedy" in overheads


def test_greedy_is_skipped_above_its_cap():
    rows, _ = rt.run_group([0.5, 0.5], 1 << 10, ["greedy", "threshold"], 1, greedy_kmax=8)
    assert [r["quantizer"] for r in rows] == ["threshold"]