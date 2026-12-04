"""Payoff and scoring checks: no data needed. Each answer is worked out by hand."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.payoffs import Accelerated, Autocall, Buffer, DualDirectional, Floor  # noqa: E402
from engine.pricing import buffer_payoff  # noqa: E402

R = np.linspace(-0.6, 0.6, 1201)


def test_buffer_matches_pricer():
    for cap, b, a in [(0.15, 0.10, 0.0), (0.12, 0.15, 0.0), (0.10, 0.30, 0.05), (np.inf, 0.09, 0.0)]:
        assert np.allclose(Buffer(cap, b, a).payoff(R), buffer_payoff(R, cap, b, a)), (cap, b, a)


def test_buffer_hand_cases():
    b = Buffer(cap=0.15, buffer=0.10)
    assert np.allclose(b.payoff([0.20, 0.05, -0.05, -0.10, -0.30]), [0.15, 0.05, 0.0, 0.0, -0.20])
    ultra = Buffer(cap=0.12, buffer=0.30, buffer_start=0.05)      # loses the first 5%, then 30% buffered
    assert np.allclose(ultra.payoff([-0.03, -0.20, -0.50]), [-0.03, -0.05, -0.20])


def test_floor():
    f = Floor(cap=0.10, floor=0.10).payoff(R)
    assert f.min() == -0.10 and f.max() == 0.10


def test_accelerated():
    assert np.allclose(Accelerated(2.0, 0.20).payoff([0.05, 0.15, -0.10]), [0.10, 0.20, -0.10])
    assert np.allclose(Accelerated(3.0, 0.15, buffer=0.09).payoff([-0.05, -0.20]), [0.0, -0.11])


def test_dual_directional():
    assert np.allclose(DualDirectional(0.10, 0.10).payoff([-0.05, -0.20, 0.30]), [0.05, -0.10, 0.10])


def test_autocall_paths():
    ac = Autocall(tenor_years=1, obs_per_year=4, coupon=0.08)        # 2% a quarter
    paths = np.array([[1.05, 1.10, 1.10, 1.10],    # called at the first observation
                      [0.65, 0.90, 1.01, 1.00],    # missed coupon paid later (memory), called at obs 3
                      [0.90, 0.80, 0.75, 0.72],    # all coupons, matures above the barrier
                      [0.90, 0.80, 0.60, 0.50]])   # two coupons, then loss at maturity
    o = ac.outcome(paths)
    assert np.allclose(o["total_return"], [0.02, 0.06, 0.08, -0.46])
    assert np.allclose(o["life_years"], [0.25, 0.75, 1.0, 1.0])
    assert list(o["called"]) == [True, True, False, False]


def test_autocall_no_memory():
    ac = Autocall(tenor_years=1, obs_per_year=4, coupon=0.08, memory=False)
    o = ac.outcome(np.array([[0.65, 0.90, 1.01, 1.00]]))
    assert np.allclose(o["total_return"], [0.04])                   # the missed coupon is lost


def test_teardown_scores_rank_within_peers():
    import pandas as pd
    from engine.teardown import score
    df = pd.DataFrame({"g": ["a", "a", "a", "b"], "x": [1.0, 2.0, 3.0, 5.0], "y": [3.0, 2.0, 1.0, 1.0]})
    out = score(df, "g", {"x": True, "y": False})
    a = out[out.g.eq("a")]
    assert list(a.score) == [0.0, 50.0, 100.0]                        # best on both pillars scores 100
    assert out[out.g.eq("b")].score.isna().all()                     # a group of one is not scored


def test_regime_bands():
    from engine.regimes import regime_of
    assert list(regime_of([10, 14.99, 15, 24.99, 25, 60])) == [0, 0, 1, 1, 2, 2]
