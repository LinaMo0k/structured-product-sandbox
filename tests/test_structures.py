"""Checks of the step-9 pricer, the Heston model and the new underlyings. No data needed."""
import sys
from datetime import date
from math import exp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.heston import HestonParams, price as heston_price, simulate  # noqa: E402
from engine.payoffs import (Accelerated, Buffer, DecrementIndex, DualDirectional, Floor, Product,  # noqa: E402
                            VolTargetIndex)
from engine.pricing import Market, bs, solve_cap  # noqa: E402
from engine.structures import _crossings, _kinks_x, _solve, pv_piecewise, pv_terminal  # noqa: E402


def _market(vol=0.18, skew=-0.25, r=0.04, q=0.015, T=1.0):
    x = np.linspace(-1.5, 1.0, 101)
    return Market(date(2025, 1, 2), 100.0, r, q, T, x, np.maximum(vol + skew * x, 0.05))


def test_exact_pricer_matches_cap_solver():
    m = _market()
    for b in (0.10, 0.15):
        cap = _solve(lambda c: pv_terminal(Product(Buffer(c, b)), m), 1.0)
        assert abs(cap - solve_cap(m, b)) < 1e-6, (b, cap, solve_cap(m, b))


def test_cost_identity_holds_for_every_payoff():
    m = _market()
    for p in (Product(Buffer(0.12, 0.10)), Product(Floor(0.10, 0.10)), Product(Accelerated(2.0, 0.15)),
              Product(DualDirectional(0.09, 0.10)), Product(Accelerated(1.3, np.inf, 0.10), DecrementIndex(0.05))):
        mm = m if not isinstance(p.underlying, DecrementIndex) else Market(m.date, m.S, m.r, 0.05, m.T, m.log_m, m.iv)
        f = lambda x, p=p: p.payoff.payoff(x - 1.0)  # noqa: E731
        kx = _kinks_x(p) + _crossings(p)
        prot = pv_piecewise(lambda x: np.maximum(f(x) - (x - 1), 0), kx, mm)
        give = pv_piecewise(lambda x: np.maximum((x - 1) - f(x), 0), kx, mm)
        lhs = pv_terminal(p, m)
        rhs = exp(-mm.q * mm.T) + prot - give
        assert abs(lhs - rhs) < 1e-9, (p, lhs, rhs)


def test_replication_prices_a_single_call():
    m = _market()
    pv = pv_piecewise(lambda x: np.maximum(x - 1.05, 0.0), [1.05], m)
    assert abs(pv - m.price("C", 1.05)) < 1e-12


def test_heston_reduces_to_black_scholes():
    p = HestonParams(v0=0.04, kappa=2, theta=0.04, xi=1e-4, rho=-0.5)
    for K in (80.0, 100.0, 120.0):
        assert abs(float(heston_price(p, "C", 100, K, 1, 0.03, 0.01)[0]) - bs("C", 100, K, 1, 0.03, 0.01, 0.2)) < 2e-3


def test_heston_monte_carlo_matches_closed_form():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.05, xi=0.8, rho=-0.7)
    lv, _, _ = simulate(p, 0.03, 0.01, 1.0, 252, 20000, seed=3)
    for k in (0.9, 1.0, 1.1):
        mc = exp(-0.03) * np.maximum(lv[:, -1] - k, 0).mean()
        cf = float(heston_price(p, "C", 1.0, k, 1.0, 0.03, 0.01)[0])
        assert abs(mc - cf) < 0.003, (k, mc, cf)


def test_decrement_index_levels():
    assert np.allclose(DecrementIndex(0.05).levels([1.10], [1.0]), [1.10 * exp(-0.05)])


def test_vol_target_exposure():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.20 / np.sqrt(252), size=(1, 2000))          # 20% vol equity
    lv, w = VolTargetIndex(0.10, 1.5, 20).levels(r, 0.0, init_vol=0.20)
    assert abs(np.median(w[0, 20:]) - 0.5) < 0.05                    # ~ 10% / 20%
    assert w.max() <= 1.5 + 1e-12
