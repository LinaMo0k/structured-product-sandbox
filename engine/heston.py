"""
Heston stochastic-volatility model: priced in closed form, fitted to one date's SVI smile, and
simulated for path-dependent structures (autocalls, volatility-target indices).

    dS/S = (r - q) dt + sqrt(v) dW1
    dv   = kappa (theta - v) dt + xi sqrt(v) dW2,     corr(dW1, dW2) = rho

Why Heston: a single implied volatility per path ignores that volatility rises when the market
falls. Heston keeps that link (rho < 0) and, once fitted, reprices the listed smile at the
maturities it was fitted to, so path-dependent prices are consistent with the options market.

    p = fit(markets)                 markets: {T: engine.pricing.Market} on one date
    paths = simulate(p, S0=1, r=..., q=..., T=2, steps_per_year=252, n_paths=20000)

European prices use Lewis's (2001) single-integral formula with the "little trap"
characteristic function (Albrecher et al., 2007). Pure numpy.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from math import exp, log, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.pricing import bs  # noqa: E402
from engine.surface import _nelder_mead  # noqa: E402

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
U = np.linspace(1e-6, 120.0, 1200)                 # integration grid for Lewis's formula
FIT_MONEYNESS = np.array([0.70, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20])


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    fit_rmse_vol: float = float("nan")              # vol points, across the fitted options

    def as_dict(self) -> dict:
        return asdict(self)


def _cf(u, T, p: HestonParams):
    """Characteristic function of ln(S_T / F_T)."""
    k, th, xi, rho, v0 = p.kappa, p.theta, p.xi, p.rho, p.v0
    iu = 1j * u
    b = k - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = k * th / xi ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)                        # no drift term: ln(S_T / F) is a martingale log


def call_forward(p: HestonParams, T: float, k_fwd) -> np.ndarray:
    """Undiscounted call value per unit forward, strike K = k_fwd * F (array)."""
    k_fwd = np.atleast_1d(np.asarray(k_fwd, dtype=float))
    x = -np.log(k_fwd)                               # ln(F / K)
    phi = _cf(U - 0.5j, T, p)
    integrand = np.real(np.exp(1j * np.outer(x, U)) * phi[None, :]) / (U ** 2 + 0.25)
    integral = _trapz(integrand, U, axis=1)
    return 1 - np.sqrt(k_fwd) / np.pi * integral


def price(p: HestonParams, cp: str, S: float, K, T: float, r: float, q: float):
    F = S * exp((r - q) * T)
    df = exp(-r * T)
    c = df * F * call_forward(p, T, np.asarray(K, dtype=float) / F)
    return c if cp == "C" else c - df * (F - np.asarray(K, dtype=float))


# ------------------------------------------------------------------------------- fitting
def _targets(markets: dict):
    rows = []
    for T, m in sorted(markets.items()):
        for k in FIT_MONEYNESS:
            K = k * m.S
            cp = "C" if K >= m.F else "P"
            vol = m.vol(K)
            mkt = bs(cp, m.S, K, T, m.r, m.q, vol)
            d1 = (log(m.S / K) + (m.r - m.q + 0.5 * vol * vol) * T) / (vol * sqrt(T))
            vega = m.S * exp(-m.q * T) * exp(-0.5 * d1 * d1) / sqrt(2 * np.pi) * sqrt(T)
            rows.append((T, K, cp, mkt, max(vega, 1e-4 * m.S), m.S, m.r, m.q, vol))
    return rows


def _unpack(x) -> HestonParams:
    v0, kappa, theta, xi = np.exp(np.clip(x[:4], -12, 3))
    return HestonParams(v0=v0, kappa=kappa, theta=theta, xi=min(xi, 4.0), rho=float(np.tanh(x[4])))


def fit(markets: dict, start: HestonParams | None = None, iters: int = 400) -> HestonParams:
    """Least squares in vol points (price error / vega) over FIT_MONEYNESS at every maturity given."""
    rows = _targets(markets)
    Ts = sorted({r[0] for r in rows})
    atm = [markets[T].vol(markets[T].F) for T in Ts]
    s = start or HestonParams(v0=atm[0] ** 2, kappa=1.5, theta=atm[-1] ** 2, xi=0.8, rho=-0.7)
    x0 = np.array([log(s.v0), log(s.kappa), log(s.theta), log(s.xi), np.arctanh(np.clip(s.rho, -0.99, 0.99))])

    by_T = {}
    for r in rows:
        by_T.setdefault(r[0], []).append(r)

    def errors(p):
        out = []
        for T, rs in by_T.items():
            S, rr, qq = rs[0][5], rs[0][6], rs[0][7]
            for cp in ("C", "P"):
                sel = [x for x in rs if x[2] == cp]
                if not sel:
                    continue
                K = np.array([x[1] for x in sel])
                model = price(p, cp, S, K, T, rr, qq)
                out.extend((model - np.array([x[3] for x in sel])) / np.array([x[4] for x in sel]))
        return np.array(out)

    def obj(x):
        p = _unpack(x)
        e = errors(p)
        if not np.all(np.isfinite(e)):
            return 1e6
        return float(np.mean(e ** 2))

    x, _ = _nelder_mead(obj, x0, np.array([0.3, 0.5, 0.3, 0.4, 0.3]), iters=iters)
    p = _unpack(x)
    rmse = float(np.sqrt(np.mean(errors(p) ** 2)))
    return HestonParams(p.v0, p.kappa, p.theta, p.xi, p.rho, fit_rmse_vol=rmse)


# ------------------------------------------------------------------------------- simulation
def simulate(p: HestonParams, r: float, q: float, T: float, steps_per_year: int = 252,
             n_paths: int = 20000, seed: int = 7):
    """Risk-neutral paths. Returns (levels (n_paths, n_steps) = S_t / S_0 after each step,
    variance (n_paths, n_steps), dt). Full-truncation Euler for v, log-Euler for S, antithetic."""
    n_steps = int(round(T * steps_per_year))
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    logS = np.zeros(2 * half)
    v = np.full(2 * half, p.v0)
    levels = np.empty((2 * half, n_steps))
    var = np.empty((2 * half, n_steps))
    sq = sqrt(max(1 - p.rho ** 2, 0.0))
    for t in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        z1 = np.concatenate([z1, -z1])
        z2 = np.concatenate([z2, -z2])
        w2 = p.rho * z1 + sq * z2
        vp = np.maximum(v, 0.0)
        logS += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * w2
        levels[:, t] = np.exp(logS)
        var[:, t] = np.maximum(v, 0.0)
    return levels, var, dt
