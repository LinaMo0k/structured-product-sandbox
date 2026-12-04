"""
Payoff framework: one specification for every defined-outcome and autocallable structure in scope.

Each structure is a small frozen dataclass. Terminal (European) structures map the reference
asset's price return over the outcome period, R, to the product's gross return:

    Buffer(cap, buffer, buffer_start)         standard / deep / ultra buffers (engine.pricing.buffer_payoff)
    Floor(cap, floor)                         losses limited to `floor`, upside capped
    Accelerated(participation, cap, buffer)   participation x upside up to `cap`, optional buffer
    DualDirectional(cap, buffer)              losses inside the buffer are paid as gains

Terminal structures also list their kinks(): the returns at which the payoff changes slope, so
engine.structures can price any of them exactly as a combination of listed options.

Path-dependent structures map a path of reference levels (relative to the start, one column per
observation date) to dated cash flows:

    Autocall(tenor_years, obs_per_year, autocall_level, coupon_barrier, protection_barrier,
             coupon, memory, first_call_obs)

Underlyings (what the payoff is written on):

    PriceIndex()                                   the index without dividends (listed buffer ETFs)
    DecrementIndex(decrement)                      total return minus a fixed decrement a year (swap-based)
    VolTargetIndex(target_vol, max_leverage, lookback)   equity scaled daily to a volatility target

    Product(payoff, underlying, tenor_years, reference, name)   one structure, ready to price

All returns are gross of fees and in decimals. `describe(spec)` gives a one-line summary.
Self-check (no data needed):  python engine/payoffs.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


# ------------------------------------------------------------------------------- terminal
@dataclass(frozen=True)
class Buffer:
    """Upside to `cap`; losses from -buffer_start to -(buffer_start + buffer) absorbed."""
    cap: float
    buffer: float
    buffer_start: float = 0.0

    def payoff(self, R):
        R = np.asarray(R, dtype=float)
        a, b = self.buffer_start, self.buffer
        return np.select([R >= 0, R >= -a, R >= -(a + b)],
                         [np.minimum(R, self.cap), R, np.full_like(R, -a)], default=R + b)

    def kinks(self):
        return _finite([-(self.buffer_start + self.buffer), -self.buffer_start, 0.0, self.cap])


@dataclass(frozen=True)
class Floor:
    """Upside to `cap`; the loss is never larger than `floor` (e.g. 0.10 = at most -10%)."""
    cap: float
    floor: float

    def payoff(self, R):
        R = np.asarray(R, dtype=float)
        return np.where(R >= 0, np.minimum(R, self.cap), np.maximum(R, -self.floor))

    def kinks(self):
        return _finite([-self.floor, 0.0, self.cap])


@dataclass(frozen=True)
class Accelerated:
    """`participation` x the upside, up to `cap` (cap on the product return); downside 1:1
    after an optional buffer."""
    participation: float
    cap: float
    buffer: float = 0.0

    def payoff(self, R):
        R = np.asarray(R, dtype=float)
        down = np.where(R >= -self.buffer, 0.0, R + self.buffer)
        return np.where(R >= 0, np.minimum(self.participation * R, self.cap), down)

    def kinks(self):
        return _finite([-self.buffer, 0.0, self.cap / self.participation if self.participation > 0 else np.inf])


@dataclass(frozen=True)
class DualDirectional:
    """Upside to `cap`; a loss inside the buffer is paid as a gain of the same size;
    beyond the buffer the loss is reduced by the buffer."""
    cap: float
    buffer: float

    def payoff(self, R):
        R = np.asarray(R, dtype=float)
        return np.select([R >= 0, R >= -self.buffer], [np.minimum(R, self.cap), -R], default=R + self.buffer)

    def kinks(self):
        return _finite([-self.buffer, 0.0, self.cap])


def _finite(xs):
    return sorted({float(x) for x in xs if np.isfinite(x) and x > -1})


# ------------------------------------------------------------------------------- path-dependent
@dataclass(frozen=True)
class Autocall:
    """Autocallable note on a price index, observed `obs_per_year` times a year.

    On each observation date k (level L_k relative to the start):
      * coupon: if L_k >= coupon_barrier, pay coupon / obs_per_year (plus every coupon missed so
        far when memory=True); otherwise the coupon is missed;
      * call: from observation `first_call_obs` on, if L_k >= autocall_level the note repays par
        and ends (the final date is maturity, not a call).
    At maturity, if not called: par if L_T >= protection_barrier, otherwise L_T (full loss from the start).
    """
    tenor_years: float = 2.0
    obs_per_year: int = 4
    autocall_level: float = 1.0
    coupon_barrier: float = 0.70
    protection_barrier: float = 0.70
    coupon: float = 0.08
    memory: bool = True
    first_call_obs: int = 1

    @property
    def n_obs(self) -> int:
        return int(round(self.tenor_years * self.obs_per_year))

    @property
    def times(self) -> np.ndarray:
        return np.arange(1, self.n_obs + 1) / self.obs_per_year

    def cashflows(self, levels, coupon: float | None = None) -> dict:
        """levels: (n_paths, n_obs) reference level / start level on each observation date.
        Returns principal and coupon cash flows per observation (n_paths, n_obs), plus
        coupon units (number of coupon periods paid, for solving the fair coupon), the
        observation at which each path ends, and whether it was called."""
        L = np.atleast_2d(np.asarray(levels, dtype=float))
        n, K = L.shape
        if K != self.n_obs:
            raise ValueError(f"expected {self.n_obs} observations, got {K}")
        c = (self.coupon if coupon is None else coupon) / self.obs_per_year
        alive = np.ones(n, dtype=bool)
        missed = np.zeros(n)
        units = np.zeros((n, K))
        principal = np.zeros((n, K))
        end_obs = np.full(n, K)
        called = np.zeros(n, dtype=bool)
        for k in range(K):
            pay = alive & (L[:, k] >= self.coupon_barrier)
            units[pay, k] = 1 + (missed[pay] if self.memory else 0)
            missed = np.where(pay, 0, missed + alive)
            if k < K - 1:
                call = alive & (k + 1 >= self.first_call_obs) & (L[:, k] >= self.autocall_level)
                principal[call, k] = 1.0
                end_obs[call] = k + 1
                called |= call
                alive &= ~call
        last = alive
        principal[last, K - 1] = np.where(L[last, K - 1] >= self.protection_barrier, 1.0, L[last, K - 1])
        return {"principal": principal, "coupon_units": units, "coupon_cash": units * c,
                "end_obs": end_obs, "called": called}

    def outcome(self, levels, coupon: float | None = None) -> dict:
        """Undiscounted summary per path: total return, life in years, annualised return,
        coupons paid, final principal."""
        cf = self.cashflows(levels, coupon)
        total = cf["principal"].sum(1) + cf["coupon_cash"].sum(1) - 1
        life = cf["end_obs"] / self.obs_per_year
        return {"total_return": total, "life_years": life,
                "ann_return": np.sign(1 + total) * np.abs(1 + total) ** (1 / life) - 1,
                "coupons_paid": cf["coupon_units"].sum(1), "final_principal": cf["principal"].sum(1),
                "called": cf["called"], "end_obs": cf["end_obs"]}


# ------------------------------------------------------------------------------- underlyings
@dataclass(frozen=True)
class PriceIndex:
    """The index without dividends, as listed buffer ETFs hold it (a deep in-the-money FLEX call).
    The fund gives up the dividends, which fund the option overlay."""

    def label(self) -> str:
        return "price index"


@dataclass(frozen=True)
class DecrementIndex:
    """Total-return index less a fixed `decrement` a year (0.05 = 5%), the kind of index banks write
    swap-based notes on. The decrement is known in advance, so dividend risk is gone and the forward
    is S * exp((r - d) T). It plays the role dividends play for a price index: the decrement funds
    the overlay, and the investor gives it up. With d above the dividend yield q the budget is
    larger (higher caps), but the index trails the total return by d - q a year."""
    decrement: float = 0.05

    def label(self) -> str:
        return f"{self.decrement:.0%} decrement index"

    def levels(self, tr_levels, times):
        """Index level relative to the start, from total-return levels (relative) at `times` (years)."""
        return np.asarray(tr_levels, dtype=float) * np.exp(-self.decrement * np.asarray(times, dtype=float))


@dataclass(frozen=True)
class VolTargetIndex:
    """Equity total return scaled each day to a volatility target, the rest in cash:
        exposure_t = min(max_leverage, target_vol / realised vol of the last `lookback` days),
    set with information up to the day before. Its own volatility stays near the target, so options
    on it are cheap; in a sell-off it cuts exposure after volatility has already risen."""
    target_vol: float = 0.10
    max_leverage: float = 1.5
    lookback: int = 20

    def label(self) -> str:
        return f"{self.target_vol:.0%} vol-target index"

    def levels(self, equity_returns, cash_returns, init_vol=None):
        """equity_returns: (n_paths, n_days) simple daily total returns; cash_returns: daily cash
        return, scalar or (n_days,). init_vol: annual vol assumed before the first `lookback` days
        (scalar or (n_paths,)); default target_vol. Returns (levels, exposure), levels relative to start."""
        r = np.atleast_2d(np.asarray(equity_returns, dtype=float))
        n, T = r.shape
        L = self.lookback
        v0 = np.broadcast_to(np.asarray(self.target_vol if init_vol is None else init_vol, dtype=float), (n,))
        pad = np.repeat((v0 ** 2 / 252.0)[:, None], L, axis=1)            # pseudo-history before day 0
        sq = np.concatenate([pad, r ** 2], axis=1)
        cs = np.concatenate([np.zeros((n, 1)), np.cumsum(sq, axis=1)], axis=1)
        var = (cs[:, L:L + T] - cs[:, 0:T]) / L                            # the L days before day t
        vol = np.sqrt(np.maximum(var * 252.0, 1e-12))
        w = np.minimum(self.max_leverage, self.target_vol / vol)
        cash = np.broadcast_to(np.asarray(cash_returns, dtype=float), (T,))
        ret = w * r + (1 - w) * cash
        return np.cumprod(1 + ret, axis=1), w


@dataclass(frozen=True)
class Product:
    """One structure ready to price: a payoff on an underlying, over `tenor_years`, on `reference`
    (SPX, NDX or RUT)."""
    payoff: object
    underlying: object = field(default_factory=PriceIndex)
    tenor_years: float = 1.0
    reference: str = "SPX"
    name: str = ""


PAYOFFS = {c.__name__: c for c in (Buffer, Floor, Accelerated, DualDirectional, Autocall)}


def describe(spec) -> str:
    return f"{type(spec).__name__}(" + ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                                for k, v in asdict(spec).items()) + ")"


# ------------------------------------------------------------------------------- self-check
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine.pricing import buffer_payoff

    R = np.linspace(-0.6, 0.6, 1201)
    for cap, b, a in [(0.15, 0.10, 0.0), (0.12, 0.15, 0.0), (0.10, 0.30, 0.05), (np.inf, 0.09, 0.0)]:
        assert np.allclose(Buffer(cap, b, a).payoff(R), buffer_payoff(R, cap, b, a)), (cap, b, a)
    f = Floor(0.10, 0.10).payoff(R)
    assert f.min() == -0.10 and f.max() == 0.10
    acc = Accelerated(2.0, 0.20).payoff(np.array([0.05, 0.15, -0.10]))
    assert np.allclose(acc, [0.10, 0.20, -0.10])
    dd = DualDirectional(0.10, 0.10).payoff(np.array([-0.05, -0.20, 0.30]))
    assert np.allclose(dd, [0.05, -0.10, 0.10])

    ac = Autocall(tenor_years=1, obs_per_year=4, coupon=0.08)       # 2% per quarter
    paths = np.array([[1.05, 1.10, 1.10, 1.10],    # called at the first observation
                      [0.65, 0.90, 1.01, 1.00],    # missed coupon recovered (memory), called at obs 3
                      [0.90, 0.80, 0.75, 0.72],    # all coupons, matures above the barrier
                      [0.90, 0.80, 0.60, 0.50]])   # two coupons, then loss at maturity
    o = ac.outcome(paths)
    assert np.allclose(o["total_return"], [0.02, 0.06, 0.08, -0.46]), o["total_return"]
    assert np.allclose(o["life_years"], [0.25, 0.75, 1.0, 1.0])
    print("payoffs: all checks passed (Buffer matches engine.pricing.buffer_payoff exactly)")
    for s in (Buffer(0.15, 0.10), Floor(0.12, 0.10), Accelerated(3.0, 0.15), DualDirectional(0.10, 0.10), Autocall()):
        print("  ", describe(s))
