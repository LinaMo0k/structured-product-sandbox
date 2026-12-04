"""
Autocallables (sponsor priority 2, Oct 2026): what a standard S&P 500 autocallable note pays,
how it would have turned out, and how the one listed autocallable ETF in the master list compares.

1. Fair coupon. For every monthly start from 1996 to Aug 2025, solve the coupon that makes the
   note worth par, by Monte Carlo under the market's own inputs on that date: the 2-year zero rate,
   the S&P 500 dividend yield, and the 2-year implied volatility read off the listed surface
   (engine.pricing.load_markets). Two volatilities are reported:
     * at the protection barrier (the base case: the note's value is dominated by the
       knock-in put it sells, whose price is set by the volatility near the barrier);
     * at the money, for comparison.
   A single volatility per path ignores the skew's dynamics, so these are first-pass fair
   coupons; a stochastic-volatility model comes with the Monte Carlo regime step. Coupons are
   before the issuer's margin (typically 1-3% of notional), so notes sold to investors pay less.
2. Back-test. Each monthly note, at its fair coupon, is run on the S&P 500's actual price path:
   called early or not, coupons paid or missed, loss at maturity. Compared with the S&P 500
   total return over the same life, split by VIX at launch. Vintages still running are left out.
   Monthly vintages overlap, so the statistics are descriptive.
3. Fund check. Calamos CAIE (the only autocallable ETF in results/fund_master.csv) against SPY
   since its launch: return, distribution yield, upside and downside capture, drawdown.

Structures: SPECS below (engine.payoffs.Autocall), 2-year notes so the listed surface covers them.
Outputs (results/): autocall_coupons.csv, autocall_vintages.csv, autocall_summary.csv,
                    autocall_fund_check.csv, autocall_coupons.png, autocall_outcomes.png
"""
from __future__ import annotations

import sys
from math import exp
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.canonical import ROOT, connect  # noqa: E402
from engine.payoffs import Autocall, describe  # noqa: E402
from engine.pricing import load_markets  # noqa: E402
from engine.surface import monthly_starts  # noqa: E402
from engine.teardown import window_stats  # noqa: E402

RESULTS = ROOT / "results"
TENOR_DAYS = 730
SPECS = {
    "70% barrier": Autocall(tenor_years=2, obs_per_year=4, autocall_level=1.0, coupon_barrier=0.70,
                            protection_barrier=0.70, memory=True, first_call_obs=1),
    "60% barrier": Autocall(tenor_years=2, obs_per_year=4, autocall_level=1.0, coupon_barrier=0.60,
                            protection_barrier=0.60, memory=True, first_call_obs=1),
}
N_PATHS, SEED = 20000, 11
AUTOCALL_FUNDS = ("CAIE",)


# ------------------------------------------------------------------------------- 1. fair coupon
def _normals(n_obs: int) -> np.ndarray:
    z = np.random.default_rng(SEED).standard_normal((N_PATHS // 2, n_obs))
    return np.vstack([z, -z])                 # antithetic; same draws every date (smooth history)


def fair_coupon(spec: Autocall, r: float, q: float, vol: float, z: np.ndarray) -> float:
    """Annual coupon at which the note's present value equals par (GBM, risk-neutral)."""
    dt = 1 / spec.obs_per_year
    L = np.exp(np.cumsum((r - q - 0.5 * vol ** 2) * dt + vol * np.sqrt(dt) * z, axis=1))
    cf = spec.cashflows(L, coupon=0.0)
    disc = np.exp(-r * spec.times)
    pv_principal = (cf["principal"] @ disc).mean()
    pv_unit = (cf["coupon_units"] @ disc).mean() / spec.obs_per_year   # PV of 1.0 of annual coupon
    return float((1 - pv_principal) / pv_unit)


def coupons(con) -> pd.DataFrame:
    starts = monthly_starts(con, "SPX")
    mk = load_markets(con, "SPX", starts, tenor_days=TENOR_DAYS)
    z = {name: _normals(s.n_obs) for name, s in SPECS.items()}
    rows = []
    for d in starts:
        m = mk.get(d)
        if m is None:
            continue
        row = {"date": d, "spx": m.S, "r_2y": m.r, "q": m.q, "atm_vol_2y": m.vol(m.F)}
        for name, s in SPECS.items():
            v_b = m.vol(s.protection_barrier * m.S)
            row[f"vol_barrier_{name}"] = v_b
            row[f"coupon_{name}"] = fair_coupon(s, m.r, m.q, v_b, z[name])
            row[f"coupon_atm_vol_{name}"] = fair_coupon(s, m.r, m.q, row["atm_vol_2y"], z[name])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- 2. back-test
def vintages(con, cp: pd.DataFrame) -> pd.DataFrame:
    spot = con.sql("select date, close from canon.spot where underlying = 'SPX' order by date").df()
    spot = pd.Series(spot.close.to_numpy(), index=pd.to_datetime(spot.date))
    tr = con.sql("select date, tr_level from canon.total_return_index where underlying = 'SPX' order by date").df()
    tr = pd.Series(tr.tr_level.to_numpy(), index=pd.to_datetime(tr.date))
    vix = con.sql("select date, vix from canon.vol_index order by date").df()
    vix = pd.Series(vix.vix.to_numpy(), index=pd.to_datetime(vix.date))
    last = spot.index.max()
    rows = []
    for c in cp.to_dict("records"):
        d = pd.Timestamp(c["date"])
        for name, s in SPECS.items():
            obs = [d + pd.DateOffset(months=int(round(12 * t))) for t in s.times]
            known = [o for o in obs if o <= last]
            L = np.array([spot.asof(o) / c["spx"] for o in known])
            coupon = float(c[f"coupon_{name}"])
            # finished if called on a known date, or matured
            hit = [k for k in range(len(known)) if k + 1 >= s.first_call_obs and k < s.n_obs - 1
                   and L[k] >= s.autocall_level]
            done = bool(hit) or len(known) == s.n_obs
            row = {"vintage": d, "structure": name, "coupon": coupon, "vix": float(vix.asof(d)), "finished": done}
            if done:
                full = np.concatenate([L, np.full(s.n_obs - len(L), np.nan)])  # unused tail if called
                full = np.where(np.isnan(full), 1.0, full)
                o = s.outcome(full[None, :], coupon=coupon)
                end = obs[int(o["end_obs"][0]) - 1]
                life = float(o["life_years"][0])
                spx_tr = tr.asof(end) / tr.asof(d) - 1
                row.update({
                    "called": bool(o["called"][0]), "life_years": life, "end": end.date(),
                    "coupons_paid": float(o["coupons_paid"][0]), "coupons_possible": int(o["end_obs"][0]),
                    "final_principal": float(o["final_principal"][0]),
                    "total_return": float(o["total_return"][0]), "ann_return": float(o["ann_return"][0]),
                    "spx_price_return": float(spot.asof(end) / c["spx"] - 1),
                    "spx_tr": spx_tr, "spx_tr_ann": (1 + spx_tr) ** (1 / life) - 1,
                    "outcome": ("Called early" if o["called"][0] else
                                "Matured, par repaid" if o["final_principal"][0] >= 1 else "Matured with loss")})
            rows.append(row)
    return pd.DataFrame(rows)


def summary(v: pd.DataFrame) -> pd.DataFrame:
    v = v[v.finished]
    regimes = {"All": lambda x: x, "VIX < 15": lambda x: x[x.vix < 15],
               "VIX 15-25": lambda x: x[(x.vix >= 15) & (x.vix < 25)], "VIX >= 25": lambda x: x[x.vix >= 25]}
    rows = []
    for name, g in v.groupby("structure", sort=False):
        for reg, f in regimes.items():
            x = f(g)
            if x.empty:
                continue
            rows.append({
                "structure": name, "regime": reg, "vintages": len(x), "coupon_median": x.coupon.median(),
                "called_share": x.called.mean(), "life_years_mean": x.life_years.mean(),
                "coupon_hit_rate": x.coupons_paid.sum() / x.coupons_possible.sum(),
                "loss_share": (x.final_principal < 1).mean(), "worst_total_return": x.total_return.min(),
                "total_return_mean": x.total_return.mean(), "spx_tr_same_life_mean": x.spx_tr.mean(),
                "ann_return_median": x.ann_return.median(), "spx_tr_ann_median": x.spx_tr_ann.median(),
                "ann_return_mean": x.ann_return.mean(), "spx_tr_ann_mean": x.spx_tr_ann.mean(),
                "beat_spx_share": (x.ann_return > x.spx_tr_ann).mean(),
                "ann_return_vol": x.ann_return.std(), "spx_tr_ann_vol": x.spx_tr_ann.std()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- 3. fund check
def fund_check(con) -> pd.DataFrame:
    fund = con.sql("select date, ticker, adj_close, close, dividends from canon.fund_price").df()
    ref = con.sql("select date, tr_level from canon.reference_total_return where ticker = 'SPY'").df()
    fun = con.sql("select date, sofr from canon.funding").df()
    for d in (fund, ref, fun):
        d["date"] = pd.to_datetime(d["date"])
    ref = ref.set_index("date").tr_level.sort_index()
    rows = []
    for t in AUTOCALL_FUNDS:
        f = fund[fund.ticker.eq(t)].set_index("date").sort_index()
        if f.empty:
            continue
        end = min(f.index.max(), ref.index.max())
        months = (end.to_period("M") - f.index.min().to_period("M")).n
        rf = float(fun[(fun.date >= f.index.min()) & (fun.date <= end)].sofr.mean())
        s = window_stats(f.adj_close, ref, end, months, rf)
        last = f[f.index > end - pd.Timedelta(days=365)]
        rows.append({"ticker": t, "reference": "SPY", "inception": f.index.min().date(), "end": end.date(),
                     "months": months, **s,
                     "ttm_yield": last.dividends.fillna(0).sum() / f.close.asof(end),
                     "price_return": f.close.asof(end) / f.close.iloc[0] - 1})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- charts
def charts(cp: pd.DataFrame, v: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"70% barrier": "#1F4E79", "60% barrier": "#D9822B"}
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    for name in SPECS:
        ax.plot(cp.date, cp[f"coupon_{name}"] * 100, color=col[name], lw=1.3, label=f"{name} (vol at barrier)")
        ax.plot(cp.date, cp[f"coupon_atm_vol_{name}"] * 100, color=col[name], lw=0.8, ls=":",
                label=f"{name} (ATM vol)")
    ax.set_ylabel("Fair annual coupon (%)")
    ax.set_title("2-year S&P 500 autocallable, quarterly calls at 100%, memory coupons: fair coupon "
                 "before issuer margin", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "autocall_coupons.png")
    plt.close(fig)

    x = v[v.finished & v.structure.eq("70% barrier")]
    oc = {"Called early": "#1F4E79", "Matured, par repaid": "#2E8B57", "Matured with loss": "#C0392B"}
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    ax.plot(pd.to_datetime(x.vintage), x.spx_tr * 100, color="#8A94A3", lw=1, label="S&P 500 total return, same life")
    for o, g in x.groupby("outcome"):
        ax.scatter(pd.to_datetime(g.vintage), g.total_return * 100, s=10, color=oc.get(o, "#333333"), label=o, zorder=3)
    ax.axhline(0, color="#8A94A3", lw=0.6)
    ax.set_ylabel("Total return over the note's life (%)")
    ax.set_title("70%-barrier autocallable at its fair coupon, by launch month (S&P 500 history)",
                 loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "autocall_outcomes.png")
    plt.close(fig)


# ------------------------------------------------------------------------------- main
def main(con=None) -> None:
    pd.set_option("display.width", 220)
    con = con or connect()
    RESULTS.mkdir(exist_ok=True)
    for name, s in SPECS.items():
        print(f"{name}: {describe(s)}")
    cp = coupons(con)
    cp.to_csv(RESULTS / "autocall_coupons.csv", index=False)
    print(f"\nFair coupons: {len(cp)} monthly dates, {cp.date.min():%Y-%m} to {cp.date.max():%Y-%m}")
    print(cp[[c for c in cp.columns if c.startswith("coupon")]].describe().loc[["mean", "50%", "min", "max"]]
          .round(4).to_string())
    v = vintages(con, cp)
    v.to_csv(RESULTS / "autocall_vintages.csv", index=False)
    sm = summary(v)
    sm.to_csv(RESULTS / "autocall_summary.csv", index=False)
    print(f"\nBack-test: {v.finished.sum()} finished vintages, {(~v.finished).sum()} still running")
    print(sm.round(3).to_string(index=False))
    fc = fund_check(con)
    fc.to_csv(RESULTS / "autocall_fund_check.csv", index=False)
    print("\nFund check:")
    print(fc.round(3).T.to_string())
    charts(cp, v)
    print("\n-> results/autocall_coupons.csv, autocall_vintages.csv, autocall_summary.csv, "
          "autocall_fund_check.csv, autocall_coupons.png, autocall_outcomes.png")


if __name__ == "__main__":
    main()
