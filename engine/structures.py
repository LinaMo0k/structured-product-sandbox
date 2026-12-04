"""
Step 9. Any structure: fair terms, the same cost breakdown, and outcome ranges by regime.

One pricer for every structure in the catalogue (STRUCTURES), on the S&P 500, Nasdaq-100 and
Russell 2000:

  * One-date payoffs (buffers, floors, accelerated, dual directional), on the price index or a
    decrement index, are priced EXACTLY as a portfolio of listed options. Every such payoff is
    piecewise linear in x = S_T / S_0, so
        1 + f(x - 1) = g(0) + s_0 x + sum_i (s_i - s_(i-1)) (x - k_i)+
    where k_i are its kinks and s_i the slopes between them, and each piece is priced off that
    date's SVI smile (engine.surface). For the 10% / 15% buffers this reproduces step 4's caps.
  * Path-dependent structures (autocalls, anything on a volatility-target index) are priced by
    Monte Carlo under a Heston model fitted to the same date's smile at 6 months, 1 and 2 years
    (engine.heston), so their prices are consistent with the options market and volatility rises
    when the market falls. This replaces step 7's single-volatility autocall price.

Fair terms: the free parameter (cap, upside participation, or coupon) is solved so the structure is worth par.
  mid  : no costs (comparable with steps 4 and 7);
  net  : the financing spread over SOFR (step 2, 1-year box over same-period SOFR) charged on the
         notional over the outcome period, inside the solve; the fee is then taken from the payoff
         (net cap = cap - fee x T).

The same cost breakdown for every structure, per 1 of notional, present value at launch:
  protection bought       PV of (product return - underlying return)+
  upside given up         PV of (underlying return - product return)+
  income forgone          dividends (price index: 1 - e^(-qT)) or the decrement (1 - e^(-dT));
                          zero for a volatility-target index, which reinvests everything
  financing               spread over SOFR x T
  fee                     expense ratio x T
  budget left over        only when the budget buys the payoff with no cap at all (term = inf, e.g. a
                          -10% floor when rates are high): the PV not spent at a 300% cap
  Identity: protection + financing + budget left over = upside given up + income forgone (checked).
  Autocalls: PV of coupons and PV of the loss at maturity instead of protection / upside.

Outcome ranges: every structure, at the median terms of launches in each VIX regime, is run
through the regime-matched bootstrap of step 8 (monthly index returns, S&P 500, Nasdaq-100 and
Russell 2000 drawn together). On monthly paths the volatility-target index sets its exposure from
the previous three months' realised volatility (the daily rule is used for pricing).

Pricing dates: monthly launches 1996 - Aug 2025 for one-date payoffs; quarterly launches for the
Monte Carlo structures (Heston fits are cached in data/derived/, so a second run is fast).

Outputs (results/): structures_catalog.csv, structures_terms.csv, structures_latest.csv,
structures_checks.csv, structures_regimes.csv, structures_costs.png, structures_outcomes.png
"""
from __future__ import annotations

import sys
from dataclasses import asdict, replace
from math import exp
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.canonical import DEFAULT_DATA, ROOT, connect  # noqa: E402
from engine.heston import HestonParams, fit as heston_fit, simulate  # noqa: E402
from engine.payoffs import (Accelerated, Autocall, Buffer, DecrementIndex, DualDirectional, Floor,  # noqa: E402
                            PriceIndex, Product, VolTargetIndex)
from engine.pricing import Market  # noqa: E402
from engine.surface import load_markets_svi, monthly_starts, save_cache  # noqa: E402

RESULTS = ROOT / "results"
FEE = 0.0079                     # expense ratio of the listed comparables (Innovator 0.79%)
N_PATHS = 20000
HESTON_TENORS = (0.5, 1.0, 2.0)
BANDS = (15.0, 25.0)
REGIMES = ["Calm", "Stressed", "Crisis"]
SIM_PATHS, SIM_MONTHS, BLOCK_MEAN, SEED = 20000, 24, 6, 5


# ------------------------------------------------------------------------------- catalogue
def _catalogue():
    """(key, reference, family, build(x) -> Product, solve_for, fee). x is the free parameter."""
    out = []
    for ref in ("SPX", "NDX", "RUT"):
        out += [(f"{ref} buffer 10%", ref, "Buffer", lambda x, r=ref: Product(Buffer(x, 0.10), reference=r), "cap", FEE),
                (f"{ref} buffer 15%", ref, "Buffer", lambda x, r=ref: Product(Buffer(x, 0.15), reference=r), "cap", FEE)]
    out += [
        ("SPX floor -10%", "SPX", "Floor", lambda x: Product(Floor(x, 0.10)), "cap", FEE),
        ("SPX accelerated 2x", "SPX", "Accelerated", lambda x: Product(Accelerated(2.0, x)), "cap", FEE),
        ("SPX dual directional 10%", "SPX", "Dual directional", lambda x: Product(DualDirectional(x, 0.10)), "cap", FEE),
        ("SPX buffer 10%, uncapped", "SPX", "Participation",
         lambda x: Product(Accelerated(x, np.inf, 0.10)), "participation", FEE),
        ("SPX buffer 10%, uncapped, 5% decrement index", "SPX", "Decrement (swap-based)",
         lambda x: Product(Accelerated(x, np.inf, 0.10), DecrementIndex(0.05)), "participation", FEE),
        ("SPX buffer 10%, 10% vol-target index", "SPX", "Volatility target",
         lambda x: Product(Buffer(x, 0.10), VolTargetIndex(0.10, 1.5, 20)), "cap", FEE),
        ("SPX autocall 70%, 2y", "SPX", "Autocall",
         lambda x: Product(Autocall(tenor_years=2, coupon=x), tenor_years=2.0), "coupon", 0.0),
    ]
    return out


STRUCTURES = _catalogue()


def _is_mc(prod: Product) -> bool:
    return isinstance(prod.payoff, Autocall) or isinstance(prod.underlying, VolTargetIndex)


# ------------------------------------------------------------------------------- exact pricing
def _with_income(m: Market, prod: Product) -> Market:
    """The market for the product's underlying: a decrement index carries d instead of q."""
    if isinstance(prod.underlying, DecrementIndex):
        return Market(m.date, m.S, m.r, prod.underlying.decrement, m.T, m.log_m, m.iv)
    return m


def pv_piecewise(h, kinks_x, mm: Market) -> float:
    """PV of h(S_T / S_0) for h piecewise linear with the given kinks (x > 0): exact, as cash plus
    the underlying plus one call at each kink, each priced on the smile."""
    g = lambda x: float(h(np.array([x]))[0])  # noqa: E731
    k = sorted({float(x) for x in kinks_x if 0 < x < 50})
    pts = [0.0] + k
    slopes = [(g(b) - g(a)) / (b - a) for a, b in zip(pts[:-1], pts[1:])] + [g(pts[-1] + 1.0) - g(pts[-1])]
    pv = g(0.0) * exp(-mm.r * mm.T) + slopes[0] * exp(-mm.q * mm.T)
    for i, ki in enumerate(k, start=1):
        if slopes[i] != slopes[i - 1]:
            pv += (slopes[i] - slopes[i - 1]) * mm.price("C", ki)
    return pv


def _kinks_x(prod: Product):
    return [1.0 + r for r in prod.payoff.kinks()]


def pv_terminal(prod: Product, m: Market) -> float:
    """PV of 1 + f(R) at T, per 1 of notional (exact)."""
    return pv_piecewise(lambda x: 1.0 + prod.payoff.payoff(x - 1.0), _kinks_x(prod), _with_income(m, prod))


def _crossings(prod: Product):
    """Points where f(R) - R changes sign, so (f - R)+ and (R - f)+ stay piecewise linear with known kinks."""
    d = lambda x: float(prod.payoff.payoff(np.array([x - 1.0]))[0] - (x - 1.0))  # noqa: E731
    pts = [1e-9] + _kinks_x(prod) + [max(_kinks_x(prod) + [1.0]) + 10.0]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        da, db = d(a), d(b)
        if da * db < 0:
            out.append(a - da * (b - a) / (db - da))
    return out


def _solve(fn, target, lo=0.0, hi=3.0, iters=60):
    """x with fn(x) = target, fn increasing; inf if even hi is below target."""
    if fn(hi) < target:
        return np.inf
    if fn(lo) >= target:
        return lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def price_terminal(build, m: Market, fin: float, fee: float, solve_for: str = "cap") -> dict:
    T = m.T
    hi = 5.0 if solve_for == "participation" else 3.0
    mid = _solve(lambda x: pv_terminal(build(x), m), 1.0, hi=hi)
    net = _solve(lambda x: pv_terminal(build(x), m), 1.0 - fin * T, hi=hi)
    p = build(net if np.isfinite(net) else hi)
    left = 0.0 if np.isfinite(net) else (1.0 - fin * T) - pv_terminal(p, m)  # budget not needed: uncapped
    mm = _with_income(m, p)
    f = lambda x: p.payoff.payoff(x - 1.0)  # noqa: E731
    kx = _kinks_x(p) + _crossings(p)
    prot = pv_piecewise(lambda x: np.maximum(f(x) - (x - 1.0), 0.0), kx, mm)
    give = pv_piecewise(lambda x: np.maximum((x - 1.0) - f(x), 0.0), kx, mm)
    return {"term_mid": mid, "term_net": net,
            "term_net_after_fee": net - fee * T if solve_for == "cap" else net,   # a fee does not change participation
            "cost_protection_bought": prot, "cost_upside_given_up": give,
            "cost_income_forgone": 1 - exp(-mm.q * T), "cost_financing": fin * T, "cost_fee": fee * T,
            "cost_budget_left_over": left, "method": "exact (options on the smile)"}


# ------------------------------------------------------------------------------- Monte Carlo
def heston_for(con, und: str, d: pd.Timestamp, cache: dict, mk: dict | None = None):
    key = (und, d)
    mk = mk if mk is not None else load_markets_svi(con, und, [(d, T) for T in HESTON_TENORS])
    markets = {T: mk[(d, T)] for T in HESTON_TENORS if (d, T) in mk}
    if len(markets) < 2:
        return None
    if key not in cache:
        cache[key] = heston_fit(markets)
    return cache[key], markets


def price_mc(build, prod0: Product, hp: HestonParams, markets: dict, fin: float, fee: float, seed=7) -> dict:
    T = prod0.tenor_years
    m = markets[min(markets, key=lambda t: abs(t - T))]
    r, q = m.r, m.q
    levels, var, dt = simulate(hp, r, q, T, 252, N_PATHS, seed)
    df = exp(-r * T)
    if isinstance(prod0.payoff, Autocall):
        spec = prod0.payoff
        idx = [int(round(t * 252)) - 1 for t in spec.times]
        L = levels[:, idx]
        disc = np.exp(-r * spec.times)
        cf = spec.cashflows(L, coupon=0.0)
        pv_principal = (cf["principal"] @ disc).mean()
        pv_unit = (cf["coupon_units"] @ disc).mean() / spec.obs_per_year
        mid = (1 - pv_principal) / pv_unit
        net = (1 - fin * T - pv_principal) / pv_unit
        loss = np.maximum(1 - cf["principal"].sum(1), 0) * exp(-r * T)
        return {"term_mid": mid, "term_net": net, "term_net_after_fee": net - fee,
                "pv_coupons": net * pv_unit, "pv_loss_at_maturity": float(loss.mean()),
                "cost_income_forgone": 1 - exp(-q * T), "cost_financing": fin * T, "cost_fee": fee * T,
                "method": "Monte Carlo, Heston fitted to the smile"}
    # buffer on a volatility-target index: daily total return of the equity, cash at r
    prev = np.concatenate([np.ones((levels.shape[0], 1)), levels[:, :-1]], axis=1)
    eq_ret = levels / prev - 1 + q * dt
    vt, _ = prod0.underlying.levels(eq_ret, r * dt, init_vol=np.sqrt(var[:, 0]))
    R = vt[:, -1] - 1
    pv = lambda x: df * float(np.mean(1 + build(x).payoff.payoff(R)))  # noqa: E731
    mid = _solve(pv, 1.0)
    net = _solve(pv, 1.0 - fin * T)
    f = build(net if np.isfinite(net) else 3.0).payoff.payoff(R)
    return {"term_mid": mid, "term_net": net, "term_net_after_fee": net - fee * T,
            "cost_protection_bought": df * float(np.maximum(f - R, 0).mean()),
            "cost_upside_given_up": df * float(np.maximum(R - f, 0).mean()),
            "cost_income_forgone": 0.0, "cost_financing": fin * T, "cost_fee": fee * T,
            "index_pv_check": df * float(np.mean(1 + R)), "index_vol": float(np.std(np.log1p(R)) / np.sqrt(T)),
            "method": "Monte Carlo, Heston fitted to the smile"}


# ------------------------------------------------------------------------------- history
def financing_series() -> pd.Series:
    from engine.first_product import financing_spread
    s = financing_spread()
    return s.fillna(s.median()) if len(s) else pd.Series(dtype=float)


def terms_history(con, quick: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    fin = financing_series()
    fin_med = float(fin.median()) if len(fin) else 0.0
    vix = con.sql("select date, vix from canon.vol_index order by date").df()
    vix = pd.Series(vix.vix.to_numpy(), index=pd.to_datetime(vix.date))
    rows, hrows, hcache = [], [], _load_heston_cache()
    for ref in ("SPX", "NDX", "RUT"):
        try:
            dates = monthly_starts(con, ref)
        except Exception:  # noqa: BLE001
            continue
        if quick:
            dates = dates[-6:]
        mk = load_markets_svi(con, ref, dates)
        save_cache()
        for d in dates:
            m = mk.get(d)
            if m is None:
                continue
            s_fin = float(fin.get(f"{d:%Y-%m}", fin_med))
            base = {"date": d, "reference": ref, "spot": m.S, "r": m.r, "q": m.q, "atm_vol": m.vol(m.F),
                    "vix": float(vix.asof(d)), "financing_spread": s_fin}
            for key, r, fam, build, solve_for, fee in STRUCTURES:
                if r != ref or _is_mc(build(0.1)):
                    continue
                rows.append({**base, "structure": key, "family": fam, "solve_for": solve_for,
                             **price_terminal(build, m, s_fin, fee, solve_for)})
    # Monte Carlo structures, quarterly launches on the S&P 500
    mc = [s for s in STRUCTURES if _is_mc(s[3](0.1))]
    q_dates = [d for d in monthly_starts(con, "SPX") if d.month in (1, 4, 7, 10)]
    if quick:
        q_dates = q_dates[-2:]
    hmk = load_markets_svi(con, "SPX", [(d, T) for d in q_dates for T in HESTON_TENORS])
    for i, d in enumerate(q_dates):
        if i % 20 == 19:
            _save_heston_cache(hcache)                          # resumable on a long first run
        got = heston_for(con, "SPX", d, hcache, hmk)
        if got is None:
            continue
        hp, markets = got
        m1 = markets.get(1.0) or next(iter(markets.values()))
        s_fin = float(fin.get(f"{d:%Y-%m}", fin_med))
        hrows.append({"date": d, **hp.as_dict()})
        base = {"date": d, "reference": "SPX", "spot": m1.S, "r": m1.r, "q": m1.q, "atm_vol": m1.vol(m1.F),
                "vix": float(vix.asof(d)), "financing_spread": s_fin}
        for key, r, fam, build, solve_for, fee in mc:
            rows.append({**base, "structure": key, "family": fam, "solve_for": solve_for,
                         **price_mc(build, build(0.1), hp, markets, s_fin, fee)})
    save_cache()
    _save_heston_cache(hcache)
    t = pd.DataFrame(rows)
    t["regime"] = [REGIMES[i] for i in np.digitize(t.vix.fillna(20), BANDS)]
    if "cost_protection_bought" in t:
        left = t.cost_budget_left_over.fillna(0.0) if "cost_budget_left_over" in t else 0.0
        t["identity_gap"] = (t.cost_protection_bought + t.cost_financing + left
                             - t.cost_upside_given_up - t.cost_income_forgone)
    return t, pd.DataFrame(hrows)


HESTON_CACHE = Path(DEFAULT_DATA) / "derived" / "heston_SPX.parquet"


def _load_heston_cache() -> dict:
    if not HESTON_CACHE.exists():
        return {}
    h = pd.read_parquet(HESTON_CACHE)
    return {("SPX", pd.Timestamp(r.date)): HestonParams(r.v0, r.kappa, r.theta, r.xi, r.rho, r.fit_rmse_vol)
            for r in h.itertuples()}


def _save_heston_cache(cache: dict) -> None:
    if not cache:
        return
    HESTON_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"date": d, **p.as_dict()} for (_, d), p in cache.items()]).to_parquet(HESTON_CACHE, index=False)


# ------------------------------------------------------------------------------- checks
def checks(con, terms: pd.DataFrame, heston: pd.DataFrame) -> pd.DataFrame:
    out = []
    fp = RESULTS / "first_product_vintages.csv"
    if fp.exists():
        v = pd.read_csv(fp, parse_dates=["vintage"])
        for b, key in ((0.10, "SPX buffer 10%"), (0.15, "SPX buffer 15%")):
            a = v[np.isclose(v.buffer, b)][["vintage", "gross_cap_mid"]].rename(columns={"vintage": "date"})
            x = terms[terms.structure.eq(key)][["date", "term_mid"]].merge(a, on="date")
            x = x[np.isfinite(x.gross_cap_mid) & np.isfinite(x.term_mid)]
            out.append({"check": f"{key}: exact pricer vs step 4 cap (max abs diff, pp)", "n": len(x),
                        "value": float((x.term_mid - x.gross_cap_mid).abs().max() * 100), "threshold": 0.01})
    ok = terms[terms.method.str.startswith("exact")]
    out.append({"check": "cost identity: protection + financing + left over = upside given up + income forgone (max abs)",
                "n": len(ok), "value": float(ok.identity_gap.abs().max()), "threshold": 1e-6})
    if len(heston):
        out.append({"check": "Heston fit to the smile, median RMSE (vol points)", "n": len(heston),
                    "value": float(heston.fit_rmse_vol.median() * 100), "threshold": 1.0})
    vt = terms[terms.structure.str.contains("vol-target")]
    if "index_pv_check" in vt and len(vt):
        out.append({"check": "vol-target index is worth par under the model (max abs PV - 1)", "n": len(vt),
                    "value": float((vt.index_pv_check - 1).abs().max()), "threshold": 0.01})
    # Monte Carlo vs exact on one date: the 10% buffer at its exact fair cap
    last = terms[terms.structure.eq("SPX buffer 10%")].dropna(subset=["term_mid"]).iloc[-1]
    d = pd.Timestamp(last.date)
    got = heston_for(con, "SPX", d, _load_heston_cache())
    if got is not None:
        hp, markets = got
        m = markets[1.0]
        lv, _, _ = simulate(hp, m.r, m.q, 1.0, 252, N_PATHS)
        mc_pv = exp(-m.r) * float(np.mean(1 + Buffer(last.term_mid, 0.10).payoff(lv[:, -1] - 1)))
        out.append({"check": f"Monte Carlo vs exact, 10% buffer on {d:%Y-%m-%d} (|PV - 1|)", "n": N_PATHS,
                    "value": abs(mc_pv - 1), "threshold": 0.005})
    c = pd.DataFrame(out)
    c["pass"] = c.value <= c.threshold
    return c


# ------------------------------------------------------------------------------- regimes
def _panel(con) -> pd.DataFrame:
    s = con.sql("select date, underlying, close from canon.spot where underlying in ('SPX','NDX','RUT')").df()
    s["date"] = pd.to_datetime(s.date)
    p = s.pivot_table(index="date", columns="underlying", values="close").sort_index()
    m = p.groupby(p.index.to_period("M")).last()
    lr = np.log(m).diff()
    v = con.sql("select date, vix from canon.vol_index where vix is not null").df()
    v = pd.Series(v.vix.to_numpy(), index=pd.to_datetime(v.date))
    vm = v.groupby(v.index.to_period("M")).last().shift(1)
    out = lr.join(vm.rename("vix_prev"), how="inner").dropna()
    out["regime"] = np.digitize(out.vix_prev, BANDS)
    return out


def _sim_rows(panel: pd.DataFrame, start: int, rng) -> np.ndarray:
    """(SIM_PATHS, SIM_MONTHS) positions into the panel: regime-matched block bootstrap (step 8)."""
    reg = panel.regime.to_numpy()
    n = len(reg)
    starts = [np.flatnonzero(reg == k) for k in range(3)]
    s = np.full(SIM_PATHS, start)
    pos = np.zeros(SIM_PATHS, dtype=int)
    left = np.zeros(SIM_PATHS, dtype=int)
    out = np.empty((SIM_PATHS, SIM_MONTHS), dtype=int)
    for t in range(SIM_MONTHS):
        need = left <= 0
        for k in range(3):
            i = need & (s == k)
            pos[i] = rng.choice(starts[k], size=i.sum())
            left[i] = rng.geometric(1 / BLOCK_MEAN, size=i.sum())
        out[:, t] = pos
        pos = np.minimum(pos + 1, n - 1)
        left -= 1
        s = reg[pos]
    return out


def outcomes(con, terms: pd.DataFrame) -> pd.DataFrame:
    panel = _panel(con)
    rng = np.random.default_rng(SEED)
    med = terms.groupby(["structure", "regime"]).agg(term=("term_net", "median"), q=("q", "median"),
                                                    r=("r", "median")).reset_index()
    rows = []
    for k, regime in enumerate(REGIMES):
        pos = _sim_rows(panel, k, rng)
        for key, ref, fam, build, solve_for, fee in STRUCTURES:
            t = med[(med.structure == key) & (med.regime == regime)]
            if t.empty or ref not in panel:
                continue
            term, q, r = float(t.term.iloc[0]), float(t.q.iloc[0]), float(t.r.iloc[0])
            p = build(term if np.isfinite(term) else 3.0)
            lr = panel[ref].to_numpy()[pos]                         # monthly log price returns
            if isinstance(p.payoff, Autocall):
                L = np.exp(np.cumsum(lr, axis=1))
                o = p.payoff.outcome(L[:, [int(round(12 * u)) - 1 for u in p.payoff.times]], coupon=term)
                ret = o["total_return"]
            else:
                if isinstance(p.underlying, DecrementIndex):
                    lr12 = lr[:, :12] + q / 12 - p.underlying.decrement / 12
                elif isinstance(p.underlying, VolTargetIndex):
                    tr = np.expm1(lr + q / 12)
                    vt = np.ones(SIM_PATHS)
                    hist = np.full((SIM_PATHS, 3), p.underlying.target_vol / np.sqrt(12))
                    for mth in range(12):
                        vol = np.sqrt(12 * np.mean(hist ** 2, axis=1))
                        w = np.minimum(p.underlying.max_leverage, p.underlying.target_vol / np.maximum(vol, 1e-6))
                        vt *= 1 + w * tr[:, mth] + (1 - w) * r / 12
                        hist = np.column_stack([hist[:, 1:], tr[:, mth]])
                    lr12 = None
                    R = vt - 1
                else:
                    lr12 = lr[:, :12]
                if lr12 is not None:
                    R = np.exp(lr12.sum(1)) - 1
                ret = p.payoff.payoff(R) - fee
            ret = np.sort(ret)
            rows.append({"structure": key, "family": fam, "regime_at_launch": regime, "term_net": term,
                         "mean": ret.mean(), "p5": np.quantile(ret, 0.05), "median": np.median(ret),
                         "p95": np.quantile(ret, 0.95), "prob_loss": (ret < 0).mean(),
                         "expected_shortfall_5pct": ret[: max(1, SIM_PATHS // 20)].mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- charts
def charts(latest: pd.DataFrame, reg: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = latest[latest.cost_protection_bought.notna()].copy() if "cost_protection_bought" in latest else latest
    cols = [("cost_upside_given_up", "Upside given up", "#1F4E79"),
            ("cost_income_forgone", "Dividends / decrement forgone", "#6A9BD1"),
            ("cost_protection_bought", "Protection bought", "#D9822B"),
            ("cost_financing", "Financing", "#C0392B"), ("cost_fee", "Fee", "#8A94A3")]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(x) + 1.6), dpi=150)
    y = np.arange(len(x))
    left_pay = np.zeros(len(x))
    for c, lab, col in cols[:2]:
        ax.barh(y + 0.18, x[c] * 100, left=left_pay, height=0.34, color=col, label=f"Paid by the investor: {lab.lower()}")
        left_pay += x[c].to_numpy() * 100
    left_get = np.zeros(len(x))
    for c, lab, col in cols[2:]:
        ax.barh(y - 0.18, x[c] * 100, left=left_get, height=0.34, color=col, label=f"Goes to: {lab.lower()}")
        left_get += x[c].to_numpy() * 100
    ax.set_yticks(y)
    ax.set_yticklabels(x.structure, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Per 100 of notional, present value at launch")
    ax.set_title(f"Where the money goes, launches on {pd.Timestamp(x.date.max()):%d %b %Y} (net terms)",
                 loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "structures_costs.png")
    plt.close(fig)

    keys = list(dict.fromkeys(reg.structure))
    col = {"Calm": "#2E8B57", "Stressed": "#D9822B", "Crisis": "#C0392B"}
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(keys) + 1.6), dpi=150)
    for j, rg in enumerate(REGIMES):
        g = reg[reg.regime_at_launch.eq(rg)].set_index("structure").reindex(keys)
        yy = np.arange(len(keys)) + (j - 1) * 0.25
        ax.hlines(yy, g.p5 * 100, g.p95 * 100, color=col[rg], lw=1.2)
        ax.scatter(g["median"] * 100, yy, color=col[rg], s=14, zorder=3, label=f"Launched in {rg.lower()} market")
    ax.axvline(0, color="#8A94A3", lw=0.6)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Return (%): median, 5th-95th percentile (1 year; autocall: to call or maturity)")
    ax.set_title("Outcome ranges for every structure, by regime at launch, net of fee", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "structures_outcomes.png")
    plt.close(fig)


# ------------------------------------------------------------------------------- main
def main(con=None, quick: bool | None = None) -> None:
    quick = ("--quick" in sys.argv) if quick is None else quick
    pd.set_option("display.width", 220)
    con = con or connect()
    RESULTS.mkdir(exist_ok=True)
    cat = pd.DataFrame([{"structure": k, "reference": r, "family": f, "solve_for": s, "fee": fee,
                         "payoff": type(b(0.1).payoff).__name__, "underlying": b(0.1).underlying.label(),
                         "tenor_years": b(0.1).tenor_years, "fixed_terms": str({k2: v for k2, v in asdict(b(0.1).payoff).items()
                                                                                 if k2 != s})}
                        for k, r, f, b, s, fee in STRUCTURES])
    cat.to_csv(RESULTS / "structures_catalog.csv", index=False)
    terms, heston = terms_history(con, quick)
    terms.to_csv(RESULTS / "structures_terms.csv", index=False)
    last = terms.sort_values("date").groupby("structure").tail(1)
    latest = last.set_index("structure").reindex(cat.structure).reset_index()
    latest.to_csv(RESULTS / "structures_latest.csv", index=False)
    print(f"Priced {len(terms)} structure-launches, {terms.date.min():%Y-%m} to {terms.date.max():%Y-%m}")
    cols = ["structure", "date", "solve_for", "term_mid", "term_net", "term_net_after_fee", "cost_protection_bought",
            "cost_upside_given_up", "cost_income_forgone", "cost_financing", "cost_fee", "cost_budget_left_over", "method"]
    print("\nLatest launch for each structure:\n" + latest.reindex(columns=cols).round(4).to_string(index=False))
    med = terms.groupby(["structure", "regime"]).term_net.median().unstack().reindex(columns=REGIMES)
    print("\nMedian net terms by VIX regime at launch:\n" + med.round(4).to_string())
    chk = checks(con, terms, heston)
    chk.to_csv(RESULTS / "structures_checks.csv", index=False)
    print("\nChecks:\n" + chk.round(5).to_string(index=False))
    reg = outcomes(con, terms)
    reg.to_csv(RESULTS / "structures_regimes.csv", index=False)
    print("\nOutcomes by regime at launch:\n" + reg[["structure", "regime_at_launch", "term_net", "p5", "median",
                                                     "p95", "prob_loss"]].round(3).to_string(index=False))
    charts(latest, reg)
    print("\n-> results/structures_catalog.csv, structures_terms.csv, structures_latest.csv, structures_checks.csv, "
          "structures_regimes.csv, structures_costs.png, structures_outcomes.png")
    if not chk["pass"].all():
        raise SystemExit("structures: a check failed (see results/structures_checks.csv)")


if __name__ == "__main__":
    main()
