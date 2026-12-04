"""
Competitive teardown (sponsor priority, Oct 2026): score every live buffer and derivative-income
ETF on the outcome it delivered per unit of cost, against its own peers.

Reads only canonical tables (engine/canonical.py) and the outputs of earlier steps
(results/fund_master.csv, caps_model_vs_actual.csv, robustness_fund_check.csv). Run after them:

    python engine/run_all.py teardown

BUFFER / DEFINED-OUTCOME FUNDS (Innovator, FT Vest)
  Three pillars, each from a different source:
  1. Cost: cap efficiency = actual gross cap (from the fund's N-PORT FLEX strikes) / fair cap
     (engine's SVI cap funded by dividends alone, on the same start date and expiry).
     100% means the fund passed on the whole option budget; the shortfall is what dealers,
     financing and execution took. SPY annual funds with N-PORT data only (2019-2025).
  2. Delivery: mean absolute gap between the fund's NAV return over each completed outcome
     period and the payoff its own cap and buffer promised, net of fee. Low = it did what it said.
  3. Outcome: upside capture / downside capture against the reference ETF's total return,
     monthly, over the common window (WINDOW_MONTHS to the latest price).
  Funds are compared within peer groups (reference, outcome period, structure, buffer size).
  The family scorecard (e.g. all 12 monthly series of Innovator's 9% SPY buffer) is the headline:
  single-series results depend mostly on the launch month.

DERIVATIVE-INCOME FUNDS
  Four pillars over the common window, against the reference asset's total return:
  income (trailing-12-month distribution yield), total return vs the reference, downside capture,
  and risk-adjusted return (Sharpe over SOFR minus the reference's Sharpe).
  Peer groups: S&P 500, Nasdaq-100, Russell 2000, single stock, other (compared with SPY).

Scores: within each peer group, every pillar is ranked 0 (worst) to 100 (best) and the
composite is the equal-weighted mean of the pillars available (at least two; peer groups of
one fund are not scored). All inputs are kept in the output files so weights can be changed.

STEP 3 (Dec 2026): the complete teardown
  * Universe: every fund in results/fund_master.csv, which now includes the ETFs pull_all finds in
    CRSP's fund header (other issuers, hedged equity, autocallables, CLOSED funds). Funds without
    a Yahoo price history (closed funds) use their CRSP NAV total return instead.
  * Cost pillar for every four-leg buffer with N-PORT data, on the S&P 500, Nasdaq-100 or
    Russell 2000 and any outcome period (was: annual S&P 500 only). Same definition as before:
    actual gross cap / fair cap, each period priced on the SVI smile of its own index and expiry.
  * Per-fund cost breakdown, per fund-period, present value per 1 of notional (also per year):
        dividends forgone   1 - e^(-qT): the price-return index the fund tracks, vs total return
        financing           box-over-SOFR spread x T (step 2), which a dealer charges on the notional
        execution give-up   (budget left after financing) - cost of the overlay at the ACTUAL cap:
                            what the fund's cap gives up beyond fair pricing and financing
        fee                 expense ratio x T
    The gross-cap shortfall splits the same way in cap points:
        fair cap - actual cap = (fair cap - cap after financing) + (cap after financing - actual cap).
    Funds whose options are not a four-leg buffer get no cost pillar and are scored on delivery and
    capture only: e.g. TrueShares Structured Outcome holds Treasuries plus a ladder of purchased
    calls (and at times one written put), so it has no fixed cap to compare with a fair cap.
  * Hedged-equity and autocallable funds: scored like derivative income without the income
    pillar (return vs reference, downside capture, Sharpe vs reference), peer group = type | index.
    Most launched recently, so a fund with less than WINDOW_MONTHS of history is measured over its
    longest whole-month window of at least MIN_WINDOW_MONTHS (column window_months); still
    against its reference over the same months, so the measures stay comparable.
  * Survivorship: every fund's return vs its reference over its whole life (launch to close or to
    date), live and closed side by side, so averages can be quoted with and without closed funds.

Outputs (results/): teardown_buffer_funds.csv, teardown_buffer_families.csv, teardown_income.csv,
                    teardown_buffer_costs.csv, teardown_other_funds.csv, teardown_survivorship.csv,
                    teardown_buffer_families.png, teardown_income.png, teardown_buffer_costs.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.canonical import ROOT, connect  # noqa: E402
from engine.historical_caps import FEES  # noqa: E402
from engine.pricing import dividend_budget, on_or_before, overlay_value, solve_cap, trading_dates  # noqa: E402
from engine.surface import load_markets_svi, save_cache  # noqa: E402

RESULTS = ROOT / "results"
WINDOW_MONTHS = 24          # common window: covers every income fund launched before Nov 2024
MIN_WINDOW_MONTHS = 12      # shortest window for young hedged-equity / autocallable funds

# reference asset (fund_master.reference_asset) -> ticker in canon.reference_total_return
INCOME_REFERENCE = {
    "S&P 500": "SPY", "Nasdaq-100": "QQQ", "Russell 2000": "IWM",
    "TSLA": "TSLA", "NVDA": "NVDA", "COIN": "COIN", "MSTR": "MSTR", "AAPL": "AAPL",
    "AMZN": "AMZN", "GOOGL": "GOOGL", "META": "META",
    # no clean listed reference: compared with SPY and flagged
    "Large-cap dividend stocks": "SPY", "US large cap": "SPY", "VIX futures": "SPY",
    "Basket of YieldMax ETFs": "SPY", "US equity basket": "SPY", "Other": "SPY",
}
OPTION_INDEX = {"SPY": "SPX", "SPX": "SPX", "VOO": "SPX", "QQQ": "NDX", "IWM": "RUT"}   # FLEX reference -> listed index
PERIOD_MONTHS = {"Quarterly": 3, "6-month": 6, "Annual": 12, "2-year": 24}
DEFAULT_FEE = 0.0079
INDEX_PEERS = ("S&P 500", "Nasdaq-100", "Russell 2000")
STANDARD_BUFFERS = ("Buffer", "Moderate Buffer", "Deep Buffer", "Conservative Buffer",
                    "Ultra buffer (-5% to -35%)", "Buffer (-5% to -15%)", "Buffer (quarterly)")


# ---------------------------------------------------------------------------------- helpers
def _monthly(s: pd.Series) -> pd.Series:
    """Last level in each calendar month, indexed by month."""
    return s.groupby(s.index.to_period("M")).last()


def _ann(r: pd.Series) -> float:
    return float((1 + r).prod() ** (12 / len(r)) - 1)


def _max_drawdown(level: pd.Series) -> float:
    return float((level / level.cummax() - 1).min())


def window_stats(fund: pd.Series, ref: pd.Series, end: pd.Timestamp, months: int, rf: float) -> dict:
    """Fund vs reference over the `months` months ending in end's month (daily levels in, monthly
    returns used). Empty if either series does not cover the whole window."""
    p1 = end.to_period("M")
    p0 = p1 - months
    idx = pd.period_range(p0, p1, freq="M")
    fm, rm = _monthly(fund).reindex(idx), _monthly(ref).reindex(idx)
    if fm.isna().any() or rm.isna().any():
        return {}
    fr, rr = fm.pct_change().iloc[1:], rm.pct_change().iloc[1:]
    up, dn = rr > 0, rr < 0
    daily = fund[(fund.index > p0.end_time) & (fund.index <= end)]
    daily = pd.concat([pd.Series([fm.iloc[0]], index=[p0.end_time]), daily])
    rdaily = ref[(ref.index > p0.end_time) & (ref.index <= end)]
    rdaily = pd.concat([pd.Series([rm.iloc[0]], index=[p0.end_time]), rdaily])
    ret, rret = _ann(fr), _ann(rr)
    vol, rvol = float(fr.std() * np.sqrt(12)), float(rr.std() * np.sqrt(12))
    return {
        "ann_return": ret, "ref_ann_return": rret, "return_gap": ret - rret,
        "vol": vol, "ref_vol": rvol, "max_drawdown": _max_drawdown(daily),
        "ref_max_drawdown": _max_drawdown(rdaily),
        "beta": float(np.cov(fr, rr)[0, 1] / rr.var()),
        "up_capture": float(fr[up].mean() / rr[up].mean()) if up.any() else np.nan,
        "down_capture": float(fr[dn].mean() / rr[dn].mean()) if dn.any() else np.nan,
        "sharpe": (ret - rf) / vol if vol > 0 else np.nan,
        "ref_sharpe": (rret - rf) / rvol if rvol > 0 else np.nan,
    }


def score(df: pd.DataFrame, group: str, pillars: dict[str, bool], min_pillars: int = 2) -> pd.DataFrame:
    """Rank each pillar 0-100 within `group` (True = higher is better), composite = mean of the
    available pillar scores (needs >= min_pillars), rank within group. Groups of one get no score."""
    out = df.copy()
    cols = []
    for col, higher_better in pillars.items():
        r = out.groupby(group)[col].rank(method="average", ascending=higher_better)
        n = out.groupby(group)[col].transform("count")
        out[f"score_{col}"] = np.where(n >= 2, (r - 1) / (n - 1).replace(0, np.nan) * 100, np.nan)
        cols.append(f"score_{col}")
    have = out[cols].notna().sum(axis=1)
    out["pillars_used"] = have
    out["score"] = out[cols].mean(axis=1).where(have >= min_pillars).round(1)
    out["rank_in_peer_group"] = out.groupby(group)["score"].rank(ascending=False, method="min")
    out["peer_group_size"] = out.groupby(group)["score"].transform("count")
    return out


def _buffer_class(sub: str, buf: float) -> str:
    if sub in STANDARD_BUFFERS:
        return "Standard buffer"
    if str(sub).startswith("Defined protection") or (sub == "Max Buffer" and buf >= 99.9):
        return "Full protection"
    return str(sub)


def _buffer_bucket(buf: float) -> str:
    """Buffer bands for peer groups: wide enough that most families have peers (step 3)."""
    if pd.isna(buf):
        return "n/a"
    for lo, hi, label in [(0.5, 7.9, "1-7%"), (8, 13, "8-13%"), (13.1, 17.5, "14-17%"), (17.6, 22.5, "18-22%"),
                          (22.6, 40, "23-40%"), (90, 100, "100%")]:
        if lo <= buf <= hi:
            return label
    return f"{buf:g}%"


# ---------------------------------------------------------------------------------- data
def _nav_levels(con) -> dict:
    """CRSP NAV total-return level per ticker (nav_return includes distributions)."""
    try:
        nav = con.sql("select date, ticker, nav, nav_return from canon.fund_nav order by ticker, date").df()
    except Exception:  # noqa: BLE001
        return {}
    nav["date"] = pd.to_datetime(nav["date"])
    out = {}
    for t, g in nav.groupby("ticker"):
        g = g.dropna(subset=["nav_return"]).drop_duplicates("date").set_index("date").sort_index()
        if len(g) > 20:
            out[t] = pd.DataFrame({"adj_close": (1 + g.nav_return).cumprod(), "close": g.nav, "dividends": np.nan})
    return out


def load(con, master: pd.DataFrame | None = None):
    fund = con.sql("select date, ticker, adj_close, close, dividends from canon.fund_price "
                   "where adj_close is not null").df()
    ref = con.sql("select date, ticker, tr_level from canon.reference_total_return").df()
    fun = con.sql("select date, sofr, effr from canon.funding").df()
    for d in (fund, ref, fun):
        d["date"] = pd.to_datetime(d["date"])
    end = min(fund.date.max(), ref.date.max())
    fund = {t: g.set_index("date").sort_index() for t, g in fund.groupby("ticker")}
    # closed funds (and any fund without a price history): CRSP NAV total return. A closed fund's
    # ticker may since have been reused, so its Yahoo series is not trusted.
    closed = set(master.ticker[master.get("status", pd.Series(dtype=str)).eq("Closed")]) if master is not None else set()
    for t, lv in _nav_levels(con).items():
        if t not in fund or t in closed:
            fund[t] = lv
    ref = {t: g.set_index("date").tr_level.sort_index() for t, g in ref.groupby("ticker")}
    start = (end.to_period("M") - WINDOW_MONTHS).end_time
    w = fun[(fun.date > start) & (fun.date <= end)]
    rf = float(w.sofr.fillna(w.effr).mean())
    return fund, ref, end, rf


# ---------------------------------------------------------------------------------- buffer costs
NOT_FOUR_LEG = ("Dual directional", "Dual Directional", "Premium income", "Buffer and Premium", "Accelerated",
                "Floor", "Defined protection", "Max Buffer", "Enhance", "digital")


def four_leg_caps(con, master: pd.DataFrame) -> pd.DataFrame:
    """Actual caps of every four-leg buffer in N-PORT, recognised from the legs themselves (long put
    at the buffer start, short put below it, short call above, no out-of-the-money long call), so
    funds found in CRSP are covered whatever their name. Two filing quirks are handled:
      * some issuers (AllianzIM) report buy / sell the other way round: a deep in-the-money call
        marked 'Written' and puts with negative contracts give it away, and the sides are swapped;
      * a missing reference ticker is taken from the master list (strikes are checked against it).
    Same output as historical_caps.actual_caps, which step 4 keeps for its fixed sample."""
    legs = con.sql("select * from canon.fund_option_legs").df()
    terms = con.sql("""select ticker, buffer_start from canon.fund_terms
                       where snapshot = (select max(snapshot) from canon.fund_terms)""").df()
    tstart = dict(zip(terms.ticker, pd.to_numeric(terms.buffer_start, errors="coerce")))
    b = master[master.fund_type.eq("Buffer / defined outcome")].set_index("ticker")
    b = b[~b.sub_strategy.astype(str).str.contains("|".join(NOT_FOUR_LEG))]
    spot = {}
    for t in ("SPY", "QQQ", "IWM"):
        try:
            x = con.sql(f"select date, close from canon.fund_price where ticker = '{t}'").df()
        except Exception:  # noqa: BLE001
            x = pd.DataFrame()
        if x.empty:
            x = con.sql(f"select date, tr_level as close from canon.reference_total_return where ticker = '{t}'").df()
        spot[t] = pd.Series(x.close.to_numpy(), index=pd.to_datetime(x.date)).sort_index()
    rows = []
    for (t, exp), g in legs[legs.ticker.isin(b.index)].groupby(["ticker", "expiry"]):
        g = g.copy()
        k_put = g.loc[g.put_call.eq("Put"), "strike"]
        if k_put.empty:
            continue
        deep_written = g.put_call.eq("Call") & g.side.eq("Written") & (g.strike < 0.3 * k_put.max())
        if deep_written.any():                                   # sides reported the other way round
            g["side"] = g.side.map({"Written": "Purchased", "Purchased": "Written"})
        lp = g[(g.put_call == "Put") & (g.side == "Purchased")].strike
        sp = g[(g.put_call == "Put") & (g.side == "Written")].strike
        sc = g[(g.put_call == "Call") & (g.side == "Written")].strike
        lc = g[(g.put_call == "Call") & (g.side == "Purchased")].strike
        if lp.empty or sp.empty or sc.empty or lp.nunique() > 1 or sp.nunique() > 1 or sc.nunique() > 1:
            continue
        f = b.loc[t]
        sub = str(f.sub_strategy)
        a = abs(float(tstart[t])) if np.isfinite(tstart.get(t, np.nan)) else \
            (0.05 if sub.startswith("Ultra") or "-5% to" in sub else 0.0)   # buffer starts after a 5% loss
        s0 = lp.max() / (1 - a)
        if sp.min() >= lp.max() or sc.min() <= s0 or (lc > 0.5 * s0).any():
            continue                                             # not a buffer: a spread, collar or upside leg
        ref = g.ref_ticker.dropna().iloc[0] if g.ref_ticker.notna().any() else f.get("reference_ticker")
        ref = {"SPX": "SPY", "VOO": "VOO"}.get(ref, ref) if isinstance(ref, str) else None
        start = pd.Timestamp(exp) - pd.Timedelta(days=364)
        rows.append({"ticker": t, "issuer": f.issuer, "sub_strategy": f.sub_strategy, "buffer_pct": f.buffer_pct,
                     "ref_ticker": ref, "expiry": pd.Timestamp(exp), "est_start": start,
                     "ref_price_s0": s0, "buffer_start": a, "buffer": (lp.max() - sp.min()) / s0,
                     "gross_cap_actual": sc.min() / s0 - 1, "first_report": g.report_date.min(),
                     "sides_swapped": bool(deep_written.any())})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # outcome period from the spacing of each fund's own expiries (names often do not say: AllianzIM's
    # "Buffer15" funds reset quarterly); the master list's period when a fund shows one expiry only
    named = b.outcome_period.map(PERIOD_MONTHS)
    # a laddered fund holds several series at once: its expiry spacing is not its outcome period
    ladder = legs.groupby(["ticker", "report_date"]).expiry.nunique().groupby("ticker").max() >= 3

    def months_of(g):
        e = pd.Series(sorted(g.expiry.unique()))
        if len(e) < 2 or ladder.get(g.name, False):
            return named.get(g.name, 12) if pd.notna(named.get(g.name)) else 12
        gap = e.diff().dt.days.median() / 30.44
        return min(PERIOD_MONTHS.values(), key=lambda mo: abs(mo - gap))
    out["period_months"] = out.ticker.map(out.groupby("ticker").apply(months_of)).astype(int)
    days = {3: 91, 6: 182, 12: 364, 24: 728}            # 364 days for annual funds, as in step 4
    out["est_start"] = [e - pd.Timedelta(days=days[int(mo)]) for e, mo in zip(out.expiry, out.period_months)]
    # a fund's first outcome period can be a short stub (PGIM, mid-2024): it starts at launch
    launch = pd.to_datetime(b.get("inception", pd.Series(dtype=object)), errors="coerce")
    first_px = con.sql("select ticker, min(date) d from canon.fund_price group by 1").df().set_index("ticker").d
    start0 = out.ticker.map(launch).fillna(out.ticker.map(pd.to_datetime(first_px)))
    out["stub_period"] = start0.notna() & (start0 > out.est_start + pd.Timedelta(days=20))
    out.loc[out.stub_period, "est_start"] = start0[out.stub_period]
    keep = []
    for r in out.itertuples():                           # the strikes must be on this reference
        x = spot.get(r.ref_ticker)
        px = x.asof(r.est_start) if x is not None and len(x) else np.nan
        keep.append(not np.isfinite(px) or 0.75 < r.ref_price_s0 / px < 1.33)
    out = out[np.array(keep)]
    ok = out.buffer.between(0.04, 0.40) & out.gross_cap_actual.between(0.0, 0.8)
    return out[ok].sort_values(["ticker", "expiry"]).reset_index(drop=True)


def _financing() -> pd.Series:
    from engine.first_product import financing_spread
    return financing_spread()


def buffer_costs(con, master: pd.DataFrame) -> pd.DataFrame:
    """Actual cap of every four-leg buffer fund-period in N-PORT, its fair cap on the listed smile,
    and the per-fund cost breakdown (see the module docstring)."""
    b = master[master.fund_type.eq("Buffer / defined outcome")].copy()
    act = four_leg_caps(con, b)
    if act.empty:
        return act
    act["fee"] = act.issuer.map(FEES).fillna(DEFAULT_FEE)
    fin = _financing()
    fin_med = float(fin.median()) if len(fin) else 0.0
    rows = []
    for ref_t, g in act.groupby("ref_ticker"):
        und = OPTION_INDEX.get(str(ref_t))
        if und is None:
            continue
        idx = trading_dates(con, und)
        g = g[g.est_start <= idx.max()].copy()
        g["model_date"] = pd.to_datetime([on_or_before(idx, d) for d in g.est_start])
        g = g[g.model_date.notna() & g.buffer.notna()].copy()
        if g.empty:
            continue
        g["T"] = (g.expiry - g.model_date).dt.days / 365.0
        g = g[g["T"] > 0.05]
        mk = load_markets_svi(con, und, list(zip(g.model_date, g["T"])))
        save_cache()
        for r in g.itertuples():
            m = mk.get((r.model_date, r.T))
            if m is None:
                continue
            f = float(fin.get(f"{r.model_date:%Y-%m}", fin_med))
            div = dividend_budget(m)
            c_fair = solve_cap(m, r.buffer, r.buffer_start)
            c_fin = solve_cap(m, r.buffer, r.buffer_start, budget=div - f * r.T)
            give_up = (div - f * r.T) - overlay_value(m, r.buffer, r.gross_cap_actual, r.buffer_start)
            row = r._asdict()
            row.pop("Index")
            row.update({"index": und, "r": m.r, "q": m.q, "atm_vol": m.vol(m.F), "financing_spread": f,
                        "cap_fair": c_fair, "cap_after_financing": c_fin,
                        "cost_dividends": div, "cost_financing": f * r.T, "cost_execution": give_up,
                        "cost_fee": r.fee * r.T})
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    fair = out.cap_fair.replace(np.inf, np.nan)
    out["cap_efficiency"] = out.gross_cap_actual / fair.where(fair > 0)
    out["cap_shortfall_pp"] = (fair - out.gross_cap_actual) * 100
    out["shortfall_financing_pp"] = (fair - out.cap_after_financing.replace(np.inf, np.nan)) * 100
    out["shortfall_execution_pp"] = out.cap_shortfall_pp - out.shortfall_financing_pp
    out["cost_total"] = out[["cost_dividends", "cost_financing", "cost_execution", "cost_fee"]].sum(axis=1)
    for c in ("cost_dividends", "cost_financing", "cost_execution", "cost_fee", "cost_total"):
        out[f"{c}_pa"] = out[c] / out["T"]
    return out.sort_values(["ticker", "expiry"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------- buffers
def buffer_funds(con, master, fund, ref, end, rf, costs: pd.DataFrame | None = None) -> pd.DataFrame:
    b = master[master.fund_type.eq("Buffer / defined outcome")].copy()
    # funds found in CRSP often do not name their index or buffer: take them from their own FLEX legs
    if costs is not None and len(costs):
        legs = costs.groupby("ticker").agg(ref=("ref_ticker", "first"), buf=("buffer", "median"),
                                           months=("period_months", "first"))
        legs["ref"] = legs.ref.replace({"VOO": "SPY", "SPX": "SPY"})
        b["reference_ticker"] = b.reference_ticker.fillna(b.ticker.map(legs.ref))
        b["buffer_pct"] = b.buffer_pct.fillna((b.ticker.map(legs.buf) * 100).round(1))
        label = {v: k for k, v in PERIOD_MONTHS.items()}
        from_legs = b.ticker.map(legs.months).map(label)
        crsp = b.get("source", pd.Series("", index=b.index)).eq("CRSP discovery")
        b.loc[crsp & from_legs.notna(), "outcome_period"] = from_legs[crsp & from_legs.notna()]
    b["structure"] = [_buffer_class(s, x) for s, x in zip(b.sub_strategy, b.buffer_pct)]
    b["buffer_bucket"] = b.buffer_pct.map(_buffer_bucket)
    b["peer_group"] = (b.reference_ticker.astype(str) + " | " + b.outcome_period.astype(str) + " | "
                       + b.structure + " | " + b.buffer_bucket)
    b["family"] = (b.issuer + " | " + b.sub_strategy.astype(str) + " | "
                   + b.buffer_pct.map(lambda x: "" if pd.isna(x) else f"{x:g}%") + " | "
                   + b.reference_ticker.astype(str) + " | " + b.outcome_period.astype(str))
    b["fee"] = b.issuer.map(FEES)
    annual = set(b.loc[b.outcome_period.eq("Annual"), "ticker"])

    # 1. cost: actual vs fair cap, every N-PORT outcome period (step 3: every index and outcome period)
    if costs is not None and len(costs):
        caps = costs[costs.cap_efficiency.notna()].copy()
        caps["gross_cap_svi"] = caps.cap_fair
    else:   # before step 3: annual funds from step 4's comparison
        caps = pd.read_csv(RESULTS / "caps_model_vs_actual.csv")
        caps = caps[caps.ticker.isin(annual)].copy()
        caps["gross_cap_svi"] = caps.gross_cap_svi.replace(np.inf, np.nan)
        caps = caps[caps.gross_cap_svi > 0]
        caps["cap_efficiency"] = caps.gross_cap_actual / caps.gross_cap_svi
        caps["cap_shortfall_pp"] = (caps.gross_cap_svi - caps.gross_cap_actual) * 100
    c = caps.groupby("ticker").agg(nport_periods=("expiry", "size"), cap_actual_mean=("gross_cap_actual", "mean"),
                                   cap_fair_mean=("gross_cap_svi", "mean"), cap_efficiency=("cap_efficiency", "mean"),
                                   cap_shortfall_pp=("cap_shortfall_pp", "mean"))
    if "cost_total_pa" in caps:
        c = c.join(caps.groupby("ticker")[["cost_dividends_pa", "cost_financing_pa", "cost_execution_pa",
                                           "cost_fee_pa", "cost_total_pa"]].mean())

    # 2. delivery: NAV return vs the payoff at the fund's own cap, completed periods.
    #    robustness.fund_check measures every fund against the S&P 500, so only S&P 500-linked funds are used
    spx_linked = set(b.loc[b.reference_ticker.isin(["SPY", "SPX", "VOO"]), "ticker"])
    fc = pd.read_csv(RESULTS / "robustness_fund_check.csv")
    fc = fc[fc.ticker.isin(annual & spx_linked) & fc.gap_actual_cap_pp.notna()]
    d = fc.groupby("ticker").agg(completed_periods=("end", "size"), delivery_gap_pp=("gap_actual_cap_pp", "mean"),
                                 delivery_abs_gap_pp=("gap_actual_cap_pp", lambda x: x.abs().mean()))

    # current terms, latest snapshot
    t = con.sql("""select ticker, outcome_end, starting_cap_net, remaining_cap_net, remaining_buffer_net,
                          snapshot as terms_snapshot
                   from canon.fund_terms where snapshot = (select max(snapshot) from canon.fund_terms)""").df()

    # 3. outcome over the common window
    rows = []
    for r in b.itertuples():
        f, x = fund.get(r.ticker), ref.get(str(r.reference_ticker))
        s = window_stats(f.adj_close, x, end, WINDOW_MONTHS, rf) if f is not None and x is not None else {}
        rows.append({"ticker": r.ticker, **s})
    w = pd.DataFrame(rows).set_index("ticker")
    w["capture_ratio"] = w.up_capture / w.down_capture

    out = (b.set_index("ticker").join(c).join(d).join(t.set_index("ticker")).join(w).reset_index())
    out = score(out, "peer_group", {"cap_efficiency": True, "delivery_abs_gap_pp": False, "capture_ratio": True},
                min_pillars=1)
    return out, caps, fc


def buffer_families(funds: pd.DataFrame, caps: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    fam = funds.set_index("ticker").family
    caps, fc = caps.assign(family=caps.ticker.map(fam)), fc.assign(family=fc.ticker.map(fam))
    g = funds.groupby("family").agg(
        issuer=("issuer", "first"), structure=("structure", "first"), sub_strategy=("sub_strategy", "first"),
        buffer_pct=("buffer_pct", "first"), reference_ticker=("reference_ticker", "first"),
        outcome_period=("outcome_period", "first"), peer_group=("peer_group", "first"), fee=("fee", "first"),
        funds=("ticker", "size"), tickers=("ticker", lambda x: " ".join(sorted(x))),
        current_starting_cap_net_median=("starting_cap_net", "median"),
        ann_return_median=("ann_return", "median"), ref_ann_return=("ref_ann_return", "median"),
        up_capture=("up_capture", "median"), down_capture=("down_capture", "median"),
        max_drawdown_median=("max_drawdown", "median"), funds_in_window=("ann_return", "count"))
    g["capture_ratio"] = g.up_capture / g.down_capture
    g = g.join(caps.groupby("family").agg(nport_periods=("expiry", "size"), cap_efficiency=("cap_efficiency", "mean"),
                                          cap_shortfall_pp=("cap_shortfall_pp", "mean")))
    cost_cols = [c for c in ("cost_dividends_pa", "cost_financing_pa", "cost_execution_pa", "cost_fee_pa",
                             "cost_total_pa") if c in caps]
    if cost_cols:
        g = g.join(caps.groupby("family")[cost_cols].mean())
    g = g.join(fc.groupby("family").agg(completed_periods=("end", "size"),
                                        delivery_gap_pp=("gap_actual_cap_pp", "mean"),
                                        delivery_abs_gap_pp=("gap_actual_cap_pp", lambda x: x.abs().mean())))
    g = score(g.reset_index(), "peer_group",
              {"cap_efficiency": True, "delivery_abs_gap_pp": False, "capture_ratio": True}, min_pillars=1)
    return g.sort_values(["peer_group", "rank_in_peer_group"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------- income
def income_funds(master, fund, ref, end, rf) -> pd.DataFrame:
    m = master[master.fund_type.eq("Derivative income")].copy()
    rows = []
    for r in m.itertuples():
        ra = r.reference_asset if isinstance(r.reference_asset, str) else "Other"
        no_ref = ("Crypto", "Bond", "Sector", "Short single stock")   # no fair single reference: not scored
        if ra in no_ref:
            rt, peer, note = None, ra, "no comparable reference; measured, not scored"
        elif ra in INCOME_REFERENCE:
            rt = INCOME_REFERENCE[ra]
            peer = ra if ra in INDEX_PEERS else "Single stock" if rt != "SPY" else "Other equity (vs SPY)"
            note = "" if rt != "SPY" or ra in INDEX_PEERS else "no listed reference; compared with SPY"
        else:                                                           # a single stock by its ticker
            rt = ra if ra in ref else None
            peer, note = "Single stock", "" if rt else f"no price history for {ra} yet (refresh the free data)"
        row = {"ticker": r.ticker, "issuer": r.issuer, "sub_strategy": r.sub_strategy,
               "reference_asset": ra, "reference_ticker": rt, "peer_group": peer, "reference_note": note}
        f, x = fund.get(r.ticker), ref.get(rt)
        if f is None or x is None:
            rows.append(row)
            continue
        row["inception"] = f.index.min().date()
        s = window_stats(f.adj_close, x, end, WINDOW_MONTHS, rf)
        row.update(s)
        if s:   # price return over the window shows how much of the distribution came out of NAV
            p0 = _monthly(f.close)[end.to_period("M") - WINDOW_MONTHS]
            row["price_return_ann"] = (f.close.asof(end) / p0) ** (12 / WINDOW_MONTHS) - 1
        last = f[f.index > end - pd.Timedelta(days=365)]
        row["ttm_yield"] = last.dividends.fillna(0).sum() / f.close.asof(end)
        x0 = x[x.index <= f.index.min()]
        if len(x0):
            yrs = (end - f.index.min()).days / 365.25
            row["since_inception_ann"] = (f.adj_close.asof(end) / f.adj_close.iloc[0]) ** (1 / yrs) - 1
            row["ref_since_inception_ann"] = (x.asof(end) / x0.iloc[-1]) ** (1 / yrs) - 1
        rows.append(row)
    out = pd.DataFrame(rows)
    out["sharpe_vs_ref"] = out.sharpe - out.ref_sharpe
    out["capture_ratio"] = out.up_capture / out.down_capture
    out = score(out, "peer_group", {"ttm_yield": True, "return_gap": True, "down_capture": False,
                                    "sharpe_vs_ref": True})
    return out.sort_values(["peer_group", "rank_in_peer_group"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------- hedged equity, autocallables
def other_funds(master, fund, ref, end, rf) -> pd.DataFrame:
    m = master[master.fund_type.isin(["Hedged equity", "Autocallable"])].copy()
    rows = []
    for r in m.itertuples():
        ra = r.reference_asset if isinstance(r.reference_asset, str) else "Other"
        rt = INCOME_REFERENCE.get(ra, "SPY")
        row = {"ticker": r.ticker, "fund_type": r.fund_type, "issuer": r.issuer,
               "status": getattr(r, "status", "Live"), "sub_strategy": r.sub_strategy, "reference_asset": ra,
               "reference_ticker": rt, "peer_group": f"{r.fund_type} | {ra if ra in INDEX_PEERS else 'Other (vs SPY)'}"}
        f, x = fund.get(r.ticker), ref.get(rt)
        if f is not None and x is not None:
            row["inception"] = f.index.min().date()
            fe = min(end, f.index.max())           # a closed fund: its own last month
            # longest window available, WINDOW_MONTHS at most, MIN_WINDOW_MONTHS at least
            avail = (fe.to_period("M") - f.index.min().to_period("M")).n - 1
            for months in [WINDOW_MONTHS] + list(range(min(avail, WINDOW_MONTHS - 1), MIN_WINDOW_MONTHS - 1, -1)):
                st = window_stats(f.adj_close, x, fe, months, rf)
                if st:
                    row.update(st)
                    row["window_months"], row["window_end"] = months, fe.date()
                    break
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for c in ("sharpe", "ref_sharpe", "up_capture", "down_capture", "return_gap"):
        if c not in out:
            out[c] = np.nan
    out["sharpe_vs_ref"] = out.sharpe - out.ref_sharpe
    out["capture_ratio"] = out.up_capture / out.down_capture
    out = score(out, "peer_group", {"return_gap": True, "down_capture": False, "sharpe_vs_ref": True})
    return out.sort_values(["peer_group", "rank_in_peer_group"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------- survivorship
def survivorship(master, fund, ref, min_months: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each fund's annualised return minus its reference's, over the fund's whole life."""
    rows = []
    for r in master.itertuples():
        if r.fund_type == "Unclassified":
            continue
        rt = r.reference_ticker if isinstance(getattr(r, "reference_ticker", None), str) else \
            INCOME_REFERENCE.get(r.reference_asset if isinstance(r.reference_asset, str) else "Other", "SPY")
        rt = {"SPX": "SPY"}.get(rt, rt)
        f, x = fund.get(r.ticker), ref.get(rt)
        if f is None or x is None:
            continue
        lv = f.adj_close.dropna()
        t0, t1 = lv.index.min(), min(lv.index.max(), x.index.max())
        yrs = (t1 - t0).days / 365.25
        if yrs * 12 < min_months or x.index.min() > t0:
            continue
        fr = (lv.asof(t1) / lv.iloc[0]) ** (1 / yrs) - 1
        xr = (x.asof(t1) / x.asof(t0)) ** (1 / yrs) - 1
        rows.append({"ticker": r.ticker, "fund_type": r.fund_type, "issuer": r.issuer,
                     "status": getattr(r, "status", "Live"), "reference_ticker": rt, "start": t0.date(),
                     "end": t1.date(), "years": yrs, "ann_return": fr, "ref_ann_return": xr,
                     "return_gap": fr - xr})
    d = pd.DataFrame(rows)
    if d.empty:
        return d, d
    s = (d.groupby(["fund_type", "status"]).return_gap.agg(funds="size", median_gap="median", mean_gap="mean")
         .unstack("status"))
    s.columns = [f"{a}_{b.lower()}" for a, b in s.columns]
    for t, g in d.groupby("fund_type"):   # all funds vs survivors only: the survivorship bias
        s.loc[t, "median_gap_all"] = g.return_gap.median()
        s.loc[t, "median_gap_live_only"] = g[g.status.eq("Live")].return_gap.median()
    return d, s.reset_index()


# ---------------------------------------------------------------------------------- charts
def cost_chart(fam: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    need = ["cost_dividends_pa", "cost_financing_pa", "cost_execution_pa", "cost_fee_pa"]
    if not all(c in fam for c in need):
        return
    f = fam.dropna(subset=need).sort_values("cost_total_pa").tail(30)
    if f.empty:
        return
    labels = [f"{r.issuer.split(' (')[0]} {r.sub_strategy} {r.buffer_pct:g}% {r.reference_ticker} {r.outcome_period}"
              if pd.notna(r.buffer_pct) else f"{r.issuer} {r.sub_strategy} {r.reference_ticker}" for r in f.itertuples()]
    parts = [("cost_dividends_pa", "Dividends forgone", "#6A9BD1"), ("cost_financing_pa", "Financing", "#C0392B"),
             ("cost_execution_pa", "Execution give-up (cap below fair)", "#D9822B"), ("cost_fee_pa", "Fee", "#8A94A3")]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(f) + 1.6), dpi=150)
    left = np.zeros(len(f))
    for col, lab, colr in parts:
        v = f[col].to_numpy() * 100
        ax.barh(labels, v, left=left, color=colr, label=lab)
        left = left + np.where(v > 0, v, 0)
    for y, tot in enumerate(f.cost_total_pa * 100):
        ax.text(left[y] + 0.05, y, f"{tot:.2f}%", va="center", fontsize=7.5)
    ax.set_xlabel("Cost to the investor, % of notional per year (vs owning the total-return index)")
    ax.set_title("Buffer families: where the cost goes (N-PORT outcome periods, fair value on the listed smile)",
                 loc="right", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "teardown_buffer_costs.png")
    plt.close(fig)


def charts(fam: pd.DataFrame, inc: pd.DataFrame, end: pd.Timestamp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Innovator": "#1F4E79", "First Trust (FT Vest)": "#D9822B"}
    f = fam[fam.cap_efficiency.notna()].sort_values("cap_efficiency")
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(f) + 1.4), dpi=150)
    labels = [f"{r.issuer.split(' (')[0]} {r.sub_strategy} {r.buffer_pct:g}% {r.reference_ticker} "
              f"{r.outcome_period} ({r.nport_periods:.0f} periods)" for r in f.itertuples()]
    ax.barh(labels, f.cap_efficiency * 100, color=[colors.get(i, "#8A94A3") for i in f.issuer])
    for y, (v, gap) in enumerate(zip(f.cap_efficiency * 100, f.delivery_abs_gap_pp)):
        txt = f"{v:.0f}%" + (f"   delivery gap {gap:.2f} pp" if pd.notna(gap) else "")
        ax.text(v + 0.5, y, txt, va="center", fontsize=7.5)
    ax.axvline(100, color="#8A94A3", lw=0.8, ls="--")
    ax.set_xlim(0, 150)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Cap efficiency: actual cap / fair cap (%)")
    ax.set_title("Buffer families with N-PORT data: share of the option budget passed on to investors",
                 loc="right", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "teardown_buffer_families.png")
    plt.close(fig)

    # one panel per index peer group, scored funds only: single-stock and "other" funds are compared
    # with different references, and a few extreme ones squash a shared axis
    groups = [("S&P 500", "#1F4E79"), ("Nasdaq-100", "#2E8B57"), ("Russell 2000", "#8E5EA2")]
    i = inc[inc.peer_group.isin([g for g, _ in groups]) & inc.score.notna()].dropna(
        subset=["up_capture", "down_capture"])
    if i.empty:
        return
    vals = pd.concat([i.up_capture, i.down_capture]) * 100
    lo, hi = max(0.0, float(vals.min()) - 8), float(vals.max()) + 8
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=150, sharex=True, sharey=True)
    for ax, (grp, col) in zip(axes, groups):
        g = i[i.peer_group.eq(grp)].sort_values("up_capture")
        ax.plot([lo, hi], [lo, hi], color="#B8BEC6", lw=0.8, ls="--", zorder=1)
        ax.scatter(g.down_capture * 100, g.up_capture * 100, s=28, color=col, zorder=3)
        # label each point on whichever side (right, left, above, below) is clear of other labels and points
        span = hi - lo
        cw, lh, rad = 0.0155 * span, 0.045 * span, 0.02 * span
        pts = list(zip(g.down_capture * 100, g.up_capture * 100))
        boxes = []

        def clash(b):
            x0, x1, y0, y1 = b
            if any(x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1 for bx0, bx1, by0, by1 in boxes):
                return True
            return any(x0 - rad < px < x1 + rad and y0 - rad < py < y1 + rad for px, py in pts)
        for r in g.sort_values("down_capture").itertuples():
            x, y = r.down_capture * 100, r.up_capture * 100
            w = cw * len(r.ticker)
            cands = [(x + rad, y, "left", (x + rad, x + rad + w, y - lh / 2, y + lh / 2)),
                     (x - rad, y, "right", (x - rad - w, x - rad, y - lh / 2, y + lh / 2)),
                     (x, y + rad + lh / 2, "center", (x - w / 2, x + w / 2, y + rad, y + rad + lh)),
                     (x, y - rad - lh / 2, "center", (x - w / 2, x + w / 2, y - rad - lh, y - rad))]
            tx, ty, ha, box = next((c for c in cands if not clash(c[3])), cands[0])
            boxes.append(box)
            ax.text(tx, ty, r.ticker, fontsize=8, ha=ha, va="center", color="#1F2937", zorder=4)
        ax.set_title(f"{grp} ({len(g)} funds)", loc="left", fontsize=10, color=col)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Downside capture (%), lower is better", fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Upside capture (%), higher is better", fontsize=9)
    fig.suptitle(f"Index option-income ETFs vs their index, {WINDOW_MONTHS} months to {end:%d %b %Y}: "
                 "above the dashed line, a fund kept more of the rises than of the falls",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "teardown_income.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------- main
def main(con=None) -> None:
    pd.set_option("display.width", 220)
    con = con or connect()
    RESULTS.mkdir(exist_ok=True)
    master = pd.read_csv(RESULTS / "fund_master.csv")
    fund, ref, end, rf = load(con, master)
    print(f"Common window: {WINDOW_MONTHS} months to {end:%Y-%m-%d}; SOFR over the window {rf:.2%}")
    print("Universe: " + ", ".join(f"{k} {v}" for k, v in master.fund_type.value_counts().items())
          + (f"; closed funds {int(master.status.eq('Closed').sum())}" if "status" in master else ""))

    costs = buffer_costs(con, master)
    costs.to_csv(RESULTS / "teardown_buffer_costs.csv", index=False)
    if len(costs):
        print(f"\nBuffer cost breakdown: {len(costs)} fund-periods, {costs.ticker.nunique()} funds, "
              f"{', '.join(sorted(costs['index'].unique()))}; periods by length: "
              f"{costs.period_months.value_counts().sort_index().to_dict()}")
        cc = ["cost_dividends_pa", "cost_financing_pa", "cost_execution_pa", "cost_fee_pa", "cost_total_pa"]
        print("Median cost per year (% of notional) by index:\n"
              + (costs.groupby("index")[cc].median() * 100).round(2).to_string())

    bf, caps, fc = buffer_funds(con, master, fund, ref, end, rf, costs)
    bf.to_csv(RESULTS / "teardown_buffer_funds.csv", index=False)
    fam = buffer_families(bf, caps, fc)
    fam.to_csv(RESULTS / "teardown_buffer_families.csv", index=False)
    inc = income_funds(master, fund, ref, end, rf)
    inc.to_csv(RESULTS / "teardown_income.csv", index=False)
    oth = other_funds(master, fund, ref, end, rf)
    oth.to_csv(RESULTS / "teardown_other_funds.csv", index=False)
    surv, surv_sum = survivorship(master, fund, ref)
    surv.to_csv(RESULTS / "teardown_survivorship.csv", index=False)
    charts(fam, inc, end)
    cost_chart(fam)

    print(f"\nBuffer funds: {len(bf)}, scored {bf.score.notna().sum()}; families: {len(fam)}, "
          f"scored {fam.score.notna().sum()}")
    cols = ["family", "funds", "fee", "nport_periods", "cap_efficiency", "cap_shortfall_pp",
            "completed_periods", "delivery_abs_gap_pp", "up_capture", "down_capture", "pillars_used", "score",
            "rank_in_peer_group"]
    for p, g in fam[fam.score.notna()].groupby("peer_group"):
        print(f"\n[{p}]\n" + g[cols].round(3).to_string(index=False))
    print(f"\nDerivative income: {len(inc)} funds, scored {inc.score.notna().sum()}")
    cols = ["ticker", "issuer", "reference_ticker", "ttm_yield", "ann_return", "ref_ann_return", "return_gap",
            "price_return_ann", "up_capture", "down_capture", "max_drawdown", "sharpe_vs_ref", "score",
            "rank_in_peer_group"]
    for p, g in inc.groupby("peer_group"):
        print(f"\n[{p}]\n" + g[cols].round(3).to_string(index=False))
    if len(oth):
        print(f"\nHedged equity and autocallables: {len(oth)} funds, scored {oth.score.notna().sum()}")
        cols = ["ticker", "issuer", "status", "reference_ticker", "ann_return", "ref_ann_return", "return_gap",
                "down_capture", "sharpe_vs_ref", "score", "rank_in_peer_group"]
        for p, g in oth.groupby("peer_group"):
            print(f"\n[{p}]\n" + g.reindex(columns=cols).round(3).to_string(index=False))
    if len(surv_sum):
        print("\nSurvivorship: annualised return minus reference over each fund's life\n"
              + surv_sum.round(4).to_string(index=False))
    print("\n-> results/teardown_buffer_funds.csv, teardown_buffer_families.csv, teardown_income.csv, "
          "teardown_buffer_costs.csv, teardown_other_funds.csv, teardown_survivorship.csv, "
          "teardown_buffer_families.png, teardown_income.png, teardown_buffer_costs.png")


if __name__ == "__main__":
    main()
