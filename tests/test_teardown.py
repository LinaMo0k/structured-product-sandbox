"""Checks of the step-3 teardown pieces: fund discovery, classification, the cost breakdown. No data needed."""
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.fund_master import classify_discovered  # noqa: E402
from engine.pricing import Market, dividend_budget, overlay_value, solve_cap  # noqa: E402


def _market(vol=0.18, skew=-0.25, r=0.04, q=0.015, T=1.0):
    x = np.linspace(-1.5, 1.0, 101)
    return Market(date(2025, 1, 2), 100.0, r, q, T, x, np.maximum(vol + skew * x, 0.05))


def test_discovery_categories():
    sys.path.insert(0, str(ROOT))
    from pull_all import discovery_category
    cases = {
        "iShares Currency Hedged MSCI EAFE ETF": None,
        "Global X S&P 500 Covered Call ETF": "derivative_income",
        "JPMorgan Hedged Equity Laddered Overlay ETF": "hedged_equity",
        "Calamos Autocallable Income ETF": "autocallable",
        "AllianzIM U.S. Large Cap Buffer10 Jan ETF": "defined_outcome",
        "Vanguard Total Stock Market ETF": None,
    }
    for name, want in cases.items():
        assert discovery_category(name) == want, (name, discovery_category(name), want)


def test_classify_discovered_funds():
    def row(name, cat="defined_outcome"):
        return classify_discovered(SimpleNamespace(ticker="X", fund_name=name, category=cat, mgmt_name=""))
    r = row("AllianzIM U.S. Large Cap Buffer10 Jan ETF")
    assert (r["issuer"], r["reference_ticker"], r["outcome_period"], r["series_month"], r["sub_strategy"],
            r["buffer_pct"]) == ("AllianzIM", "SPY", "Annual", "JAN", "Buffer", 10.0), r
    r = row("PGIM S&P 500 Buffer 12 ETF - July")          # the 500 in the index name is not the buffer
    assert r["buffer_pct"] == 12.0 and r["series_month"] == "JUL", r
    r = row("FT Vest Russell 2000 Buffer ETF - Feb")
    assert r["reference_ticker"] == "IWM" and r["buffer_pct"] is None, r
    r = row("Innovator Nasdaq-100 10 Floor ETF - Quarterly")
    assert (r["reference_ticker"], r["outcome_period"], r["sub_strategy"], r["buffer_pct"]) == \
        ("QQQ", "Quarterly", "Floor", -10.0), r
    r = row("iShares Large Cap Max Buffer Jun ETF")
    assert r["sub_strategy"] == "Max Buffer" and r["buffer_pct"] == 100.0, r
    r = row("JPMorgan Hedged Equity Laddered Overlay ETF", "hedged_equity")
    assert r["fund_type"] == "Hedged equity" and r["priority"] == 2, r


def test_buffer_cost_breakdown():
    """Execution give-up is zero at the cap after financing, and the cap shortfall splits exactly."""
    m, b, fin = _market(), 0.10, 0.004
    div = dividend_budget(m)
    c_fair = solve_cap(m, b)
    c_fin = solve_cap(m, b, budget=div - fin * m.T)
    assert c_fin < c_fair                                    # financing costs cap
    give_up = lambda c: (div - fin * m.T) - overlay_value(m, b, c)   # noqa: E731
    assert abs(give_up(c_fin)) < 1e-9
    assert give_up(c_fin - 0.01) > 0                         # a lower actual cap: the fund kept budget
    assert abs(give_up(c_fair) + fin * m.T) < 1e-9           # at the fair cap, nothing left for financing
    c_act = c_fin - 0.012
    total, fin_pp, exe_pp = c_fair - c_act, c_fair - c_fin, c_fin - c_act
    assert abs(total - fin_pp - exe_pp) < 1e-12
