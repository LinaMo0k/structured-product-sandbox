"""
The key outputs the regression test watches, read from results/.

STABLE numbers depend only on option data (ends 29 Aug 2025) and the code: a weekly data refresh
must not move them. A change means the code or the option data changed, and is either a bug or
an intended change (then refresh the baseline: python tests/make_baseline.py).
LIVE numbers move with each week's prices; the test only checks they stay in a sensible range.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _csv(name):
    return pd.read_csv(RESULTS / name)


def stable() -> dict:
    out = {}
    v = _csv("caps_validation_summary.csv")
    t = v[v["sample"].eq("test") & v.model.str.contains("final")].iloc[0]
    out["caps_test_periods"] = int(t.n)
    out["caps_test_mae_pp"] = float(t.mae_pp)
    out["caps_test_mean_error_pp"] = float(t.mean_error_pp)
    out["caps_all_periods"] = int(v[v["sample"].eq("all")].n.iloc[0])
    cm = _csv("execution_cost_model.csv").iloc[0]
    out.update({"cost_c0": float(cm.c0), "cost_c_r": float(cm.c_r), "cost_c_vol": float(cm.c_vol)})
    fp = _csv("first_product_summary.csv")
    for b in ("10%", "15%"):
        r = fp[fp.buffer.eq(b) & fp.regime.eq("All")].iloc[0]
        out[f"fp_{b}_median_net_cap"] = float(r.median_net_cap)
        out[f"fp_{b}_mean_return"] = float(r.buffer_mean)
        out[f"fp_{b}_vintages"] = int(r.vintages)
    bs = _csv("robustness_bootstrap.csv")
    g = bs[(bs.buffer.round(2).eq(0.10)) & bs.statistic.eq("return_gap")].iloc[0]
    out["bootstrap_10_return_gap"] = float(g.estimate)
    fc = _csv("robustness_fund_check.csv")
    out["fund_check_median_gap_pp"] = float(fc.gap_actual_cap_pp.median())
    ac = _csv("autocall_summary.csv")
    for s in ("70% barrier", "60% barrier"):
        r = ac[ac.structure.eq(s) & ac.regime.eq("All")].iloc[0]
        out[f"autocall_{s[:2]}_coupon_median"] = float(r.coupon_median)
        out[f"autocall_{s[:2]}_called_share"] = float(r.called_share)
        out[f"autocall_{s[:2]}_loss_share"] = float(r.loss_share)
    f = _csv("financing_spread_sofr_monthly.csv")
    y = f[f.bucket.eq("1y")]
    out["financing_1y_term_mean_bp"] = float(y.spread_term_bp.mean())
    return out


def live() -> dict:
    out = {}
    fm = _csv("fund_master.csv")
    out["funds_total"] = len(fm)
    a = _csv("caps_actual_nport.csv")              # grows as SEC publishes new N-PORT filings
    out["nport_fund_periods"] = len(a)
    out["nport_funds"] = int(a.ticker.nunique())
    tf = _csv("teardown_buffer_families.csv")
    ti = _csv("teardown_income.csv")
    out["buffer_families_scored"] = int(tf.score.notna().sum())
    out["income_funds_scored"] = int(ti.score.notna().sum())
    out["scores_in_range"] = bool(pd.concat([tf.score, ti.score]).dropna().between(0, 100).all())
    rv = _csv("regimes_validation.csv")
    spx = rv[rv.series.str.startswith("S&P 500 price")]
    out["regime_loss_prob_gap"] = float(abs(spx.prob_loss.iloc[0] - spx.prob_loss.iloc[1]))
    out["regime_mean_gap"] = float(abs(spx["mean"].iloc[0] - spx["mean"].iloc[1]))
    return out


# tolerances for STABLE numbers: absolute differences allowed
TOLERANCE = {
    "caps_test_mae_pp": 0.01, "caps_test_mean_error_pp": 0.01,
    "cost_c0": 0.01, "cost_c_r": 0.05, "cost_c_vol": 0.05,
    "fp_10%_median_net_cap": 0.0005, "fp_15%_median_net_cap": 0.0005,
    "fp_10%_mean_return": 0.0005, "fp_15%_mean_return": 0.0005,
    "bootstrap_10_return_gap": 0.0005, "fund_check_median_gap_pp": 0.01,
    "autocall_70_coupon_median": 0.0005, "autocall_60_coupon_median": 0.0005,
    "autocall_70_called_share": 0.005, "autocall_60_called_share": 0.005,
    "autocall_70_loss_share": 0.005, "autocall_60_loss_share": 0.005,
    "financing_1y_term_mean_bp": 0.5,
}
# counts must match exactly unless listed here
