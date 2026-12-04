"""
Regression check: key outputs in results/ against the saved baseline (tests/baseline.json).
Run after the engine (python engine/run_all.py --tests). Skips if results/ has not been produced.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from key_results import RESULTS, TOLERANCE, live, stable  # noqa: E402

BASELINE = HERE / "baseline.json"


class Skip(Exception):
    pass


def _need_results():
    if not (RESULTS / "regimes_validation.csv").exists():
        raise Skip("results/ not produced yet: run python engine/run_all.py first")


def test_stable_results_match_baseline():
    _need_results()
    base = json.loads(BASELINE.read_text())["stable"]
    now = stable()
    bad = []
    for k, v in base.items():
        tol = TOLERANCE.get(k, 0)
        if k not in now or abs(now[k] - v) > tol:
            bad.append(f"{k}: baseline {v}, now {now.get(k)} (tolerance {tol})")
    assert not bad, ("Key results moved. If the change is intended, refresh with "
                     "python tests/make_baseline.py\n  " + "\n  ".join(bad))


def test_live_results_are_sensible():
    _need_results()
    base = json.loads(BASELINE.read_text())["live"]
    now = live()
    assert now["scores_in_range"], "a teardown score is outside 0-100"
    assert now["income_funds_scored"] >= base["income_funds_scored"] - 2, now
    assert now["buffer_families_scored"] >= base["buffer_families_scored"] - 2, now
    assert now["funds_total"] >= base["funds_total"] - 10, f"master list shrank: {now['funds_total']}"
    assert now["nport_fund_periods"] >= base["nport_fund_periods"], f"N-PORT caps lost: {now['nport_fund_periods']}"
    assert now["nport_funds"] >= base["nport_funds"], f"N-PORT funds lost: {now['nport_funds']}"
    assert now["regime_loss_prob_gap"] < 0.05, f"regime model off history: {now['regime_loss_prob_gap']:.3f}"
    assert now["regime_mean_gap"] < 0.02, f"regime model off history: {now['regime_mean_gap']:.3f}"


def test_structures_checks_pass():
    """Step 9 writes its own checks (exact pricer vs step 4, cost identity, Heston fit, Monte Carlo vs exact)."""
    import pandas as pd
    f = RESULTS / "structures_checks.csv"
    if not f.exists():
        raise Skip("step 9 (structures) has not been run yet")
    c = pd.read_csv(f)
    bad = c[~c["pass"].astype(bool)]
    assert bad.empty, "structures checks failed:\n" + bad.to_string(index=False)
