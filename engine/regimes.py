"""
Market regimes and forward outcome distributions (brief: "outcome ranges across market regimes").

1. Regimes. Each month's regime is set by the VIX at the end of the month before, the level an
   adviser sees at launch, in the same three bands the rest of the engine uses:
       Calm      VIX < 15
       Stressed  15 <= VIX < 25
       Crisis    VIX >= 25
   Regimes follow a Markov chain; the monthly transition probabilities are counted from history
   (1996 onward) and reported. Paths are built by a regime-matched block bootstrap: runs of
   consecutive historical S&P 500 months (mean length 6), each starting at a month in the path's
   current regime, with the regime then moving as it did in history. Fat tails, skew and the
   clustering of bad months are kept rather than assumed away.
   (A three-state Markov-switching lognormal model fitted by maximum likelihood was tried first;
   its lowest-volatility state was a short-lived rally state, not a calm market, so the observable
   VIX definition is used instead.)
2. Product terms by regime. A product launched in a given regime is priced in that regime's
   option market. Terms are the medians of the engine's own monthly history for launches in
   that regime (VIX on the launch date, as in results/first_product_summary.csv):
     * 10% / 15% S&P 500 buffers: net cap (results/first_product_vintages.csv);
     * 70% / 60% 2-year autocallables: fair coupon (results/autocall_coupons.csv);
     * dividend yield, for the S&P 500 total-return comparison.
3. Simulation. From each starting regime, and from today's VIX, 20,000 paths of 24 months are
   drawn (real-world outcomes, not prices). Each product's payoff (engine.payoffs) is applied
   to every path.
4. Validation. Started from the chain's long-run regime mix, the simulated one-year returns are
   compared with the historical overlapping 12-month returns, for the S&P 500 and the buffers.

Run after first_product and autocall:  python engine/run_all.py regimes
Outputs (results/): regimes_model.csv, regimes_history.csv, regimes_terms.csv, regimes_outcomes.csv,
                    regimes_validation.csv, regimes_history.png, regimes_outcomes.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.canonical import ROOT, connect  # noqa: E402
from engine.payoffs import Autocall, Buffer  # noqa: E402

RESULTS = ROOT / "results"
STATES = ["Calm", "Stressed", "Crisis"]
BANDS = (15.0, 25.0)                       # VIX cut-offs, as in engine/first_product.py
K = len(STATES)
N_PATHS, HORIZON_M, SEED = 20000, 24, 5
BLOCK_MEAN = 6                             # mean length (months) of the historical runs copied
FEE = 0.0079                               # buffer expense ratio, as in engine/first_product.py
BUFFERS = {"10% buffer": 0.10, "15% buffer": 0.15}
AUTOCALLS = {"Autocall 70% barrier": Autocall(tenor_years=2, coupon_barrier=0.70, protection_barrier=0.70),
             "Autocall 60% barrier": Autocall(tenor_years=2, coupon_barrier=0.60, protection_barrier=0.60)}


def regime_of(vix) -> np.ndarray:
    return np.digitize(np.asarray(vix, dtype=float), BANDS)


# ------------------------------------------------------------------------------- 1. model
def history(con) -> pd.DataFrame:
    """One row per month: price log return of the S&P 500 and the regime at the start of the month."""
    s = con.sql("select date, close from canon.spot where underlying = 'SPX' order by date").df()
    s = pd.Series(s.close.to_numpy(), index=pd.to_datetime(s.date))
    v = con.sql("select date, vix from canon.vol_index where vix is not null order by date").df()
    v = pd.Series(v.vix.to_numpy(), index=pd.to_datetime(v.date))
    ms = s.groupby(s.index.to_period("M")).last()
    mv = v.groupby(v.index.to_period("M")).last()
    h = pd.DataFrame({"spx_close": ms, "log_return": np.log(ms).diff(), "vix_prev_month_end": mv.shift(1)})
    h = h.dropna(subset=["log_return", "vix_prev_month_end"])
    h["regime"] = [STATES[i] for i in regime_of(h.vix_prev_month_end)]
    return h.rename_axis("month").reset_index()


def fit(h: pd.DataFrame) -> dict:
    r = regime_of(h.vix_prev_month_end)
    P = np.zeros((K, K))
    for a, b in zip(r[:-1], r[1:]):
        P[a, b] += 1
    counts = P.sum(1)
    P = P / counts[:, None]
    w, v = np.linalg.eig(P.T)
    st = np.real(v[:, np.argmin(np.abs(w - 1))])
    pools = [h.log_return.to_numpy()[r == k] for k in range(K)]
    return {"P": P, "stationary": st / st.sum(), "pools": pools, "months": np.bincount(r, minlength=K),
            "returns": h.log_return.to_numpy(), "regimes": r}


# ------------------------------------------------------------------------------- 2. terms
def terms_by_state() -> pd.DataFrame:
    fp = pd.read_csv(RESULTS / "first_product_vintages.csv", parse_dates=["vintage"])
    fp["state"] = [STATES[i] if np.isfinite(x) else None for i, x in zip(regime_of(fp.vix.fillna(0)), fp.vix)]
    ac = pd.read_csv(RESULTS / "autocall_coupons.csv", parse_dates=["date"])
    vintages = pd.read_csv(RESULTS / "autocall_vintages.csv", parse_dates=["vintage"])
    vix_at = vintages.drop_duplicates("vintage").set_index("vintage").vix
    ac["state"] = [STATES[i] for i in regime_of(ac.date.map(vix_at))]
    rows = {s: {} for s in STATES}
    for name, b in BUFFERS.items():
        g = fp[np.isclose(fp.buffer, b)].groupby("state")
        for s in STATES:
            rows[s][f"{name} net cap"] = g.get_group(s).net_cap.median()
            rows[s][f"{name} launches"] = len(g.get_group(s))
    q = fp[np.isclose(fp.buffer, 0.10)].groupby("state").q.median()
    for name, col in (("Autocall 70% barrier", "coupon_70% barrier"), ("Autocall 60% barrier", "coupon_60% barrier")):
        g = ac.groupby("state")[col].median()
        for s in STATES:
            rows[s][f"{name} coupon"] = g.get(s, np.nan)
    for s in STATES:
        rows[s]["dividend yield"] = q.get(s, np.nan)
    return pd.DataFrame(rows).T.rename_axis("state").reset_index()


# ------------------------------------------------------------------------------- 3. simulation
def simulate(model: dict, p0: np.ndarray, rng) -> np.ndarray:
    """(N_PATHS, HORIZON_M) monthly log returns; starting regime drawn from p0.
    Regime-matched block bootstrap: each path copies runs of consecutive historical months
    (geometric length, mean BLOCK_MEAN), each run starting at a month in the path's current regime;
    when a run ends, the regime is that of the next historical month. Runs keep the clustering
    of bad months (a crash is several months long) that independent draws lose."""
    ret, reg = model["returns"], model["regimes"]
    n = len(ret)
    starts = [np.flatnonzero(reg == k) for k in range(K)]
    s = rng.choice(K, size=N_PATHS, p=p0)
    pos = np.zeros(N_PATHS, dtype=int)
    left = np.zeros(N_PATHS, dtype=int)
    out = np.empty((N_PATHS, HORIZON_M))
    for t in range(HORIZON_M):
        need = left <= 0
        for k in range(K):
            i = need & (s == k)
            pos[i] = rng.choice(starts[k], size=i.sum())
            left[i] = rng.geometric(1 / BLOCK_MEAN, size=i.sum())
        out[:, t] = ret[pos]
        pos += 1
        left -= 1
        ended = pos >= n
        left[ended] = 0
        pos[ended] = n - 1
        s = reg[pos]
    return out


def _stats(r: np.ndarray) -> dict:
    r = np.sort(r)
    n5 = max(1, int(0.05 * len(r)))
    return {"mean": r.mean(), "p5": np.quantile(r, 0.05), "p25": np.quantile(r, 0.25), "median": np.median(r),
            "p75": np.quantile(r, 0.75), "p95": np.quantile(r, 0.95), "prob_loss": (r < 0).mean(),
            "prob_loss_over_10pct": (r < -0.10).mean(), "expected_shortfall_5pct": r[:n5].mean()}


def outcomes(model: dict, terms: pd.DataFrame, today: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    t = terms.set_index("state")
    rows = []
    for start in STATES + ["Today"]:
        regime = today if start == "Today" else start
        tt = t.loc[regime]
        x = simulate(model, np.eye(K)[STATES.index(regime)], rng)
        R1 = np.exp(x[:, :12].sum(1)) - 1
        q = float(tt["dividend yield"])
        common = {"start": start, "regime_at_launch": regime}
        rows.append({**common, "product": "S&P 500 total return", "horizon": "1 year", "term": np.nan,
                     **_stats((1 + R1) * np.exp(q) - 1)})
        for name, b in BUFFERS.items():
            cap = float(tt[f"{name} net cap"]) + FEE                    # payoff on the gross cap, then the fee
            rows.append({**common, "product": f"S&P 500 {name}", "horizon": "1 year", "term": cap - FEE,
                         **_stats(Buffer(cap, b).payoff(R1) - FEE), "prob_capped": (R1 >= cap).mean()})
        L = np.exp(np.cumsum(x, axis=1))
        for name, spec in AUTOCALLS.items():
            c = float(tt[f"{name} coupon"])
            o = spec.outcome(L[:, [int(round(12 * u)) - 1 for u in spec.times]], coupon=c)
            rows.append({**common, "product": name, "horizon": "until called, at most 2 years", "term": c,
                         **_stats(o["total_return"]), "called_share": o["called"].mean(),
                         "called_within_1y": (o["called"] & (o["life_years"] <= 1)).mean(),
                         "life_years_mean": o["life_years"].mean(),
                         "prob_loss_at_maturity": (o["final_principal"] < 1).mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- 4. validation
def validation(model: dict, h: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    R1 = np.exp(simulate(model, model["stationary"], rng)[:, :12].sum(1)) - 1
    hist = np.exp(h.log_return.rolling(12).sum().dropna().to_numpy()) - 1
    rows = [{"series": "S&P 500 price return, 1 year", "source": "model (long-run regime mix)", **_stats(R1)},
            {"series": "S&P 500 price return, 1 year",
             "source": f"history {h.month.min()} to {h.month.max()} (overlapping)", **_stats(hist)}]
    fp = pd.read_csv(RESULTS / "first_product_vintages.csv")
    t = terms.set_index("state")
    for name, b in BUFFERS.items():
        cap = float(np.array([t.loc[s, f"{name} net cap"] for s in STATES]) @ model["stationary"]) + FEE
        rows.append({"series": f"S&P 500 {name}, 1 year, net", "source": "model (long-run regime mix)",
                     **_stats(Buffer(cap, b).payoff(R1) - FEE)})
        rows.append({"series": f"S&P 500 {name}, 1 year, net", "source": "history, monthly vintages 1996-2025",
                     **_stats(fp[np.isclose(fp.buffer, b)].buffer_return_net.dropna().to_numpy())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- charts
def charts(h: pd.DataFrame, out: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shade = {"Stressed": "#F3D9B1", "Crisis": "#E8A39A"}
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    for r in h.itertuples():
        if r.regime in shade:
            ax.axvspan(r.month.start_time, r.month.end_time, color=shade[r.regime], lw=0)
    ax.plot([m.end_time for m in h.month], h.spx_close, color="#1F4E79", lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("S&P 500 (log scale)")
    ax.set_title("Regime each month, from the VIX at the start of the month: calm white, stressed tan, "
                 "crisis red", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "regimes_history.png")
    plt.close(fig)

    prods = list(dict.fromkeys(out["product"]))
    starts = STATES
    col = {"Calm": "#2E8B57", "Stressed": "#D9822B", "Crisis": "#C0392B"}
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    w = 0.8 / len(starts)
    for j, s in enumerate(starts):
        g = out[out.start.eq(s)].set_index("product").loc[prods]
        xs = np.arange(len(prods)) + (j - (len(starts) - 1) / 2) * w
        ax.vlines(xs, g.p5 * 100, g.p95 * 100, color=col[s], lw=1.2)
        ax.scatter(xs, g["median"] * 100, color=col[s], s=18, zorder=3, label=f"Launched in {s.lower()} market")
    ax.axhline(0, color="#8A94A3", lw=0.6)
    ax.set_xticks(range(len(prods)))
    ax.set_xticklabels([p.replace(" total return", "\ntotal return").replace("S&P 500 1", "1")
                        .replace("Autocall ", "Autocall\n") for p in prods], fontsize=8)
    ax.set_ylabel("Return (%): median and 5th-95th percentile")
    ax.set_title("Simulated outcomes by regime at launch (S&P 500 and buffers: 1 year; autocalls: to call or "
                 "maturity)", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS / "regimes_outcomes.png")
    plt.close(fig)


# ------------------------------------------------------------------------------- main
def main(con=None) -> None:
    pd.set_option("display.width", 220)
    con = con or connect()
    RESULTS.mkdir(exist_ok=True)
    h = history(con)
    m = fit(h)
    pools = m["pools"]
    model = pd.DataFrame({
        "state": STATES, "vix_band": ["< 15", "15-25", ">= 25"], "months": m["months"],
        "mean_monthly": [p.mean() for p in pools], "vol_monthly": [p.std() for p in pools],
        "vol_annual": [p.std() * np.sqrt(12) for p in pools], "worst_month": [p.min() for p in pools],
        "expected_duration_months": 1 / (1 - np.diag(m["P"])), "long_run_share": m["stationary"],
        **{f"to_{s}": m["P"][:, j] for j, s in enumerate(STATES)}})
    model.to_csv(RESULTS / "regimes_model.csv", index=False)
    h.to_csv(RESULTS / "regimes_history.csv", index=False)
    v = con.sql("select date, vix from canon.vol_index where vix is not null order by date desc limit 1").df()
    today = STATES[int(regime_of(v.vix.iloc[0]))]
    print(f"Regime model on {len(h)} months, {h.month.min()} to {h.month.max()}")
    print(model.round(4).to_string(index=False))
    print(f"\nToday: VIX {v.vix.iloc[0]:.1f} on {pd.Timestamp(v.date.iloc[0]):%Y-%m-%d} -> {today}")

    terms = terms_by_state()
    terms.to_csv(RESULTS / "regimes_terms.csv", index=False)
    print("\nProduct terms by regime at launch:\n" + terms.round(4).to_string(index=False))
    out = outcomes(m, terms, today)
    out.to_csv(RESULTS / "regimes_outcomes.csv", index=False)
    cols = ["start", "product", "term", "mean", "p5", "median", "p95", "prob_loss", "expected_shortfall_5pct"]
    print("\nSimulated outcomes:\n" + out[cols].round(3).to_string(index=False))
    extra = out.dropna(subset=["called_share"])[["start", "product", "called_share", "called_within_1y",
                                                 "life_years_mean", "prob_loss_at_maturity"]]
    print("\nAutocalls:\n" + extra.round(3).to_string(index=False))
    val = validation(m, h, terms)
    val.to_csv(RESULTS / "regimes_validation.csv", index=False)
    print("\nValidation (1-year returns):\n" + val[["series", "source", "mean", "p5", "median", "p95", "prob_loss"]]
          .round(3).to_string(index=False))
    charts(h, out)
    print("\n-> results/regimes_model.csv, regimes_history.csv, regimes_terms.csv, regimes_outcomes.csv, "
          "regimes_validation.csv, regimes_history.png, regimes_outcomes.png")


if __name__ == "__main__":
    main()
