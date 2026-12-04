"""
One master list of funds: every ticker that appears in any fund dataset (issuer term tables,
prices, CRSP NAV, N-PORT), classified into the three fund types and flagged for which data
we hold. Output: results/fund_master.csv

Fund types (sponsor guidance, Oct 2026: all three, buffers and derivative income first):
  1. Buffer / defined outcome   (priority 1)
  2. Derivative income          (priority 1)
  3. Autocallable               (priority 2)
  4. Hedged equity              (priority 2)

Sources: issuer term tables (Innovator, FT Vest), the hand list below, and (step 3, Dec 2026) every
ETF that pull_all found in CRSP's fund header by name (data/4_etf/crsp_fund_discovery.parquet):
other issuers (AllianzIM, iShares, PGIM, Calamos, TrueShares ...), hedged equity, and funds that
have CLOSED, so the teardown is not limited to survivors. Columns `status` (Live / Closed),
`inception`, `close_date` and `source` say where each row comes from.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.canonical import DEFAULT_DATA, ROOT, connect  # noqa: E402

RESULTS = ROOT / "results"

# Derivative-income and autocallable funds: issuer, strategy, underlying
OTHER_FUNDS = {
    "JEPI": ("JPMorgan", "Derivative income", "Equity-linked notes (covered calls)", "S&P 500"),
    "JEPQ": ("JPMorgan", "Derivative income", "Equity-linked notes (covered calls)", "Nasdaq-100"),
    "QYLD": ("Global X", "Derivative income", "Covered call (ATM, monthly)", "Nasdaq-100"),
    "XYLD": ("Global X", "Derivative income", "Covered call (ATM, monthly)", "S&P 500"),
    "RYLD": ("Global X", "Derivative income", "Covered call (ATM, monthly)", "Russell 2000"),
    "SPYI": ("NEOS", "Derivative income", "Call spread overlay", "S&P 500"),
    "QQQI": ("NEOS", "Derivative income", "Call spread overlay", "Nasdaq-100"),
    "IWMI": ("NEOS", "Derivative income", "Call spread overlay", "Russell 2000"),
    "GPIX": ("Goldman Sachs", "Derivative income", "Dynamic covered call", "S&P 500"),
    "GPIQ": ("Goldman Sachs", "Derivative income", "Dynamic covered call", "Nasdaq-100"),
    "DIVO": ("Amplify", "Derivative income", "Tactical covered call on dividend stocks", "Large-cap dividend stocks"),
    "ISPY": ("ProShares", "Derivative income", "Daily covered call", "S&P 500"),
    "QDTE": ("Roundhill", "Derivative income", "0DTE covered call", "Nasdaq-100"),
    "XDTE": ("Roundhill", "Derivative income", "0DTE covered call", "S&P 500"),
    "RDTE": ("Roundhill", "Derivative income", "0DTE covered call", "Russell 2000"),
    "SVOL": ("Simplify", "Derivative income", "Short VIX futures with tail hedge", "VIX futures"),
    "BALI": ("iShares", "Derivative income", "Covered call on active large-cap", "US large cap"),
    "QQQY": ("Defiance", "Derivative income", "0DTE put writing", "Nasdaq-100"),
    "IWMY": ("Defiance", "Derivative income", "0DTE put writing", "Russell 2000"),
    "TSLY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "TSLA"),
    "NVDY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "NVDA"),
    "CONY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "COIN"),
    "MSTY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "MSTR"),
    "APLY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "AAPL"),
    "AMZY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "AMZN"),
    "GOOY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "GOOGL"),
    "FBY": ("YieldMax", "Derivative income", "Synthetic covered call (single stock)", "META"),
    "YMAX": ("YieldMax", "Derivative income", "Fund of single-stock option income ETFs", "Basket of YieldMax ETFs"),
    "ULTY": ("YieldMax", "Derivative income", "Option income on a stock basket", "US equity basket"),
    "CAIE": ("Calamos", "Autocallable", "Laddered autocallable notes (synthetic)", "Autocall index"),
}

REF_NAMES = {"SPY": "S&P 500", "SPX": "S&P 500", "QQQ": "Nasdaq-100", "IWM": "Russell 2000",
             "EFA": "MSCI EAFE", "EEM": "MSCI EM", "TLT": "20+Y Treasuries", "GLD": "Gold",
             "RSP": "S&P 500 Equal Weight", "CBTX": "Bitcoin"}


def innovator_strategy(name: str) -> tuple[str, float | None]:
    """Sub-strategy and buffer size (%) from an Innovator fund name."""
    n = name.replace("™", "").replace("®", "")
    if "Defined Protection" in n:
        return "Defined protection (100% buffer)", 100.0
    if "Wealth Shield" in n:
        return "Buffer (quarterly)", 20.0
    if "Barrier" in n:
        return "Premium income with barrier", None
    if "Premium Income" in n:
        m = re.search(r"(\d+) Buffer", n)
        return "Premium income with buffer", float(m.group(1)) if m else None
    if "Dual Directional" in n:
        m = re.search(r"(\d+) Buffer", n)
        return "Dual directional buffer", float(m.group(1)) if m else None
    if "5 to 15 Buffer" in n:
        return "Buffer (-5% to -15%)", 10.0
    if "Floor" in n:
        m = re.search(r"(\d+) Floor", n)
        return "Floor", -float(m.group(1)) if m else None
    if "Accelerated" in n and "Buffer" not in n:
        return "Accelerated upside (no buffer)", 0.0
    if "Accelerated" in n:
        m = re.search(r"(\d+) Buffer", n)
        return "Accelerated with buffer", float(m.group(1)) if m else None
    if "Ultra Buffer" in n:
        return "Ultra buffer (-5% to -35%)", 30.0
    if "Power Buffer" in n:
        return "Buffer", 15.0
    m = re.search(r"(\d+) Buffer", n)
    if m:
        return "Buffer", float(m.group(1))
    if "Buffer" in n:
        return "Buffer", 9.0
    return "Other defined outcome", None


def period_label(start, end) -> str:
    if pd.isna(start) or pd.isna(end):
        return ""
    months = round((pd.Timestamp(end) - pd.Timestamp(start)).days / 30.44)
    return {3: "Quarterly", 6: "6-month", 12: "Annual", 24: "2-year"}.get(months, f"{months}-month")


# ------------------------------------------------------------------ CRSP-discovered funds
DISCOVERY = Path(DEFAULT_DATA) / "4_etf" / "crsp_fund_discovery.parquet"
FUND_TYPE = {"defined_outcome": "Buffer / defined outcome", "derivative_income": "Derivative income",
             "hedged_equity": "Hedged equity", "autocallable": "Autocallable"}
ISSUERS = [("ft vest", "First Trust (FT Vest)"), ("first trust", "First Trust (FT Vest)"), ("innovator", "Innovator"),
           ("allianzim", "AllianzIM"), ("allianz", "AllianzIM"), ("ishares", "iShares"), ("blackrock", "iShares"),
           ("pgim", "PGIM"), ("calamos", "Calamos"), ("trueshares", "TrueShares"), ("jpmorgan", "JPMorgan"),
           ("j.p. morgan", "JPMorgan"), ("global x", "Global X"), ("neos", "NEOS"), ("goldman", "Goldman Sachs"),
           ("amplify", "Amplify"), ("yieldmax", "YieldMax"), ("roundhill", "Roundhill"), ("defiance", "Defiance"),
           ("simplify", "Simplify"), ("proshares", "ProShares"), ("nationwide", "Nationwide"), ("pacer", "Pacer"),
           ("swan", "Swan"), ("invesco", "Invesco"), ("cboe vest", "Cboe Vest"), ("parametric", "Parametric"),
           ("hartford", "Hartford"), ("neuberger", "Neuberger Berman"), ("franklin", "Franklin Templeton"),
           ("fidelity", "Fidelity"), ("schwab", "Schwab"), ("nuveen", "Nuveen"), ("kurv", "Kurv"), ("rex", "REX"),
           ("bitwise", "Bitwise"), ("main", "Main"), ("overlay shares", "Overlay Shares"), ("columbia", "Columbia"),
           ("eaton vance", "Eaton Vance"), ("vanguard", "Vanguard"), ("aptus", "Aptus"), ("westwood", "Westwood"),
           ("john hancock", "John Hancock"), ("t. rowe", "T. Rowe Price"), ("state street", "State Street"),
           ("spdr", "State Street"), ("wisdomtree", "WisdomTree"), ("dimensional", "Dimensional"),
           ("morgan stanley", "Morgan Stanley"), ("capital group", "Capital Group"), ("putnam", "Putnam")]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def _issuer(name: str, mgmt: str) -> str:
    n = f"{name} {mgmt}".lower()
    for key, label in ISSUERS:
        if re.search(rf"\b{re.escape(key)}\b", n):
            return label
    short = str(name).split(":", 1)[-1].strip()       # CRSP names start with the trust: "Trust: Fund"
    return short.split()[0] if short else "Unknown"


def _reference(name: str) -> tuple[str, str | None]:
    n = str(name).lower()
    if re.search(r"s&p ?500|\bspy\b|s&p 500", n):
        return "S&P 500", "SPY"
    if re.search(r"nasdaq|\bqqq\b|growth.?100", n):
        return "Nasdaq-100", "QQQ"
    if re.search(r"russell 2000|\biwm\b|small.?cap", n):
        return "Russell 2000", "IWM"
    if re.search(r"large.?cap|u\.?s\.? equity", n):   # AllianzIM / iShares "U.S. Large Cap" = S&P 500
        return "S&P 500", "SPY"
    return "Other", None


# option-income funds: the underlying named before "Option Income", "WeeklyPay" ... (YieldMax, Roundhill,
# Bitwise, GraniteShares, Kurv ...); words that look like tickers but are not
STOCK_BEFORE = re.compile(r"\b([A-Z]{2,5})\b(?=\s+(?:Option|WeeklyPay|Covered|Performance|0DTE|Weekly|Target|"
                          r"Premium|Enhanced|Yield|Income))")
NOT_TICKERS = {"ETF", "US", "USA", "AI", "FT", "REX", "NEOS", "SPDR", "USD", "DTE", "TR", "FANG", "ARK", "II",
               "III", "IV", "ESG", "EM", "MLP", "REIT", "BDC", "QQQ", "SPY", "IWM", "TLT", "DIA", "JP", "RTY", "SRH"}


def income_reference(name: str) -> str:
    """Single-stock ticker, or a peer label: Crypto, Bond, Sector, S&P 500 / Nasdaq-100 / Russell 2000, Other."""
    short = str(name).split(":", 1)[-1]
    n = short.lower()
    if re.search(r"bitcoin|ether|crypto|solana|btc\b|xrp|blockchain", n):
        return "Crypto"
    if re.search(r"treasury|bond|maturity|aggregate|\btlt\b|fixed income|municipal|credit|mortgage|t-bill|duration", n):
        return "Bond"
    if " short " in f" {n} ":
        return "Short single stock"
    t = [x for x in STOCK_BEFORE.findall(short) if x not in NOT_TICKERS]
    if t:
        return t[0]
    ref, _ = _reference(short)
    if ref != "Other":
        return ref
    if re.search(r"sector|technology|health ?care|energy|financial|utilities|consumer|industrial|real estate|"
                 r"semiconductor|gold|silver|miners|oil|commodit", n):
        return "Sector"
    return "Other"


def classify_discovered(r) -> dict:
    """One master-list row from a CRSP fund-header row (name-based; kept simple and auditable)."""
    name = str(r.fund_name)
    n = name.lower()
    nb = re.sub(r"s&p ?500|nasdaq.?100|russell ?\d+|msci \w+|20\+", " ", n)   # index numbers are not buffers
    ftype = FUND_TYPE[r.category]
    ref, ref_t = _reference(name)
    row = {"ticker": r.ticker, "fund_type": ftype,
           "priority": 1 if ftype in ("Buffer / defined outcome", "Derivative income") else 2,
           "issuer": _issuer(name, getattr(r, "mgmt_name", "") or ""), "reference_asset": ref,
           "fund_name": name}
    if ftype == "Buffer / defined outcome":
        row["reference_ticker"] = ref_t
        row["outcome_period"] = ("Quarterly" if "quarter" in n else "6-month" if re.search(r"6.?month|six.?month", n)
                                 else "2-year" if re.search(r"2.?year|two.?year", n) else "Annual")
        row["series_month"] = next((m[:3].upper() for m in MONTHS if re.search(rf"\b{m[:3]}", n)), None)
        m = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*buffer|buffer\s*(\d+(?:\.\d+)?)", nb)
        if "floor" in n:
            f = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*floor", nb)
            row["sub_strategy"], row["buffer_pct"] = "Floor", -float(f.group(1)) if f else None
        elif "accelerated" in n:
            row["sub_strategy"] = "Accelerated with buffer" if "buffer" in n else "Accelerated upside (no buffer)"
            row["buffer_pct"] = float(m.group(1) or m.group(2)) if m else (0.0 if "buffer" not in n else None)
        elif re.search(r"max buffer|100%? buffer|defined protection|full protection", n):
            row["sub_strategy"], row["buffer_pct"] = "Max Buffer", 100.0
        elif "buffer" in n:
            row["sub_strategy"], row["buffer_pct"] = "Buffer", float(m.group(1) or m.group(2)) if m else None
        else:
            row["sub_strategy"] = "Other defined outcome"
    else:
        row["sub_strategy"] = {"Derivative income": "Option income", "Hedged equity": "Hedged equity",
                               "Autocallable": "Autocallable"}[ftype]
        if ftype == "Derivative income":
            row["reference_asset"] = income_reference(name)
    return row


def discovered_funds() -> pd.DataFrame:
    if not DISCOVERY.exists():
        return pd.DataFrame()
    d = pd.read_parquet(DISCOVERY)
    d["ticker"] = d.ticker.astype(str).str.upper().str.strip()
    # "MSCI ... Hedged Equity" index funds hedge currency, not equity risk
    d = d[~(d.category.eq("hedged_equity") & d.fund_name.str.contains(
        r"msci|currency|international|japan|korea|kingdom|europe|eurozone|germany|spain|emerging|eafe|india|yield",
        case=False))]
    for c in ("first_offer_dt", "end_dt"):
        d[c] = pd.to_datetime(d[c], errors="coerce") if c in d else pd.NaT
    # CRSP's dead flag; end_dt is only the last CRSP update for live funds, so it is used only
    # when the flag is missing
    if "dead_flag" in d:
        dead = d.dead_flag.eq("Y")
    else:
        dead = d.end_dt < d.end_dt.max() - pd.Timedelta(days=60)
    d["status"] = dead.map({True: "Closed", False: "Live"})
    # one row per ticker: a live fund wins over a closed one that used the same ticker before
    return d.sort_values(["status", "first_offer_dt"], ascending=[False, False]).drop_duplicates("ticker")


def build(con) -> pd.DataFrame:
    terms = con.sql("""select * from canon.fund_terms
                       where snapshot = (select max(snapshot) from canon.fund_terms)""").df()
    rows = []
    for _, r in terms.iterrows():
        if r["issuer"] == "Innovator":
            sub, buf = innovator_strategy(str(r["name"]))
        else:
            sub = str(r["name"])
            bs, be = r.get("buffer_start"), r.get("buffer_end")
            buf = round(abs(float(be) - float(bs)) * 100, 1) if pd.notna(bs) and pd.notna(be) else None
            if "Digital" in sub:
                sub = "Buffer with digital return"
        rows.append({
            "ticker": r["ticker"], "fund_type": "Buffer / defined outcome", "priority": 1,
            "issuer": "First Trust (FT Vest)" if r["issuer"].startswith("First Trust") else r["issuer"],
            "sub_strategy": sub, "reference_asset": REF_NAMES.get(str(r["ref_asset"]), r["ref_asset"]),
            "reference_ticker": r["ref_asset"], "outcome_period": period_label(r["outcome_start"], r["outcome_end"]),
            "series_month": r["series"], "buffer_pct": buf,
            "current_outcome_start": r["outcome_start"], "current_outcome_end": r["outcome_end"],
            "current_starting_cap_net": r["starting_cap_net"],
        })
    for t, (issuer, ftype, sub, ref) in OTHER_FUNDS.items():
        rows.append({"ticker": t, "fund_type": ftype, "priority": 1 if ftype == "Derivative income" else 2,
                     "issuer": issuer, "sub_strategy": sub, "reference_asset": ref})
    m = pd.DataFrame(rows).drop_duplicates("ticker")
    m["source"] = ["Issuer term table" if t == "Buffer / defined outcome" else "Hand list" for t in m.fund_type]

    # CRSP discovery: status / dates for funds already listed, new rows for the rest
    disc = discovered_funds()
    if len(disc):
        info = disc.set_index("ticker")
        m["status"] = m.ticker.map(info.status).fillna("Live")
        m["inception"] = m.ticker.map(info.first_offer_dt)
        m["close_date"] = m.ticker.map(info.end_dt.where(info.status.eq("Closed")))
        new = disc[~disc.ticker.isin(m.ticker)]
        add = pd.DataFrame([classify_discovered(r) for r in new.itertuples()])
        if len(add):
            add["source"] = "CRSP discovery"
            add["status"] = add.ticker.map(info.status)
            add["inception"] = add.ticker.map(info.first_offer_dt)
            add["close_date"] = add.ticker.map(info.end_dt.where(info.status.eq("Closed")))
            m = pd.concat([m, add], ignore_index=True)
    else:
        m["status"] = "Live"

    # data availability, from every fund dataset
    px = con.sql("select ticker, min(date) price_start, max(date) price_end, count(*) price_days "
                 "from canon.fund_price group by 1").df()
    nav = con.sql("select ticker, min(date) nav_start, max(date) nav_end from canon.fund_nav group by 1").df()
    npt = con.sql("select ticker, count(distinct report_date) nport_reports, min(report_date) nport_start "
                  "from canon.fund_option_legs group by 1").df()
    m = m.merge(px, on="ticker", how="left").merge(nav, on="ticker", how="left").merge(npt, on="ticker", how="left")

    # tickers seen in a dataset but not classified (should be none; listed so nothing is silently dropped)
    seen = set(px.ticker) | set(nav.ticker) | set(npt.ticker)
    extra = sorted(seen - set(m.ticker))
    if extra:
        m = pd.concat([m, pd.DataFrame({"ticker": extra, "fund_type": "Unclassified", "priority": 3})])

    m["has_terms"] = m["source"].eq("Issuer term table")
    m["has_price"] = m["price_start"].notna()
    m["has_nav"] = m["nav_start"].notna()
    m["has_nport"] = m["nport_reports"].fillna(0) > 0
    m["first_product_comparable"] = (
        m["fund_type"].eq("Buffer / defined outcome") & m["reference_ticker"].isin(["SPY", "SPX"])
        & m["outcome_period"].eq("Annual") & m["sub_strategy"].isin(["Buffer", "Moderate Buffer"])
        & m["buffer_pct"].between(9, 15.5))
    order = {"Buffer / defined outcome": 0, "Derivative income": 1, "Autocallable": 2, "Hedged equity": 3,
             "Unclassified": 4}
    m = m.sort_values(["fund_type", "issuer", "reference_asset", "ticker"],
                      key=lambda s: s.map(order) if s.name == "fund_type" else s.astype(str))
    return m.reset_index(drop=True)


def summary(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby("fund_type", sort=False).agg(
        funds=("ticker", "size"), with_terms=("has_terms", "sum"), with_price=("has_price", "sum"),
        with_nav=("has_nav", "sum"), with_nport=("has_nport", "sum"),
        closed=("status", lambda s: int(s.eq("Closed").sum())))
    g.loc["Total"] = g.sum()
    return g


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    m = build(connect())
    m.to_csv(RESULTS / "fund_master.csv", index=False)
    print(summary(m).to_string())
    print("\nBy issuer (buffers):")
    print(m[m.fund_type.eq("Buffer / defined outcome")].groupby(["issuer", "sub_strategy"]).size().to_string())
    print("\nFirst-product comparables (annual S&P 500 buffers, 9-15%):")
    print(m[m.first_product_comparable][["ticker", "issuer", "series_month", "buffer_pct",
                                          "current_starting_cap_net"]].to_string(index=False))
    print(f"\n-> {RESULTS / 'fund_master.csv'}")
