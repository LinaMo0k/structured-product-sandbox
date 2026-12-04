# The Structured Product Sandbox

Wedbush Funds × Columbia Industry Projects, Fall 2026 · **Version 1.0, 3 December 2026** (final hand-off)

An engine that prices defined-outcome and autocallable structures off the listed option market, shows their outcome ranges across market regimes, breaks out what investors pay for them, and scores every competing fund on outcome delivered per unit of cost. The method and results are written up in the methodology paper.

Everything runs from this one folder: `pull_all.py` builds the data, `engine/run_all.py` runs every analysis step, `tests/run_tests.py` checks the results.

## Folder

| Path | What it is |
| --- | --- |
| `pull_all.py` | Downloads every dataset in the kickoff brief into `data/` and loads it into DuckDB |
| `engine/` | The analysis engine; reads data only through the canonical tables in `engine/canonical.py` (see `engine/SCHEMA.md`) |
| `engine/run_all.py` | Runs all 9 steps in order |
| `tests/` | Payoff checks and a regression check of the key results |
| `results/` | Every output table and chart (rewritten by each run) |
| `data/` | The data (not shared: OptionMetrics and CRSP are licensed through WRDS) |
| `box_spread_analysis.py` | The Oct 15 financing chart, kept for reference; `engine/financing.py` supersedes it |
| `.vscode/tasks.json` | The same commands as VS Code tasks (Terminal › Run Task) |

## Setup (once)

Python 3.10+. Tested on macOS (Apple Silicon) with a conda environment.

```bash
conda create -n structured_product python=3.11 -y
conda activate structured_product
pip install -r requirements.txt
```

Settings come from environment variables, never from the code. Put them in `~/.zshrc`:

| Variable | Needed for | Example |
| --- | --- | --- |
| `SEC_CONTACT` | N-PORT holdings: SEC EDGAR requires a contact e-mail on every request | `export SEC_CONTACT=you@your-domain.com` |
| `WRDS_USERNAME` | OptionMetrics and CRSP (or pass `--user`) | `export WRDS_USERNAME=your_login` |
| `FRED_API_KEY` | Optional; used when FRED blocks scripted downloads | free from fred.stlouisfed.org |
| `SANDBOX_DATA_DIR` | Optional; a data folder other than `./data` | `export SANDBOX_DATA_DIR=/Volumes/ext/sandbox_data` |

## 1. Get the data

```bash
python pull_all.py                  # everything: WRDS (Duo approval) + free sources, several hours the first time
python pull_all.py --skip-wrds      # free sources only: prices, VIX, rates, issuer terms, N-PORT (about 10 minutes)
```

A run can be stopped and restarted: files already on disk are skipped (prices and issuer terms are always refreshed). Use `caffeinate -i python pull_all.py` on a Mac so it does not sleep. Allow about 10 GB.

Run `--skip-wrds` weekly: it adds an issuer-terms snapshot (term history exists only from the first snapshot) and refreshes prices and rates.

## 2. Run the engine

```bash
python engine/run_all.py --tests    # all 9 steps, then the tests
```

| Step | Script | What it produces (`results/`) |
| --- | --- | --- |
| 1 | `fund_master.py` | `fund_master.csv`: one list of funds in four types (buffer / defined outcome, derivative income, autocallable, hedged equity), live and closed, with the source of each row |
| 2 | `financing.py` | Box-spread financing spread over same-period SOFR, monthly, with chart |
| 3 | `historical_caps.py` | Actual caps rebuilt from N-PORT, model caps, out-of-sample validation, fitted execution cost |
| 4 | `first_product.py` | Annual S&P 500 buffers at 10% / 15%, 1996–2025: caps, cost breakdown, outcomes by regime |
| 5 | `robustness.py` | Non-overlapping cohorts, block bootstrap, model payoff vs actual fund NAV |
| 6 | `teardown.py` | Competitive teardown: every buffer, derivative-income, hedged-equity and autocallable fund scored within peer groups; per-fund cost breakdown; survivorship check |
| 7 | `autocall.py` | Autocallable fair coupons, back-test, check of the listed autocallable ETF |
| 8 | `regimes.py` | Market regimes (VIX bands) and simulated outcome ranges for each product |
| 9 | `structures.py` | **Any structure**: fair terms, the same cost breakdown and outcome ranges by regime, for every structure in the catalogue, on the S&P 500, Nasdaq-100 and Russell 2000 |

The first run fits and caches the SVI smile in `data/derived/` (5–10 minutes); later runs take about 3–5 minutes.

### The competitive teardown (step 6)

- **Universe.** Every fund in the master list. Besides the Innovator and FT Vest term tables and the hand-picked income funds, `pull_all.py` searches CRSP's fund header for ETFs whose names mark them as buffers / defined outcome, option income, hedged equity or autocallables, including funds that have closed (`data/4_etf/crsp_fund_discovery.parquet`). Closed funds are measured on their CRSP NAV total return.
- **Buffers.** Three pillars within peer groups (index, outcome period, structure, buffer size): cap efficiency (actual cap from N-PORT / fair cap on the listed smile), delivery (NAV return vs the payoff the fund promised) and upside / downside capture. Cap efficiency now covers every four-leg buffer with N-PORT data on the S&P 500, Nasdaq-100 and Russell 2000, any outcome period.
- **Cost breakdown per fund** (`teardown_buffer_costs.csv`, chart `teardown_buffer_costs.png`), per outcome period and per year, as a share of notional: dividends forgone, financing (box over SOFR), execution give-up (how far the actual cap sits below the fair cap after financing, valued as options), and the fee. The cap shortfall splits the same way in cap points.
- **Derivative income, hedged equity, autocallables.** Return vs the reference, downside capture and Sharpe vs the reference (plus distribution yield for income funds), over the last 24 months. Hedged-equity and autocallable funds younger than that are measured over their longest window of at least 12 months (`window_months`); most autocallables launched in 2025–26 and are not scored yet.
- **No cost score** for funds whose options are not a four-leg buffer (e.g. TrueShares Structured Outcome: Treasuries plus a ladder of purchased calls, no fixed cap). They are scored on delivery and capture only.
- **Survivorship** (`teardown_survivorship.csv`): each fund's return vs its reference over its whole life, live and closed funds side by side. Each step uses the results of the steps before it. If a step fails, the run stops and says how to resume: `python engine/run_all.py --from <step>`. A single step: `python engine/run_all.py teardown`.

Shared pieces: `pricing.py` (Black-Scholes legs, cap solver), `surface.py` (SVI smile), `heston.py` (stochastic-volatility model fitted to each date's smile, closed-form prices and Monte Carlo paths), `payoffs.py` (one specification per structure: buffer, floor, accelerated, dual directional, autocall; on a price index, a decrement index or a volatility-target index), `canonical.py` (the data layer).

### Pricing any structure (step 9)

A structure is a payoff on an underlying (`engine/payoffs.py`); `engine/structures.py` prices it on any date with option data:

- One-date payoffs (buffers, floors, accelerated, dual directional, uncapped participation) are priced **exactly** as cash, the underlying and one listed call at each kink of the payoff, off that date's SVI smile. For the 10% / 15% buffers this reproduces step 4 to 0.00000 pp (checked every run).
- Path-dependent structures (autocalls, anything on a volatility-target index) are priced by **Monte Carlo under a Heston model fitted to the same smile** (6 months, 1 and 2 years).
- Every structure gets the same **cost breakdown** at launch: protection bought, upside given up, dividends or decrement forgone, financing spread over SOFR (inside the solve), fee. The identity protection + financing = upside given up + income forgone is checked every run. On a few high-rate dates (1996, 2000, 2006–07) the budget buys a floor or buffer with no cap at all; the term is then reported as uncapped and the unspent budget appears as its own line, "budget left over".
- Every structure is run through the **regime simulation** at the median terms of launches in each VIX regime.

To add a structure, add one line to `STRUCTURES` in `engine/structures.py`: a name, the index, a function that builds the product from its free parameter (cap, participation or coupon), and the fee. Outputs: `structures_latest.csv` (fair terms and costs at the latest option date), `structures_terms.csv` (every launch since 1996), `structures_regimes.csv`, `structures_checks.csv`, and two charts.

The first run of step 9 fits the Nasdaq-100 and Russell 2000 smiles and a Heston model each quarter (about 15-25 minutes); both are cached in `data/derived/`. To try it on the last few dates only: `python engine/structures.py --quick`.

## 3. Check the results

```bash
python tests/run_tests.py           # or: python -m pytest tests
```

- `tests/test_payoffs.py`: every payoff against hand-worked cases; the buffer against the pricer; teardown scoring; regime bands. No data needed.
- `tests/test_structures.py`: the exact pricer against the cap solver, the cost identity for every payoff, Heston against Black-Scholes and its own Monte Carlo, the decrement and volatility-target indices. No data needed.
- `tests/test_regression.py`: key results against `tests/baseline.json`. Numbers that depend only on option data and code (caps, cost fit, first product, bootstrap, NAV check, autocall coupons, financing) must match within tight tolerances: a weekly data refresh must not move them. Numbers that move with prices (teardown, regimes) are checked for sensible ranges only.

If a stable number moves, the code or the option data changed. Find out why first; if the change is intended, save a new baseline with `python tests/make_baseline.py`.

## Key results (baseline of 3 Dec 2026)

| Result | Value |
| --- | --- |
| Cap error on out-of-sample periods | 0.57 pp mean absolute, 171 periods (0.59 pp on all 339) |
| Execution cost (pp of cap) | 1.66 + 10.5 × rate − 8.2 × ATM vol |
| Median net cap, 10% / 15% S&P 500 buffer, 1996–2025 | 16.0% / 11.8% |
| Model payoff vs fund NAV, median gap | 0.06 pp |
| Fair coupon, 2-year S&P 500 autocall, 70% / 60% barrier | 10.2% / 7.7% |
| Financing spread, 1-year box over same-period SOFR, 1996–2025 | 43 bp |
| Buffer funds: actual cap / fair cap, median over 613 N-PORT outcome periods (173 funds) | 95% |
| Buffer funds: cost per year vs owning the index with dividends, median | 2.13% (dividends 1.15, fee 0.79, financing 0.22, cap below fair 0.03) |
| Funds in the teardown | 806 in four types: 506 buffer / defined outcome, 223 derivative income, 48 hedged equity, 29 autocallable (67 closed) |

The Week 6 update (5 Nov) reported a 0.57 pp cap error on 339 periods; the Nov 11 baseline gave 1.12 pp on 350. The difference is Innovator ZALT: this step priced its quarterly outcome periods as if they lasted a year, so its fair caps were 12–19 points too high. With ZALT the sample has 350 periods and a 1.12 pp error; without it, 339 periods and 0.57 pp. ZALT was taken out of the validation sample on 3 Dec 2026 (its quarterly periods are priced correctly in the teardown), which brings the results back to the Week 6 figures.

## Using the engine

The three uses in the kickoff brief, and where each comes from:

- **Structure designer.** Add a line to `STRUCTURES` in `engine/structures.py` (index, payoff, underlying index, what to solve for), then `python engine/run_all.py structures`. You get its fair terms on every launch date since 1996, the cost breakdown, and its outcome range in each market regime (`results/structures_*.csv`, `structures_costs.png`, `structures_outcomes.png`).
- **Teardown dashboard.** `results/teardown_*.csv` and the three `teardown_*.png` charts: every fund with its peer group, pillar scores, rank, cost breakdown and life-long return vs its index. Filter by `peer_group` to compare like with like.
- **Advisor one-pager.** One fund's row in `teardown_buffer_funds.csv` (or `teardown_income.csv`, `teardown_other_funds.csv`) has what a one-pager needs: what it is, its cap efficiency and cost per year, how closely it delivered its promised payoff, its capture of the index and its rank among peers.

## Data coverage and limits

- **Option data ends 29 Aug 2025** (OptionMetrics on WRDS). Everything priced from options (caps, fair coupons, the first product) is as of that date or earlier. Prices, VIX, rates and issuer terms run to the latest pull.
- Issuer term sheets cover Innovator and FT Vest. Other issuers' funds, hedged equity and closed funds come from CRSP's fund header (found by name, `DISCOVERY_PATTERNS` in `pull_all.py`); their terms come from N-PORT, so their caps start in 2019 and lag a quarter. CRSP's fund data is updated quarterly, so funds launched in the last few months may be missing.
- N-PORT holdings start in 2019, so actual caps before then are not rebuilt.
- The financing spread uses realized SOFR over each box's life as a proxy for a maturity-matched SOFR OIS rate; a Bloomberg OIS curve plugs in through the optional `ois_curve` table.
- Licensing: OptionMetrics and CRSP data must not be redistributed. Share the code, not `data/` or `results/`: several result files hold values taken directly from OptionMetrics and CRSP (daily index levels, rates and implied volatilities, fund NAV figures). Whoever runs the engine with their own WRDS login rebuilds both.
- The U.S. Treasury changed its download address in early December 2026, so `pull_all.py` logs 404 errors for the Treasury par-yield and bill files and keeps the copies it has. Nothing in the engine uses them (it uses the Fed's zero curve); update the URL in `treasury_block` when needed.
- Funds whose options are not a four-leg buffer (TrueShares Structured Outcome, floors, accelerated, dual directional) have no cap-efficiency or cost score; bond, crypto and sector option-income funds are measured but not scored, having no fair single reference. Funds younger than 24 months are not scored (hedged equity and autocallables: 12 months).

## Another data source

The engine reads only the canonical tables. To run on Bloomberg exports or an in-house feed, add a feed to `FEEDS` in `engine/canonical.py`: one SQL query per table returning the columns in `engine/SCHEMA.md`. Nothing else changes.

## Querying the data directly

```python
import duckdb
con = duckdb.connect("data/sandbox.duckdb", read_only=True)
con.sql("show all tables").show()
```

Schemas follow the kickoff brief: `s1_options_iv`, `s2_total_return`, `s3_risk_free`, `s4_etf`, `s5_financing`, `extra`. `data/inventory.csv` lists every dataset's coverage.
