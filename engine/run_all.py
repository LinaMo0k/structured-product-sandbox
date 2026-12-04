#!/usr/bin/env python3
"""
Run every analysis step in order on whatever feed engine.canonical points to.

    python engine/run_all.py                    # all 9 steps; outputs go to results/
    python engine/run_all.py --tests            # all 9 steps, then the test suite
    python engine/run_all.py teardown regimes   # only the steps named
    python engine/run_all.py --from autocall    # from one step to the end

1. fund_master       one master list of funds (four fund types, live and closed)
2. financing         equity financing spread over SOFR
3. historical_caps   actual caps from N-PORT, model caps, validation, monthly cap history
4. first_product     annual S&P 500 buffers at 10% / 15%: terms, cost decomposition, outcomes
5. robustness        non-overlapping cohorts, block bootstrap, check against actual fund NAVs
6. teardown          competitive teardown: every fund type, per-fund cost breakdown, survivorship
7. autocall          autocallable fair coupons, back-test, check of the listed autocall ETF
8. regimes           market regimes and simulated outcome ranges
9. structures        any structure: fair terms, cost breakdown and outcome ranges on SPX / NDX / RUT

Each step reads the results of the steps before it, so the order matters. The run stops at the
first step that fails. Data folder: data/ next to this repo, or SANDBOX_DATA_DIR.

The SVI smile is fitted on first use and cached in data/derived/ (about 5-10 minutes the first
time on a laptop; `python engine/surface.py` pre-fits it on its own). Step 9 also fits the Nasdaq-100 and
Russell 2000 smiles and a Heston model per quarter on its first run (about 15-25 minutes), then caches them.
"""
import argparse
import runpy
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEPS = ["fund_master", "financing", "historical_caps", "first_product", "robustness",
         "teardown", "autocall", "regimes", "structures"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the Structured Product Sandbox engine.")
    ap.add_argument("steps", nargs="*", help=f"steps to run (default: all): {', '.join(STEPS)}")
    ap.add_argument("--from", dest="start", choices=STEPS, help="run from this step to the end")
    ap.add_argument("--tests", action="store_true", help="run the test suite after the steps")
    a = ap.parse_args(argv)
    unknown = [s for s in a.steps if s not in STEPS]
    if unknown:
        ap.error(f"unknown step(s): {', '.join(unknown)}; choose from {', '.join(STEPS)}")
    steps = a.steps or (STEPS[STEPS.index(a.start):] if a.start else STEPS)

    sys.path.insert(0, str(ROOT))
    from engine.canonical import DEFAULT_DATA
    data = Path(DEFAULT_DATA)
    if not (data / "4_etf").is_dir() or not (data / "1_options_iv").is_dir():
        print(f"No data found at {data}.\nRun `python pull_all.py` first, or point SANDBOX_DATA_DIR at the data "
              f"folder (it holds 1_options_iv/ ... 5_financing/).", flush=True)
        return 1
    print(f"Data: {data}", flush=True)

    t0 = time.time()
    for i, s in enumerate(steps, 1):
        t = time.time()
        print(f"\n===== [{i}/{len(steps)}] {s} =====", flush=True)
        argv_saved = sys.argv
        sys.argv = [str(HERE / f"{s}.py")]          # steps never see run_all's own arguments
        try:
            runpy.run_path(str(HERE / f"{s}.py"), run_name="__main__")
        except SystemExit as e:                    # a step may call sys.exit(0)
            if e.code not in (None, 0):
                print(f"\nStep '{s}' failed (exit {e.code}). Fix it, then resume with: "
                      f"python engine/run_all.py --from {s}", flush=True)
                return 1
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"\nStep '{s}' failed. Fix it, then resume with: python engine/run_all.py --from {s}", flush=True)
            return 1
        finally:
            sys.argv = argv_saved
        print(f"({time.time() - t:.0f}s)", flush=True)
    print(f"\nAll {len(steps)} step(s) done in {time.time() - t0:.0f}s. Outputs in results/.", flush=True)

    if a.tests:
        print("\n===== tests =====", flush=True)
        return subprocess.call([sys.executable, str(ROOT / "tests" / "run_tests.py")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
