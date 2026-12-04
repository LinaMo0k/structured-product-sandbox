#!/usr/bin/env python3
"""
Save the current key results as the regression baseline (tests/baseline.json).

Run this only after a change you intend (new code, new option data), never to make a failing
test pass without knowing why. Commit or keep the old baseline.json until the change is checked.
"""
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from key_results import live, stable  # noqa: E402

if __name__ == "__main__":
    out = {"saved": date.today().isoformat(), "stable": stable(), "live": live()}
    (HERE / "baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\n-> {HERE / 'baseline.json'}")
