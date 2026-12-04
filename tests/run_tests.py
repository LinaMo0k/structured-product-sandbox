#!/usr/bin/env python3
"""
Run every test in tests/ without needing pytest:   python tests/run_tests.py
(pytest also works:  python -m pytest tests)
"""
import importlib.util
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    passed = failed = skipped = 0
    for f in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            try:
                getattr(mod, name)()
                passed += 1
                print(f"  ok    {f.stem}.{name}")
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "Skip":
                    skipped += 1
                    print(f"  skip  {f.stem}.{name}: {e}")
                    continue
                failed += 1
                print(f"  FAIL  {f.stem}.{name}")
                traceback.print_exc(limit=1)
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
