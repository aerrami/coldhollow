"""Write the calculator town lists from Phase 2c cash-flow + tax tables.

Both copies stay identical:
  data/clean/vt_towns_for_calculator.json
  web/calculator/towns.json
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coldhollow.calculator import calculator_town_records, write_calculator_towns


def main() -> None:
    records = calculator_town_records()
    paths = write_calculator_towns(records)
    names = {r["town"] for r in records}
    print(f"{len(records)} towns")
    print("Hancock included" if "Hancock" in names else "ERROR: Hancock missing")
    for path in paths:
        print(f"wrote {path.relative_to(ROOT)}")
    if "Hancock" not in names:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
