"""Print a few invariants from the bundled IEEE 123-bus network data."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tcl_safe_adapt.grid.ieee123 import load_ieee123


def main() -> None:
    data = load_ieee123()
    print(f"slack_bus: {data['slack_bus']}")
    print(f"incidence shape: {data['incidence'].shape}")
    print(f"number of fed buses: {len(data['fed_buses'])}")
    print(f"base MVA: {data['base_mva']}")


if __name__ == "__main__":
    main()