#!/usr/bin/env python3
"""Check that every paper figure listed in common/figures.py exists in its assigned directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.figures import EXTRA_FIGURES, FIGURES, SENSITIVITY_FIGURES, figure_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=["all", "figures", "sensitivity"],
        default="all",
        help="Check all 25 figures, the 21 from the figures stage, or the 4 from the sensitivity stage.",
    )
    args = parser.parse_args()
    selected = {
        number: stem
        for number, stem in FIGURES.items()
        if args.group == "all" or (number in SENSITIVITY_FIGURES) == (args.group == "sensitivity")
    }
    stems = list(selected.values())
    if args.group != "sensitivity":
        stems.extend(sorted(EXTRA_FIGURES))
    missing = [str(figure_path(stem)) for stem in stems if not figure_path(stem).is_file()]
    if missing:
        sys.exit("Missing paper figures:\n  " + "\n  ".join(missing))
    print(
        f"Checked {len(selected)} paper figures and {len(stems) - len(selected)} extra supporting figures in their assigned directories."
    )


if __name__ == "__main__":
    main()
