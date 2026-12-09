"""Run every Phase-5 analysis and write tables, figures and KEY_NUMBERS.md.

    python scripts/run_analysis.py --mode synthetic   # results/_synthetic/  (watermarked; never report)
    python scripts/run_analysis.py --mode final       # results/             (refuses synthetic inputs)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import analysis  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "final"], required=True)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="reuse cached results if inputs are unchanged (redraw only)")
    a = ap.parse_args()
    analysis.run_all(a.mode, make_figures=not a.no_figures, reuse_cache=a.reuse)
