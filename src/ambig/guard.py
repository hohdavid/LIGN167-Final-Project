"""Keep synthetic data out of final results.

Synthetic files (made by scripts/make_synthetic.py) live under data/synthetic/,
contain a line that is exactly ``SYNTHETIC``, and use rater/model names
starting with ``SYNTH-``. Any of these trips the guard in final mode.
"""
from __future__ import annotations

from pathlib import Path

from . import config

MARK = "SYNTHETIC"
NAME_PREFIX = "SYNTH-"


class SyntheticDataError(RuntimeError):
    pass


def is_under_synthetic(path: Path) -> bool:
    try:
        Path(path).resolve().relative_to(config.SYNTH.resolve())
        return True
    except ValueError:
        return False


def text_is_synthetic(text: str) -> bool:
    return any(line.strip() == MARK for line in text.splitlines()) or NAME_PREFIX in text


def check_final_inputs(paths, names=()) -> None:
    """Raise if any input path or name looks synthetic. Call before every 'final' computation."""
    bad = []
    for p in paths:
        p = Path(p)
        if is_under_synthetic(p):
            bad.append(f"{p} is under data/synthetic/")
        elif p.is_file() and p.suffix in {".txt", ".csv", ".json"} and text_is_synthetic(p.read_text(encoding="utf-8", errors="ignore")):
            bad.append(f"{p} contains a SYNTHETIC marker")
    bad += [f"name {n!r} is synthetic" for n in names if str(n).startswith(NAME_PREFIX)]
    if bad:
        raise SyntheticDataError("Refusing to run in FINAL mode on synthetic data:\n  " + "\n  ".join(bad))
