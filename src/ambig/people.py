"""Anonymize raters and labelers as R1, R2, ...

The mapping (normalized name -> R-id) lives in a gitignored file,
data/private/people_map.csv, and is STABLE: existing people keep their id, and
new people get the next free number. The same person gets the same id as a
rater and as a type labeler. Every output, table, figure and the notebook
uses only the R-ids.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, seq


def map_path(synthetic: bool) -> Path:
    return (config.SYNTH / "people_map.csv") if synthetic else config.PEOPLE_MAP


def load_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str)
    return dict(zip(df.normalized_name, df.anon_id))


def assign(names: list[str], path: Path) -> dict[str, str]:
    """Return {original name: R-id}, adding new people (in the order given) to the map file."""
    m = load_map(path)
    nxt = 1 + max([int(v[1:]) for v in m.values()] or [0])
    changed = False
    for n in names:
        k = seq.normalize_name(n)
        if k not in m:
            m[k] = f"R{nxt}"
            nxt += 1
            changed = True
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"normalized_name": list(m), "anon_id": list(m.values())}).to_csv(path, index=False)
    return {n: m[seq.normalize_name(n)] for n in names}
