"""Ambiguity-type labels: parse labeling-tool output, agreement, adjudication.

Workflow
--------
1. The first author labels all 210 items (mode "all"); a second person labels
   the fixed random subset of 50 (mode "subset"; ids in data/types/subset50_ids.txt).
2. ``merge_types.py`` reports Cohen's kappa on the overlap and writes
   ``disagreements_to_adjudicate.csv``.
3. The first author fills ``adjudicated.csv`` (columns item_id, final_type);
   final type = adjudicated type if present, otherwise the first author's label.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import checksum, config, guard

HEADER = "AMBIG-TYPES v1"


@dataclass
class TypeSubmission:
    source: str
    labeler: str
    mode: str
    labels: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)
    checksum_ok: bool | None = None
    synthetic: bool = False
    problems: list = field(default_factory=list)


def _parse_block(text: str, source: str) -> TypeSubmission:
    b = checksum.parse_block(text)
    f = b.fields
    s = TypeSubmission(source=source, labeler=f.get("labeler", "?"), mode=f.get("mode", "?"),
                       checksum_ok=b.checksum_ok, problems=list(b.problems))
    if not b.checksum_ok:
        s.problems.append(f"checksum failed ({b.checksum_note})")
    for tok in filter(None, f.get("labels", "").split(",")):
        iid, _, lab = tok.partition(":")
        s.labels[iid] = lab
    if f.get("notes_b64"):
        s.notes = json.loads(base64.b64decode(f["notes_b64"]).decode("utf-8"))
    return s


def read_raw_dir(raw_dir: Path) -> list[TypeSubmission]:
    subs = []
    for p in sorted(Path(raw_dir).glob("*")):
        text = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        if p.suffix.lower() == ".txt":
            for k, bt in enumerate(checksum.find_blocks(text, HEADER)):
                s = _parse_block(bt, f"{p.name}#{k + 1}")
                s.synthetic = guard.text_is_synthetic(text)
                subs.append(s)
        elif p.suffix.lower() == ".csv":
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            s = TypeSubmission(source=p.name, labeler=df.labeler.iloc[0], mode=df["mode"].iloc[0],
                               labels=dict(zip(df.item_id, df["type"])),
                               notes={i: n for i, n in zip(df.item_id, df.get("note", [""] * len(df))) if n},
                               synthetic=guard.text_is_synthetic(text))
            subs.append(s)
    return subs


def check(s: TypeSubmission, expected_ids: list[str]) -> None:
    bad = {k: v for k, v in s.labels.items() if v not in config.TYPE_LABELS}
    if bad:
        s.problems.append(f"invalid labels: {list(bad.items())[:5]}")
    missing = sorted(set(expected_ids) - set(s.labels))
    extra = sorted(set(s.labels) - set(expected_ids))
    if missing:
        s.problems.append(f"{len(missing)} items missing")
    if extra:
        s.problems.append(f"unexpected ids: {extra[:5]}")


def agreement(a: dict, b: dict) -> dict:
    ids = sorted(set(a) & set(b))
    la, lb = [a[i] for i in ids], [b[i] for i in ids]
    return {"n": len(ids),
            "cohen_kappa": float(cohen_kappa_score(la, lb, labels=config.TYPE_LABELS)) if ids else None,
            "percent_agreement": float(sum(x == y for x, y in zip(la, lb)) / len(ids)) if ids else None,
            "confusion": pd.crosstab(pd.Series(la, name="labeler_A"), pd.Series(lb, name="labeler_B"))}


def _ambient_set(cat: str) -> set[str]:
    out = set()
    for c in str(cat).split(","):
        c = c.strip()
        out.add("other" if c == "figurative" else c)
    return out


def compare_with_ambient(final: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Our final type vs. AmbiEnt's category on the items that have one (match = ours in their set)."""
    m = final.merge(sample[["item_id", "ambient_category"]], on="item_id")
    m = m[m.ambient_category.notna()].copy()
    m["match"] = [t in _ambient_set(c) for t, c in zip(m.type, m.ambient_category)]
    return m


def final_types(full: TypeSubmission, adjudicated_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame({"item_id": list(full.labels), "type": list(full.labels.values())})
    df["source"] = "labeler_A"
    if adjudicated_csv.exists():
        adj = pd.read_csv(adjudicated_csv, dtype=str, keep_default_na=False)
        adj = adj[adj.final_type.str.strip() != ""]
        bad = set(adj.final_type) - set(config.TYPE_LABELS)
        if bad:
            raise ValueError(f"adjudicated.csv has invalid types: {bad}")
        mp = dict(zip(adj.item_id, adj.final_type))
        hit = df.item_id.isin(mp)
        df.loc[hit, "type"] = df.loc[hit, "item_id"].map(mp)
        df.loc[hit, "source"] = "adjudicated"
    return df.sort_values("item_id").reset_index(drop=True)
