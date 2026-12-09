"""Merge ambiguity-type labels, report agreement, list disagreements to adjudicate.

    python scripts/merge_types.py               # data/types/raw/ -> data/types/
    python scripts/merge_types.py --synthetic   # data/synthetic/types/raw/ -> data/synthetic/types/

Save the pasted AMBIG-TYPES blocks as .txt (or the CSVs) in the raw folder.
After the first run, fill the empty `final_type` column of
disagreements_to_adjudicate.csv and save it as adjudicated.csv, then rerun.
Writes item_types.csv (final type per item).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config, data, guard, people, types  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = (config.SYNTH / "types") if a.synthetic else config.TYPES_DIR
    raw = out / "raw"
    sample = data.load_sample()
    all_ids = sample.item_id.tolist()
    subset_ids = (config.TYPES_DIR / "subset50_ids.txt").read_text().split()

    subs = types.read_raw_dir(raw)
    if not a.synthetic and any(s.synthetic for s in subs):
        raise guard.SyntheticDataError("synthetic type labels found in the REAL raw folder")
    ids_map = people.assign([s.labeler for s in subs], people.map_path(a.synthetic))  # same R-ids as raters
    for s in subs:
        s.labeler = ids_map[s.labeler]
        types.check(s, all_ids if s.mode == "all" else subset_ids)
        print(f"[{'OK ' if not s.problems else 'BAD'}] {s.source:30s} labeler={s.labeler} mode={s.mode} n={len(s.labels)}")
        for p in s.problems:
            print(f"      PROBLEM: {p}")
    full = [s for s in subs if s.mode == "all" and not s.problems]
    sub = [s for s in subs if s.mode == "subset" and not s.problems]
    if len(full) != 1:
        print(f"Need exactly one complete 'all' submission, found {len(full)}.")
        return 1
    A = full[0]
    report = {"labeler_A": A.labeler}
    if sub:
        B = sub[-1]
        ag = types.agreement(A.labels, B.labels)
        report.update({"labeler_B": B.labeler, "n_overlap": ag["n"], "cohen_kappa": ag["cohen_kappa"],
                       "percent_agreement": ag["percent_agreement"]})
        print(f"\nCohen's kappa on {ag['n']} items: {ag['cohen_kappa']:.3f}  (raw agreement {ag['percent_agreement']:.0%})")
        print(ag["confusion"].to_string())
        ag["confusion"].to_csv(out / "confusion.csv")
        dis = [i for i in sorted(set(A.labels) & set(B.labels)) if A.labels[i] != B.labels[i]]
        prem = dict(zip(sample.item_id, sample.premise))
        pd.DataFrame({"item_id": dis, "premise": [prem[i] for i in dis],
                      "label_A": [A.labels[i] for i in dis], "label_B": [B.labels[i] for i in dis],
                      "note_A": [A.notes.get(i, "") for i in dis], "note_B": [B.notes.get(i, "") for i in dis],
                      "final_type": ""}).to_csv(out / "disagreements_to_adjudicate.csv", index=False)
        print(f"{len(dis)} disagreements -> {out / 'disagreements_to_adjudicate.csv'}")
    else:
        print("No second-labeler (subset) submission yet: kappa not computed.")
    final = types.final_types(A, out / "adjudicated.csv")
    final.to_csv(out / "item_types.csv", index=False)
    cmp = types.compare_with_ambient(final, sample)
    report["ambient_overlap_n"] = int(len(cmp))
    report["ambient_overlap_match_rate"] = float(cmp.match.mean()) if len(cmp) else None
    report["type_counts"] = final.type.value_counts().to_dict()
    report["n_adjudicated"] = int((final.source == "adjudicated").sum())
    (out / "types_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nFinal types -> {out / 'item_types.csv'}  ({report['n_adjudicated']} adjudicated)")
    print("Type counts:", report["type_counts"])
    if len(cmp):
        print(f"Agreement with AmbiEnt's own type labels on {len(cmp)} overlapping items: {cmp.match.mean():.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
