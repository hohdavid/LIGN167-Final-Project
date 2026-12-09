"""Merge pasted rating blocks / CSVs into per-item mean ratings + reliability report.

    python scripts/merge_ratings.py                       # data/human_ratings/raw -> data/human_ratings/
    python scripts/merge_ratings.py --synthetic           # data/synthetic/human_ratings/raw -> data/synthetic/human_ratings/

How to add a rater: save the text they pasted to you as
data/human_ratings/raw/<name>.txt (or drop in their CSV), then rerun.
Exit code 1 if any submission has a fatal problem, so problems can't go unnoticed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config, data, guard, people, ratings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--raw", type=Path, help="override input folder (testing)")
    a = ap.parse_args()
    raw = a.raw or ((config.SYNTH / "human_ratings" / "raw") if a.synthetic else config.HUMAN_RAW)
    out = raw.parent
    ids = data.load_sample().item_id.tolist()

    subs = ratings.read_raw_dir(raw)
    if not subs:
        print(f"No submissions found in {raw}")
        return 1
    for s in subs:
        ratings.check_submission(s, ids)
    if not a.synthetic and any(s.synthetic for s in subs):
        bad = [s.source for s in subs if s.synthetic]
        raise guard.SyntheticDataError(f"synthetic submissions found in the REAL raw folder: {bad}")

    # anonymize: real names -> stable R-ids (mapping in a gitignored file); names never leave this script
    order = sorted(subs, key=lambda s: (s.finished or "~", s.source))
    ids_map = people.assign([s.rater for s in order if s.rater not in ("", "?")], people.map_path(a.synthetic))
    for s in subs:
        s.rater = ids_map.get(s.rater, "R?")

    print(f"Submissions found in {raw}:")
    for s in subs:
        status = "OK " if not s.problems else "BAD"
        print(f"  [{status}] {s.source:40s} rater={s.rater:5s} {s.fmt:5s} screens={len(s.screens):3d}  {s.checksum_note}")
        for p in s.problems:
            print(f"        PROBLEM: {p}")
        for w in s.warnings:
            print(f"        warning: {w}")
    chosen, log = ratings.choose_per_rater(subs)
    for line in log:
        print(line)
    if not chosen:
        return 1

    long = ratings.to_long(chosen)
    means = ratings.item_means(long)
    long.to_csv(out / "ratings_long.csv", index=False)
    means.to_csv(out / "item_means.csv", index=False)
    rel = ratings.reliability_summary(long)
    rel["raters"] = [s.rater for s in chosen]
    rel["synthetic"] = bool(a.synthetic)
    (out / "reliability.json").write_text(json.dumps(rel, indent=2, default=float))

    print(f"\nUsing {rel['n_raters']} raters x {rel['n_items']} items "
          f"-> {out / 'item_means.csv'}")
    if rel["n_raters"] > 1:
        print(f"Krippendorff alpha (ordinal): {rel['krippendorff_alpha_ordinal']:.3f}")
        print(f"Mean pairwise Spearman:       {rel['mean_pairwise_spearman']:.3f}")
        for r in rel["rater_vs_rest"]:
            print(f"  {r['rater']:5s} vs. mean of others: rho = {r['spearman_vs_rest']:.3f}")
    for r in rel["test_retest"]:
        print(f"  {r['rater']:5s} test-retest on {r['n_pairs']} repeats: rho = {r['spearman']:.3f}, "
              f"exact = {r['exact_agreement']:.0%}, within 1 = {r['within_one']:.0%}")
    return 0 if all(not s.problems for s in subs) else 1


if __name__ == "__main__":
    sys.exit(main())
