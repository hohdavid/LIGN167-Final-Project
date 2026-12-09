"""Build data/sample_210.csv from the raw AmbiEnt files.

    python scripts/build_sample.py

Prints ONLY counts and field names (never sentence text): one of the
raters runs this script and must stay blind to the items.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config, data  # noqa: E402


def main() -> None:
    pool, stages = data.build_pool()
    print("Candidate counts by stage (columns = linguist agreement 0/1/2):")
    print(stages.to_string())
    sample = data.draw_sample(pool)
    sample.to_csv(config.SAMPLE_CSV, index=False)
    print(f"\nWrote {config.SAMPLE_CSV.relative_to(config.ROOT)}: {len(sample)} rows")
    print("Columns:", ", ".join(sample.columns))
    print("\nSampled items by group x sampled_as:")
    print(sample.groupby(["group", "sampled_as"]).size().to_string())
    print("\nSampled items by group x premise_flag:")
    print(sample.groupby(["group", "premise_flag"]).size().to_string())
    print("\nItems whose text was edited in the final benchmark:", int(sample.text_edited_in_final.sum()))
    has_cat = sample.ambient_category.notna()
    print("Sampled items with an AmbiEnt ambiguity-type annotation (matched on premise+hypothesis text):",
          int(has_cat.sum()))
    print(sample[has_cat].groupby(["group", "ambient_category"]).size().to_string())
    print("Unique premises in sample:", sample.premise.map(data.norm_premise).nunique())


if __name__ == "__main__":
    main()
