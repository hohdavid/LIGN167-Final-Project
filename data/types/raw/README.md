# Raw ambiguity-type labels

Save the pasted `AMBIG-TYPES v1` blocks from `tools/label_types.html` as `.txt` files here (or drop in the CSVs):
one "all 210" submission (first author) and one "subset of 50" submission (second labeler).

Then run `python scripts/merge_types.py`. To adjudicate, copy `../disagreements_to_adjudicate.csv` to `../adjudicated.csv`, fill in `final_type`, and rerun.
