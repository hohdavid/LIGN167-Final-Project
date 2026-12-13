"""Load AmbiEnt, build the candidate pool, and draw the stratified 210-item sample.

Definitions
-----------
* A linguist annotation is a label *set* such as ``"entailment|neutral"``.
  An annotator marked the pair **ambiguous** iff the set has more than one label.
* ``linguist_agreement`` = number of the 2 annotators who marked the pair
  ambiguous (0 = unambiguous, 1 = mixed, 2 = ambiguous). Only pairs with
  exactly two annotators are used, so this is always 0, 1 or 2.

Filters (each stage is counted by :func:`build_pool`)
------------------------------------------------------
1. exactly two linguist annotators
2. retained in the final validated benchmark (id present in ambient_full)
3. ambiguity not located in the hypothesis (``hypothesis_ambiguous`` False in
   the final benchmark). This is our relaxation of "ambiguity is in the
   premise": the strict ``premise_ambiguous=True`` filter leaves only 64
   group-2 items, and its group 0 would contain only premises that the
   validators flagged as ambiguous. See the notebook.
4. one pair per premise (seeded random choice among duplicates)

Sampling: 70 per group. Groups 1 and 2 draw ``premise_ambiguous=True`` items
first and fill the remainder from unflagged items; group 0 is a simple random
sample. The 210 rows are then shuffled and given opaque ids q001..q210, so an
id carries no information about the group.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_ambiguous_annotation(label_set: str) -> bool:
    return "|" in label_set


def norm_premise(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def load_linguist(raw_dir: Path = config.RAW_AMBIENT) -> pd.DataFrame:
    rows = []
    for r in read_jsonl(raw_dir / "linguist_annotations.jsonl"):
        rows.append({
            "ambient_id": r["id"],
            "premise": r["premise"],
            "hypothesis": r["hypothesis"],
            "n_annotators": len(r["annotations"]),
            "linguist_label_sets": ";".join(r["annotations"]),
            "linguist_agreement": sum(is_ambiguous_annotation(a) for a in r["annotations"]),
            "worker_ids": ";".join(r["worker_ids"]),
        })
    return pd.DataFrame(rows)


def linguist_binary_counts(raw_dir: Path = config.RAW_AMBIENT, n_annotators: int = 2) -> pd.DataFrame:
    """Every linguist-annotated pair with exactly `n_annotators` linguists, as counts of a pair-level BINARY
    label per linguist: "ambiguous" = the linguist gave more than one NLI label (a label set such as
    "entailment|neutral"). Columns: ambient_id, n_ambiguous, n_not_ambiguous. Input to Fleiss' kappa."""
    rows = []
    for r in read_jsonl(raw_dir / "linguist_annotations.jsonl"):
        if len(r["annotations"]) != n_annotators:
            continue
        k = sum(is_ambiguous_annotation(a) for a in r["annotations"])
        rows.append({"ambient_id": r["id"], "n_ambiguous": k, "n_not_ambiguous": n_annotators - k})
    return pd.DataFrame(rows)


def load_final(raw_dir: Path = config.RAW_AMBIENT) -> pd.DataFrame:
    rows = []
    for r in read_jsonl(raw_dir / "ambient_full.jsonl"):
        if not isinstance(r["id"], int):   # curated items ("..._c") never had linguist annotation
            continue
        rows.append({
            "ambient_id": r["id"],
            "final_premise": r["premise"],
            "final_hypothesis": r["hypothesis"],
            "premise_flag": bool(r["premise_ambiguous"]),
            "hypothesis_flag": bool(r["hypothesis_ambiguous"]),
            "final_labels": r["labels"],
            "final_disambiguations": json.dumps(r.get("disambiguations") or [], ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def build_pool(raw_dir: Path = config.RAW_AMBIENT, seed: int = config.SEED_SAMPLE):
    """Return (pool, stage_counts). ``stage_counts`` is a DataFrame of counts per group per stage."""
    rng = np.random.default_rng(seed)
    ling = load_linguist(raw_dir)
    final = load_final(raw_dir)
    stages = {}

    def count(df, name, by="linguist_agreement"):
        stages[name] = df.groupby(by).size() if by in df else pd.Series(dtype=int)

    count(ling, "0_all_linguist_pairs")
    s1 = ling[ling.n_annotators == 2].copy()
    count(s1, "1_exactly_two_annotators")
    s2 = s1.merge(final, on="ambient_id", how="inner")
    count(s2, "2_retained_in_final")
    s2["text_edited_in_final"] = (s2.premise != s2.final_premise) | (s2.hypothesis != s2.final_hypothesis)
    s3 = s2[~s2.hypothesis_flag].copy()
    count(s3, "3_not_hypothesis_ambiguous")
    s3["premise_norm"] = s3.premise.map(norm_premise)
    s3 = s3.sort_values("ambient_id").reset_index(drop=True)
    # one pair per premise: random permutation, keep the first occurrence of each premise
    perm = rng.permutation(len(s3))
    s4 = s3.iloc[perm].drop_duplicates("premise_norm", keep="first").sort_values("ambient_id")
    count(s4, "4_one_pair_per_premise")
    flagged = s4[s4.premise_flag]
    stages["4a_of_which_premise_flag_True"] = flagged.groupby("linguist_agreement").size()
    table = pd.DataFrame(stages).T.fillna(0).astype(int)
    table.index.name = "stage"
    table["total"] = table.sum(axis=1)
    return s4.reset_index(drop=True), table


def draw_sample(pool: pd.DataFrame, n_per_group: int = config.N_PER_GROUP,
                seed: int = config.SEED_SAMPLE) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    parts = []
    for g in (0, 1, 2):
        cand = pool[pool.linguist_agreement == g].sort_values("ambient_id")
        if len(cand) < n_per_group:
            raise ValueError(f"group {g}: only {len(cand)} candidates, need {n_per_group}")
        if g == 0:
            take = cand.iloc[rng.choice(len(cand), n_per_group, replace=False)].assign(sampled_as="random")
        else:
            fl, unfl = cand[cand.premise_flag], cand[~cand.premise_flag]
            k = min(n_per_group, len(fl))
            a = fl.iloc[rng.choice(len(fl), k, replace=False)].assign(sampled_as="flagged")
            b = unfl.iloc[rng.choice(len(unfl), n_per_group - k, replace=False)].assign(sampled_as="fill")
            take = pd.concat([a, b])
        parts.append(take)
    sample = pd.concat(parts)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "item_id", [f"q{i:03d}" for i in range(1, len(sample) + 1)])
    sample["group"] = sample.linguist_agreement
    sample["group_name"] = sample.group.map(config.GROUP_NAMES)
    cols = ["item_id", "ambient_id", "premise", "hypothesis", "group", "group_name",
            "linguist_agreement", "premise_flag", "hypothesis_flag", "final_labels",
            "linguist_label_sets", "sampled_as", "text_edited_in_final", "final_disambiguations"]
    return attach_ambient_categories(sample[cols])


def load_sample(path: Path = config.SAMPLE_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"item_id": str})


def attach_ambient_categories(sample: pd.DataFrame, raw_dir: Path = config.RAW_AMBIENT) -> pd.DataFrame:
    """Carry over AmbiEnt's ambiguity-type annotations (Liu et al. 2023, Sec. 2.5).

    category_annotations.jsonl uses its own id scheme ("NNNN_g" for generated
    items), which does not match the linguist-file ids, so items are matched on
    identical (normalized) premise AND hypothesis text. Only ~100 AmbiEnt items
    have a category, so most sampled items get an empty value.
    """
    cats = read_jsonl(raw_dir / "category_annotations.jsonl")
    key = lambda p, h: (norm_premise(p), norm_premise(h or ""))
    lookup = {key(c["premise"], c["hypothesis"]): (c["category"], c["id"]) for c in cats}
    hits = [lookup.get(key(p, h), (None, None)) for p, h in zip(sample.premise, sample.hypothesis)]
    out = sample.copy()
    out["ambient_category"] = [c for c, _ in hits]
    out["ambient_category_id"] = [i for _, i in hits]
    return out
