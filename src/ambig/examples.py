"""Worked examples of graded ambiguity (single source of truth).

Used in three places:
  * the instructions screen of tools/rate.html (injected by scripts/build_tools.py),
  * the notebook's "motivating examples" section (the TA asked for examples of
    continuous ambiguity),
  * the LLM rating prompts (same anchors as the human raters see).

The sentences are original, written for this project; we checked that none
of the key phrases occur in AmbiEnt. The reading probabilities are OUR
illustrative guesses, not measurements. They show how one entropy number
separates "technically ambiguous, one reading dominates" from "truly
balanced" (the TA's P(A|S)=0.99 / P(B|S)=0.01 point).
"""
from __future__ import annotations

import math

ANCHORS = {
    1: "Only one sensible reading.",
    2: "Between 1 and 3.",
    3: "A second reading exists, but one clearly dominates.",
    4: "Between 3 and 5.",
    5: "Several competing readings; hard to pick one.",
}

EXAMPLES = [
    {
        "text": "The bakery on Elm Street closes at six on Sundays.",
        "rating": 1,
        "kind": "none",
        "readings": [("The shop stops doing business at 6 pm on Sundays.", 1.0)],
        "why": "Only one sensible reading. Nothing to choose between.",
        "hypothesis": "The bakery is open at 7 pm on Sundays.",
        "paired_rating": 1,
        "paired_why": "Every reading of the premise contradicts the hypothesis.",
    },
    {
        "text": "Jake stopped by the bank on his way to work.",
        "rating": 3,
        "kind": "lexical",
        "readings": [("He visited a financial bank.", 0.92),
                     ("He stopped at a river bank.", 0.08)],
        "why": "'Bank' could mean a river bank, but on the way to work the money "
               "bank clearly dominates. A second reading exists; one clearly wins.",
        "hypothesis": "Jake ran a financial errand before work.",
        "paired_rating": 3,
        "paired_why": "Under the dominant (money bank) reading the hypothesis follows; under the "
                      "rare river-bank reading it does not.",
    },
    {
        "text": "Old men and women were asked to board the bus first.",
        "rating": 4,
        "kind": "syntactic",
        "readings": [("Old men and old women boarded first.", 0.65),
                     ("Old men, and all women (any age), boarded first.", 0.35)],
        "why": "Does 'old' apply to the women too? One reading is somewhat more "
               "likely, but the other is a real competitor.",
        "hypothesis": "Young women were asked to board the bus first.",
        "paired_rating": 4,
        "paired_why": "If 'old' covers both, young women were not asked; if not, they were. "
                      "Both readings are live.",
    },
    {
        "text": "Flying planes can be dangerous.",
        "rating": 5,
        "kind": "syntactic",
        "readings": [("The activity of piloting planes can be dangerous.", 0.5),
                     ("Planes that are in the air can be dangerous.", 0.5)],
        "why": "Two equally natural readings; there is no way to pick one.",
        "hypothesis": "Piloting aircraft can be risky.",
        "paired_rating": 5,
        "paired_why": "Follows under the 'piloting' reading, not under the 'planes in the air' "
                      "reading; the two are equally natural.",
    },
]


def entropy_bits(ps) -> float:
    """Shannon entropy in bits after renormalizing (zeros contribute 0)."""
    ps = [float(p) for p in ps if p > 0]
    s = sum(ps)
    return -sum((p / s) * math.log2(p / s) for p in ps) if s > 0 else float("nan")


def examples_table():
    """DataFrame of the examples with their illustrative entropy (for the notebook)."""
    import pandas as pd
    rows = []
    for ex in EXAMPLES:
        rows.append({
            "sentence": ex["text"], "our_rating": ex["rating"], "type": ex["kind"],
            "readings (illustrative p)": "; ".join(f"{r} [{p:.2f}]" for r, p in ex["readings"]),
            "entropy_bits": round(entropy_bits([p for _, p in ex["readings"]]), 2),
        })
    return pd.DataFrame(rows)
