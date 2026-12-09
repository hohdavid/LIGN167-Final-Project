"""Prompt templates and the run/chunk design for manual pasting.

Design
------
* 2 conditions (premise-only, paired premise+hypothesis) x 2 methods:
    - RATING 1-5 with the same anchors and worked examples the human raters saw
      (3 runs per model; the item score is the mean of the 3 runs),
    - ENTROPY: the model lists distinct plausible readings with probabilities
      (1 run). Score = Shannon entropy in bits. In the paired condition each
      reading also carries the NLI label the hypothesis gets under it, and the
      main score is the entropy of that LABEL distribution.
* Each run puts the 210 items in a fresh random order and splits them into 3
  chunks of 70 (one prompt per chunk, each in a new chat). The shuffle seed
  depends on (condition, method, run) but NOT on the model, so all three
  models see exactly the same chunks: chunk-context effects can't differ
  between models.
* 4 runs x 2 conditions x 3 chunks = 24 prompts per model, 72 in total.
* Entropy prompts cap readings at 5 per item and ~15 words each, so a
  70-item answer fits in one chat reply.
"""
from __future__ import annotations

import numpy as np

from . import config, examples, seq

FORMAT_RULES = (
    "Output ONLY the JSON array: no explanation, no markdown, no code fences. "
    "Include every id exactly once, using the ids exactly as given."
)


def _anchor_lines(paired: bool) -> str:
    if paired:
        return ("1 = Under every sensible reading of the premise, the hypothesis relates to it the same way.\n"
                "2 = Between 1 and 3.\n"
                "3 = Under a second reading of the premise the relationship changes, but one reading clearly dominates.\n"
                "4 = Between 3 and 5.\n"
                "5 = Several competing readings of the premise give different relationships; hard to pick one.")
    return "\n".join(f"{k} = {v}" for k, v in examples.ANCHORS.items())


def _rating_examples(paired: bool) -> str:
    out = []
    for e in examples.EXAMPLES:
        if paired:
            out.append(f'Premise: "{e["text"]}"\nHypothesis: "{e["hypothesis"]}"\n'
                       f'-> {e["paired_rating"]}. {e["paired_why"]}')
        else:
            out.append(f'"{e["text"]}"\n-> {e["rating"]}. {e["why"]}')
    return "\n\n".join(out)


def _items_block(items: list[dict], paired: bool) -> str:
    if paired:
        return "\n\n".join(f'{it["id"]}\nPremise: {it["premise"]}\nHypothesis: {it["hypothesis"]}' for it in items)
    return "\n".join(f'{it["id"]}: {it["premise"]}' for it in items)


def render(method: str, condition: str, items: list[dict]) -> str:
    paired = condition == "paired"
    n = len(items)
    if method == "rating" and not paired:
        head = (f"This is a linguistics study on how ambiguous English sentences are. Below are {n} sentences. "
                "Rate how ambiguous each one is: does it have more than one sensible reading, and how strongly "
                "do those readings compete? Judge each sentence on its own, with no surrounding context, and "
                "rate every sentence independently of the others.\n\n"
                f"Scale:\n{_anchor_lines(False)}\n\nWorked examples:\n\n{_rating_examples(False)}\n\n"
                f'Answer format: [{{"id": "q001", "rating": 3}}, {{"id": "q002", "rating": 1}}, ...]\n'
                f"{FORMAT_RULES}\n\nSentences:\n")
    elif method == "rating" and paired:
        head = (f"This is a linguistics study on ambiguity in natural language inference. Below are {n} items, "
                "each a PREMISE and a HYPOTHESIS. For each item, rate how much the relationship between them "
                "(the hypothesis follows from the premise, is left open by it, or contradicts it) depends on how "
                "the premise is read: does the hypothesis follow under one reading of the premise but not under "
                "another? Judge each item on its own and independently of the others.\n\n"
                f"Scale:\n{_anchor_lines(True)}\n\nWorked examples:\n\n{_rating_examples(True)}\n\n"
                f'Answer format: [{{"id": "q001", "rating": 3}}, {{"id": "q002", "rating": 1}}, ...]\n'
                f"{FORMAT_RULES}\n\nItems:\n\n")
    elif method == "entropy" and not paired:
        head = (f"This is a linguistics study on how ambiguous English sentences are. Below are {n} sentences. "
                "For each sentence, list the distinct plausible readings (interpretations) that an ordinary "
                "English speaker might take from it, judged on its own with no surrounding context. Give each "
                "reading the probability that a reader would understand the sentence that way; the "
                "probabilities for one sentence should sum to 1. If a sentence has only one sensible reading, "
                "list just that reading with p = 1. Count only readings that differ in meaning, not paraphrases. "
                "Give at most 5 readings per sentence and describe each in at most 15 words.\n\n"
                'Example: "Jake stopped by the bank on his way to work." ->\n'
                '{"id": "q000", "readings": [{"reading": "He visited a financial bank.", "p": 0.92}, '
                '{"reading": "He stopped at a river bank.", "p": 0.08}]}\n\n'
                'Answer format: [{"id": "q001", "readings": [{"reading": "...", "p": 0.7}, '
                '{"reading": "...", "p": 0.3}]}, ...]\n'
                f"{FORMAT_RULES}\n\nSentences:\n")
    elif method == "entropy" and paired:
        head = (f"This is a linguistics study on ambiguity in natural language inference. Below are {n} items, "
                "each a PREMISE and a HYPOTHESIS. For each item, list the distinct plausible readings of the "
                "PREMISE that an ordinary English speaker might take from it. Give each reading (a) the "
                "probability that a reader would understand the premise that way (the probabilities for one item "
                "should sum to 1), and (b) the relationship of the hypothesis to the premise under that reading: "
                '"entailment" (the hypothesis follows), "neutral" (left open) or "contradiction". If the premise '
                "has only one sensible reading, list just that reading with p = 1. Count only readings that "
                "differ in meaning. Give at most 5 readings per item and describe each in at most 15 words.\n\n"
                'Example: Premise: "Jake stopped by the bank on his way to work." '
                'Hypothesis: "Jake ran a financial errand before work." ->\n'
                '{"id": "q000", "readings": [{"reading": "He visited a financial bank.", "p": 0.92, '
                '"label": "entailment"}, {"reading": "He stopped at a river bank.", "p": 0.08, '
                '"label": "contradiction"}]}\n\n'
                'Answer format: [{"id": "q001", "readings": [{"reading": "...", "p": 0.7, "label": "entailment"}, '
                '{"reading": "...", "p": 0.3, "label": "neutral"}]}, ...]\n'
                f"{FORMAT_RULES}\n\nItems:\n\n")
    else:
        raise ValueError((method, condition))
    return head + _items_block(items, paired) + "\n"


# ---------------------------------------------------------------- run design

def run_slots() -> list[tuple[str, str, int]]:
    """(condition, method, run) in pasting order; conditions and methods alternate."""
    slots = []
    for run in range(1, config.N_RATING_RUNS + 1):
        for cond in config.CONDITIONS:
            slots.append((cond, "rating", run))
        if run == 1:
            for cond in config.CONDITIONS:
                slots.append((cond, "entropy", 1))
    return slots


def run_seed(condition: str, method: str, run: int) -> int:
    return seq.fnv1a32(f"{condition}|{method}|{run}") ^ config.SEED_PROMPTS


def chunks_for_run(ids: list[str], seed: int) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    perm = [sorted(ids)[i] for i in rng.permutation(len(ids))]
    return [perm[k:k + config.CHUNK_SIZE] for k in range(0, len(perm), config.CHUNK_SIZE)]


def design(ids: list[str]) -> list[dict]:
    """The 72 prompts in CHECKLIST order: each (run, chunk) slot is pasted into all 3 models,
    with the model order rotating so no model is always first or last."""
    models = list(config.MODELS)
    out, slot_no = [], 0
    for cond, method, run in run_slots():
        seed = run_seed(cond, method, run)
        for c, chunk in enumerate(chunks_for_run(ids, seed), 1):
            rot = models[slot_no % 3:] + models[:slot_no % 3]
            slot_no += 1
            for model in rot:
                out.append({"model": model, "condition": cond, "method": method, "run": run,
                            "chunk": c, "n_chunks": len(ids) // config.CHUNK_SIZE, "seed": seed, "ids": chunk})
    for k, p in enumerate(out, 1):
        p["pid"] = f"P{k:02d}"
    return out
