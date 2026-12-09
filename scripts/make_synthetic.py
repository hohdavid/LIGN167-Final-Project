"""Generate a clearly labeled SYNTHETIC data set for building and testing the pipeline.

    python scripts/make_synthetic.py

Writes to data/synthetic/ only. Every file starts with a line "SYNTHETIC", all
rater/model names start with "SYNTH-", and data/synthetic/SYNTHETIC.json
describes the generator. Analysis in FINAL mode refuses these files
(src/ambig/guard.py). Synthetic numbers must never appear in the paper.

Generative story: each item has a latent ambiguity z (higher in higher
AmbiEnt groups, plus item noise). Raters see z through their own noise and
bias; "models" see z with method-specific noise (paired scores lean more on
the linguist group). This gives a realistic-looking test bed that the
analysis should partly (not perfectly) recover.
"""
from __future__ import annotations

import base64
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import checksum, config, data, guard, seq  # noqa: E402

RNG = np.random.default_rng(config.SEED_SYNTH)
RATERS = ["SYNTH-Rater A", "SYNTH-Rater B", "SYNTH-Rater C", "SYNTH-Rater D"]
T0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)


def latent(sample: pd.DataFrame) -> pd.Series:
    base = sample.group.map({0: -0.9, 1: 0.1, 2: 0.8}).to_numpy()
    return pd.Series(base + RNG.normal(0, 0.8, len(sample)), index=sample.item_id, name="z")


def to_scale(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(3 + 1.3 * x), 1, 5).astype(int)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def synth_ratings(sample: pd.DataFrame, z: pd.Series) -> None:
    raw = config.SYNTH / "human_ratings" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ids = sorted(sample.item_id)
    for k, name in enumerate(RATERS):
        bias, noise = RNG.normal(0, 0.25), [0.55, 0.65, 0.8, 0.6][k]
        seed = seq.person_seed(name, seq.RATE_SALT)
        screens = seq.build_rating_sequence(ids, seed, config.N_REPEATS, config.REPEAT_MIN_GAP)
        tokens, secs = [], []
        for iid, rep in screens:
            r = to_scale(np.array([z[iid] + bias + RNG.normal(0, noise)]))[0]
            tokens.append(f"{iid}{'*' if rep else ''}:{r}")
            secs.append(str(int(RNG.integers(4, 25))))
        notes = {"7": "SYNTH note"}
        block = checksum.make_block("AMBIG-RATINGS v1", [
            ("tool", "rate.html v1"), ("rater", name), ("seed", format(seed, "08x")),
            ("started", iso(T0 + timedelta(hours=k))), ("finished", iso(T0 + timedelta(hours=k, minutes=41))),
            ("screens", str(len(screens))), ("ratings", ",".join(tokens)), ("seconds", ",".join(secs)),
            ("notes_b64", base64.b64encode(json.dumps(notes).encode()).decode())])
        (raw / f"{name.replace(' ', '_')}.txt").write_text(f"{guard.MARK}\n{block}\n", encoding="utf-8")


def synth_types(sample: pd.DataFrame) -> None:
    raw = config.SYNTH / "types" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    amb_types = ["lexical", "syntactic", "scopal", "coreferential", "pragmatic", "other"]
    probs = [0.2, 0.15, 0.1, 0.1, 0.38, 0.07]
    truth = {i: ("none" if g == 0 and RNG.random() < 0.7 else str(RNG.choice(amb_types, p=probs)))
             for i, g in zip(sample.item_id, sample.group)}
    subset = (config.TYPES_DIR / "subset50_ids.txt").read_text().split()
    # as in the real study, labeler A (all 210) is also rater R1; labeler B is another rater
    for name, mode, ids, err in [("SYNTH-Rater A", "all", sorted(truth), 0.1),
                                 ("SYNTH-Rater C", "subset", subset, 0.3)]:
        lab = {i: (truth[i] if RNG.random() > err else str(RNG.choice(config.TYPE_LABELS))) for i in ids}
        block = checksum.make_block("AMBIG-TYPES v1", [
            ("tool", "label_types.html v1"), ("labeler", name), ("mode", mode), ("seed", "00000000"),
            ("started", iso(T0)), ("finished", iso(T0 + timedelta(minutes=50))), ("n", str(len(ids))),
            ("labels", ",".join(f"{i}:{lab[i]}" for i in ids)),
            ("notes_b64", base64.b64encode(b"{}").decode())])
        (raw / f"{name.replace(' ', '_')}_{mode}.txt").write_text(f"{guard.MARK}\n{block}\n", encoding="utf-8")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-types", action="store_true",
                    help="also write synthetic type labels (type labeling was dropped; off by default)")
    args = ap.parse_args()
    sample = data.load_sample()
    config.SYNTH.mkdir(parents=True, exist_ok=True)
    for old in [config.SYNTH / "people_map.csv", *config.SYNTH.glob("*/raw/*")]:
        old.unlink(missing_ok=True)
    z = latent(sample)
    z.to_frame().assign(SYNTHETIC=1).to_csv(config.SYNTH / "latent_z.csv")
    synth_ratings(sample, z)
    types_dir = config.SYNTH / "types"
    for f in ["item_types.csv", "types_report.json", "confusion.csv", "disagreements_to_adjudicate.csv"]:
        (types_dir / f).unlink(missing_ok=True)
    if args.with_types:
        synth_types(sample)  # then run: python scripts/merge_types.py --synthetic
    try:
        from ambig import synth_llm  # Phase 3: synthetic pasted LLM outputs
        synth_llm.write_synthetic_pastes(sample, z, RNG)
    except ImportError:
        pass
    (config.SYNTH / "SYNTHETIC.json").write_text(json.dumps({
        "SYNTHETIC": True, "generator": "scripts/make_synthetic.py", "seed": config.SEED_SYNTH,
        "warning": "Fake data for building the pipeline. Never report these numbers.",
        "raters": RATERS}, indent=2))
    print(f"Synthetic data written under {config.SYNTH.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
