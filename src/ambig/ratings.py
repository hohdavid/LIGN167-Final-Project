"""Parse, check and merge human ratings; reliability statistics.

Inputs (in data/human_ratings/raw/): .txt files holding one or more pasted
``AMBIG-RATINGS v1`` blocks, and/or the CSV backups from rate.html.

Rules
-----
* A rater's score for an item is their FIRST rating of it. The 10 unannounced
  repeats are only used for test-retest reliability.
* If a rater appears more than once (e.g. block + CSV), a block with a valid
  checksum wins over a CSV; among equals the latest ``finished`` time wins.
  Every such choice is reported.
"""
from __future__ import annotations

import base64
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import checksum, config, guard, seq

HEADER = "AMBIG-RATINGS v1"


@dataclass
class Submission:
    source: str
    fmt: str                       # "block" or "csv"
    rater: str
    seed: str = ""
    started: str = ""
    finished: str = ""
    screens: list = field(default_factory=list)   # [(item_id, is_repeat, rating, seconds)]
    notes: dict = field(default_factory=dict)      # screen number (1-based) -> note
    checksum_ok: bool | None = None
    checksum_note: str = ""
    synthetic: bool = False
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def norm(self) -> str:
        return seq.normalize_name(self.rater)


def parse_block_text(text: str, source: str) -> Submission:
    b = checksum.parse_block(text)
    f = b.fields
    sub = Submission(source=source, fmt="block", rater=f.get("rater", ""), seed=f.get("seed", ""),
                     started=f.get("started", ""), finished=f.get("finished", ""),
                     checksum_ok=b.checksum_ok, checksum_note=b.checksum_note, problems=list(b.problems))
    if b.header != HEADER:
        sub.problems.append(f"unexpected header {b.header!r}")
    secs = [s for s in f.get("seconds", "").split(",") if s != ""]
    for k, tok in enumerate(t for t in f.get("ratings", "").split(",") if t):
        try:
            iid, r = tok.rsplit(":", 1)
            rep = iid.endswith("*")
            sub.screens.append((iid.rstrip("*"), int(rep), int(r), float(secs[k]) if k < len(secs) else np.nan))
        except ValueError:
            sub.problems.append(f"bad rating token {tok!r}")
    if f.get("notes_b64"):
        try:
            sub.notes = {int(k): v for k, v in json.loads(base64.b64decode(f["notes_b64"]).decode("utf-8")).items()}
        except Exception as e:  # noqa: BLE001
            sub.problems.append(f"notes could not be decoded ({e})")
    if f.get("screens") and f["screens"].isdigit() and int(f["screens"]) != len(sub.screens):
        sub.problems.append(f"block says {f['screens']} screens but contains {len(sub.screens)}")
    return sub


def parse_csv(path: Path) -> Submission:
    df = pd.read_csv(path, dtype={"item_id": str, "note": str, "seed": str}, keep_default_na=False)
    need = {"rater", "screen", "item_id", "is_repeat", "rating"}
    if not need <= set(df.columns):
        return Submission(source=str(path), fmt="csv", rater="?", problems=[f"missing columns {need - set(df.columns)}"])
    df = df.sort_values("screen")
    sub = Submission(source=str(path), fmt="csv", rater=str(df.rater.iloc[0]),
                     seed=str(df.seed.iloc[0]) if "seed" in df else "",
                     started=str(df.started.iloc[0]) if "started" in df else "",
                     finished=str(df.finished.iloc[0]) if "finished" in df else "",
                     checksum_ok=None, checksum_note="CSV (no checksum)")
    if df.rater.nunique() > 1:
        sub.problems.append("CSV contains more than one rater name")
    for r in df.itertuples():
        sub.screens.append((r.item_id, int(r.is_repeat), int(r.rating) if str(r.rating).strip() else 0,
                            float(r.seconds) if "seconds" in df and str(r.seconds) != "" else np.nan))
        if "note" in df and str(r.note).strip():
            sub.notes[int(r.screen)] = str(r.note)
    return sub


def read_raw_dir(raw_dir: Path) -> list[Submission]:
    subs = []
    for p in sorted(Path(raw_dir).glob("*")):
        if p.suffix.lower() == ".txt":
            text = p.read_text(encoding="utf-8", errors="replace")
            synth = guard.text_is_synthetic(text)
            blocks = checksum.find_blocks(text, HEADER)
            if not blocks:
                s = Submission(source=str(p), fmt="block", rater="?", problems=["no AMBIG-RATINGS block found"])
                subs.append(s)
            for k, bt in enumerate(blocks):
                s = parse_block_text(bt, f"{p.name}#{k + 1}" if len(blocks) > 1 else p.name)
                s.synthetic = synth or s.rater.startswith(guard.NAME_PREFIX)
                subs.append(s)
        elif p.suffix.lower() == ".csv":
            s = parse_csv(p)
            s.source = p.name
            s.synthetic = guard.text_is_synthetic(p.read_text(encoding="utf-8", errors="ignore"))
            subs.append(s)
    return subs


def check_submission(sub: Submission, sample_ids: list[str]) -> None:
    """Append problems (fatal) and warnings (reported) to the submission in place."""
    want = set(sample_ids)
    n_expected = len(sample_ids) + config.N_REPEATS
    if sub.checksum_ok is False:
        sub.problems.append(f"checksum failed ({sub.checksum_note})")
    if len(sub.screens) != n_expected:
        sub.problems.append(f"incomplete/oversized: {len(sub.screens)} screens, expected {n_expected}")
    unrated = [i for i, _, r, _ in sub.screens if not 1 <= r <= 5]
    if unrated:
        sub.problems.append(f"{len(unrated)} screens without a 1-5 rating")
    firsts = [i for i, rep, _, _ in sub.screens if not rep]
    reps = [i for i, rep, _, _ in sub.screens if rep]
    unknown = sorted(set(firsts + reps) - want)
    missing = sorted(want - set(firsts))
    dup = sorted({i for i in firsts if firsts.count(i) > 1})
    if unknown:
        sub.problems.append(f"unknown item ids: {unknown[:10]}")
    if missing:
        sub.problems.append(f"{len(missing)} items missing: {missing[:10]}")
    if dup:
        sub.problems.append(f"items shown twice without a repeat marker: {dup[:10]}")
    if len(reps) != config.N_REPEATS:
        sub.warnings.append(f"{len(reps)} repeat screens (expected {config.N_REPEATS})")
    # the order is a deterministic function of the name: check it
    exp = seq.build_rating_sequence(sorted(sample_ids), seq.person_seed(sub.rater, seq.RATE_SALT),
                                    config.N_REPEATS, config.REPEAT_MIN_GAP)
    if [(i, rep) for i, rep, _, _ in sub.screens] != exp:
        sub.warnings.append("screen order differs from the order expected for this rater name "
                            "(name edited after rating, or a different tool version)")


def choose_per_rater(subs: list[Submission]) -> tuple[list[Submission], list[str]]:
    """One submission per (normalized) rater; returns (chosen, log lines)."""
    log, chosen = [], []
    by = {}
    for s in subs:
        by.setdefault(s.norm, []).append(s)
    for norm, group in sorted(by.items()):
        usable = [s for s in group if not s.problems]
        if not usable:
            log.append(f"[EXCLUDED] {group[0].rater!r}: no usable submission ({'; '.join(group[0].problems)})")
            continue
        usable.sort(key=lambda s: (s.checksum_ok is True, s.finished), reverse=True)
        pick = usable[0]
        chosen.append(pick)
        if len(group) > 1:
            log.append(f"[DUPLICATE RATER] {pick.rater!r}: {len(group)} submissions; using {pick.source} "
                       f"({pick.checksum_note}); ignoring {[s.source for s in group if s is not pick]}")
            firsts = [{i: r for i, rep, r, _ in s.screens if not rep} for s in usable]
            if any(f != firsts[0] for f in firsts[1:]):
                log.append(f"    note: the duplicate submissions for {pick.rater!r} have DIFFERENT ratings")
    return chosen, log


def to_long(chosen: list[Submission]) -> pd.DataFrame:
    rows = []
    for s in chosen:
        rep_rating = {i: r for i, rep, r, _ in s.screens if rep}
        for k, (i, rep, r, sec) in enumerate(s.screens, 1):
            if rep:
                continue
            rows.append({"rater": s.rater, "item_id": i, "rating": r, "repeat_rating": rep_rating.get(i, np.nan),
                         "screen": k, "seconds": sec, "note": s.notes.get(k, "")})
    return pd.DataFrame(rows)


# ------------------------------- reliability ---------------------------------

def wide(long: pd.DataFrame) -> pd.DataFrame:
    """raters x items matrix of first ratings."""
    return long.pivot(index="rater", columns="item_id", values="rating").sort_index()


def krippendorff_ordinal(w: pd.DataFrame) -> float:
    import krippendorff
    return float(krippendorff.alpha(reliability_data=w.to_numpy(dtype=float), level_of_measurement="ordinal"))


def pairwise_spearman(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(w.index, 2):
        rows.append({"rater_a": a, "rater_b": b, "spearman": stats.spearmanr(w.loc[a], w.loc[b]).statistic})
    return pd.DataFrame(rows)


def rater_vs_rest(w: pd.DataFrame) -> pd.DataFrame:
    """Each rater's Spearman with the mean of the OTHER raters (leave-one-out)."""
    rows = []
    for r in w.index:
        rest = w.drop(index=r).mean(axis=0)
        rows.append({"rater": r, "spearman_vs_rest": stats.spearmanr(w.loc[r], rest).statistic})
    return pd.DataFrame(rows)


def test_retest(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r, g in long.dropna(subset=["repeat_rating"]).groupby("rater"):
        a, b = g.rating.to_numpy(float), g.repeat_rating.to_numpy(float)
        rows.append({"rater": r, "n_pairs": len(g),
                     "spearman": stats.spearmanr(a, b).statistic if len(g) > 2 else np.nan,
                     "exact_agreement": float(np.mean(a == b)),
                     "within_one": float(np.mean(np.abs(a - b) <= 1)),
                     "mean_abs_diff": float(np.mean(np.abs(a - b)))})
    return pd.DataFrame(rows)


def item_means(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby("item_id").rating
    return pd.DataFrame({"mean_rating": g.mean(), "sd_rating": g.std(ddof=1), "median_rating": g.median(),
                         "n_raters": g.size()}).reset_index()


def reliability_summary(long: pd.DataFrame) -> dict:
    w = wide(long)
    pw, loo, tr = pairwise_spearman(w), rater_vs_rest(w), test_retest(long)
    return {
        "n_raters": int(w.shape[0]), "n_items": int(w.shape[1]),
        "krippendorff_alpha_ordinal": krippendorff_ordinal(w) if w.shape[0] > 1 else None,
        "mean_pairwise_spearman": float(pw.spearman.mean()) if len(pw) else None,
        "pairwise_spearman": pw.to_dict("records"),
        "rater_vs_rest": loo.to_dict("records"),
        "mean_rater_vs_rest": float(loo.spearman_vs_rest.mean()) if len(loo) else None,
        "test_retest": tr.to_dict("records"),
    }


def alpha_ordinal_boot(w: pd.DataFrame, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Krippendorff's alpha (ordinal) on the full data and on bootstrap resamples of ITEMS (columns of w).

    Exact and vectorized: alpha depends on the data only through the coincidence matrix, which is a
    sum of per-item contributions, so a resample's matrix is (item counts) @ (per-item matrices).
    Ordinal metric: delta^2(c, k) = (sum_{g=c..k} n_g - (n_c + n_k) / 2)^2, with n_g the value marginals.
    Checked against the `krippendorff` package in tests/test_stats.py.
    """
    vals = np.sort(pd.unique(w.to_numpy(float).ravel()[~np.isnan(w.to_numpy(float).ravel())]))
    K, N = len(vals), w.shape[1]
    per_item = np.zeros((N, K, K))
    for j in range(N):
        v = w.iloc[:, j].dropna().to_numpy(float)
        if len(v) < 2:
            continue
        cnt = np.array([(v == x).sum() for x in vals], float)
        per_item[j] = (np.outer(cnt, cnt) - np.diag(cnt)) / (len(v) - 1)

    def alpha(O):  # O: (B, K, K)
        n_c = O.sum(axis=2)
        n = n_c.sum(axis=1)
        cum = np.cumsum(n_c, axis=1)
        c, k = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
        lo, hi = np.minimum(c, k), np.maximum(c, k)
        between = cum[:, hi] - cum[:, lo] + n_c[:, lo]                   # sum of n_g for g in [lo, hi]
        d2 = (between - (n_c[:, c] + n_c[:, k]) / 2) ** 2
        d2[:, c == k] = 0
        num = (O * d2).sum(axis=(1, 2))
        den = (n_c[:, :, None] * n_c[:, None, :] * d2).sum(axis=(1, 2))
        return 1 - (n - 1) * num / den

    full = float(alpha(per_item.sum(axis=0)[None])[0])
    B = idx.shape[0]
    counts = np.zeros((B, N))
    np.add.at(counts, (np.repeat(np.arange(B), N), idx.ravel()), 1)
    O = (counts @ per_item.reshape(N, K * K)).reshape(B, K, K)
    return full, alpha(O)
