"""All Phase-5 analyses. ``run_all(mode)`` computes everything and writes tables,
figures and KEY_NUMBERS.md; the notebook calls the same functions.

Modes
-----
* ``"final"``    : real data from data/...; outputs to results/. Refuses to run if
                   any input is synthetic (src/ambig/guard.py).
* ``"synthetic"``: data/synthetic/...; outputs to results/_synthetic/ with a
                   SYNTHETIC watermark. For building and testing only.

Scores (one per item for each model x method x condition)
----------------------------------------------------------
rating  = mean of 3 runs (1-5);  entropy = reading entropy (premise-only) or
label entropy (paired), in bits. Targets: ``human`` = our mean 1-5 rating,
``linguist`` = number of AmbiEnt linguists (0-2) who marked the pair ambiguous.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import baseline, config, data, fmt, guard, ratings, stats

TARGETS = ["human", "linguist"]
TARGET_LABEL = {"human": "our ratings", "linguist": "linguist agreement"}
MODEL_LABEL = {"opus-5.5": "Opus 5.5", "sonnet-5.5": "Sonnet 5.5", "gemini": "Gemini"}
ANALYSIS_VERSION = "3"  # bump when run_all computes new results, so an old cache is not reused
SCORE_KEYS = [(m, meth, c) for m in config.MODELS for meth in config.METHODS for c in config.CONDITIONS]


@dataclass
class Inputs:
    mode: str
    sample: pd.DataFrame                 # indexed by item_id
    human: pd.Series                     # mean rating per item
    ratings_long: pd.DataFrame
    ling: pd.Series
    scores: pd.DataFrame                 # aggregated LLM scores (long)
    scores_long: pd.DataFrame            # per run
    prompt_meta: pd.DataFrame
    types: pd.Series | None
    out: Path
    notes: list = field(default_factory=list)

    @property
    def items(self) -> list[str]:
        return list(self.sample.index)

    def score(self, model, method, cond, col="score") -> pd.Series:
        s = self.scores
        sel = s[(s.model == model) & (s.method == method) & (s.condition == cond)].set_index("item_id")[col]
        return sel.reindex(self.items)


def load_inputs(mode: str) -> Inputs:
    if mode not in ("final", "synthetic"):
        raise ValueError("mode must be 'final' or 'synthetic'")
    base = config.DATA if mode == "final" else config.SYNTH
    hr = (config.HUMAN_OUT if mode == "final" else base / "human_ratings")
    llm = (config.LLM_OUT if mode == "final" else base / "llm_outputs")
    ty = (config.TYPES_DIR if mode == "final" else base / "types")
    out = config.RESULTS if mode == "final" else config.RESULTS_SYNTH
    needed = {"human item means": hr / "item_means.csv", "human ratings": hr / "ratings_long.csv",
              "LLM scores": llm / "item_scores.csv", "LLM per-run scores": llm / "item_scores_long.csv",
              "prompt metadata": llm / "prompt_meta.csv"}
    missing = [f"{k}: {v}" for k, v in needed.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(f"[{mode}] missing inputs (run merge_ratings / ingest_pasted first):\n  "
                                + "\n  ".join(missing))
    if mode == "final":
        raw_files = [p for d in (config.HUMAN_RAW, config.LLM_RAW, config.TYPES_DIR / "raw") if d.exists()
                     for p in d.iterdir() if p.suffix in {".txt", ".csv", ".json"}]
        meta = pd.read_csv(needed["prompt metadata"])
        guard.check_final_inputs(list(needed.values()) + raw_files, names=list(meta.model_name.astype(str)))
    sample = data.load_sample().set_index("item_id").sort_index()
    means = pd.read_csv(needed["human item means"], dtype={"item_id": str}).set_index("item_id")
    types_path = ty / "item_types.csv"
    types = (pd.read_csv(types_path, dtype=str).set_index("item_id").type.reindex(sample.index)
             if types_path.exists() else None)
    inp = Inputs(mode=mode, sample=sample, human=means.mean_rating.reindex(sample.index),
                 ratings_long=pd.read_csv(needed["human ratings"], dtype={"item_id": str, "rater": str}),
                 ling=sample.linguist_agreement.astype(float),
                 scores=pd.read_csv(needed["LLM scores"], dtype={"item_id": str}),
                 scores_long=pd.read_csv(needed["LLM per-run scores"], dtype={"item_id": str}),
                 prompt_meta=pd.read_csv(needed["prompt metadata"]), types=types, out=out)
    if inp.human.isna().any():
        inp.notes.append(f"{int(inp.human.isna().sum())} items have no human rating")
    for k in SCORE_KEYS:
        n_nan = int(inp.score(*k).isna().sum())
        if n_nan:
            inp.notes.append(f"{k}: {n_nan} items without an LLM score (missing prompts?)")
    if types is None:
        inp.notes.append("no type labels (item_types.csv): by-type results, types in the error analysis "
                         "and the AmbiEnt-category comparison are skipped")
    return inp


# ------------------------------------------------------------------ baselines

def fit_baselines(inp: Inputs, items: list[str]) -> dict:
    F = baseline.features(inp.sample.loc[items].reset_index())
    y = {"human": inp.human.loc[items], "linguist": inp.ling.loc[items]}
    out = {("human", "premise"): baseline.oof_predictions(F[baseline.PREMISE_FEATURES], y["human"]),
           ("linguist", "premise"): baseline.oof_predictions(F[baseline.PREMISE_FEATURES], y["linguist"]),
           ("linguist", "premise+hyp"): baseline.oof_predictions(F[baseline.PAIR_FEATURES], y["linguist"])}
    return {"fits": out, "features": F, "targets": y}


# ------------------------------------------------------------------ main grid

def main_grid(inp: Inputs, items: list[str] | None = None, seed: int = config.SEED_BOOTSTRAP) -> dict:
    """Correlations of every score with both targets, vs. baselines, with paired bootstrap tests."""
    items = items or inp.items
    idx = stats.boot_indices(len(items), seed=seed)
    bl = fit_baselines(inp, items)
    targets = bl["targets"]
    boots, rows, brows = {}, [], []
    for (tname, bname), fit in bl["fits"].items():
        r = stats.correlation_with_ci(fit["pred"].loc[items], targets[tname], idx)
        boots[("baseline", bname, tname)] = r.pop("_rho_boot")
        brows.append({"target": tname, "baseline": bname, **r,
                      "cv_rho_mean": fit["rho_repeats"].mean(), "cv_rho_sd": fit["rho_repeats"].std()})
    for (m, meth, c) in SCORE_KEYS:
        s = inp.score(m, meth, c).loc[items]
        for t in TARGETS:
            ok = s.notna() & targets[t].notna()
            if ok.sum() < len(items):  # incomplete data: no paired bootstrap possible on the shared indices
                rows.append({"model": m, "method": meth, "condition": c, "target": t, "n": int(ok.sum()),
                             "rho": np.nan})
                continue
            r = stats.correlation_with_ci(s, targets[t], idx)
            boots[(m, meth, c, t)] = r.pop("_rho_boot")
            row = {"model": m, "method": meth, "condition": c, "target": t, **r}
            d = stats.paired_difference(boots[(m, meth, c, t)], boots[("baseline", "premise", t)],
                                        r["rho"], _brho(brows, t, "premise"))
            row.update({f"vs_base_{k}": v for k, v in d.items()})
            if t == "linguist":
                d2 = stats.paired_difference(boots[(m, meth, c, t)], boots[("baseline", "premise+hyp", t)],
                                             r["rho"], _brho(brows, t, "premise+hyp"))
                row.update({f"vs_pairbase_{k}": v for k, v in d2.items()})
            rows.append(row)
    grid = pd.DataFrame(rows)
    ok = grid.vs_base_p_one_sided.notna()
    grid.loc[ok, "vs_base_p_holm"] = stats.holm(grid.loc[ok, "vs_base_p_one_sided"])
    ok2 = grid.get("vs_pairbase_p_one_sided", pd.Series(dtype=float)).notna()
    if ok2.any():
        grid.loc[ok2, "vs_pairbase_p_holm"] = stats.holm(grid.loc[ok2, "vs_pairbase_p_one_sided"])
    grid["beats_baseline"] = grid.vs_base_p_holm < 0.05
    return {"grid": grid, "baselines": pd.DataFrame(brows), "boots": boots, "idx": idx, "items": items,
            "baseline_fits": bl}


def _brho(brows, t, b):
    return next(r["rho"] for r in brows if r["target"] == t and r["baseline"] == b)


# ------------------------------------------------------------------ humans

def human_reliability(inp: Inputs) -> dict:
    return ratings.reliability_summary(inp.ratings_long)


def human_ceiling(inp: Inputs) -> pd.DataFrame:
    """Apples-to-apples: for each rater i, rho(rater_i, mean of others) vs rho(model, mean of others)."""
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items)
    if w.shape[0] < 2:
        return pd.DataFrame()
    rows = []
    # rho(rater_i, mean of the others) for EVERY rater; the ceiling is their average (same in every row below)
    rest = {r: w.drop(index=r).mean(axis=0) for r in w.index}
    human_vs_rest = {r: sps.spearmanr(w.loc[r], rest[r]).statistic for r in w.index}
    for k in SCORE_KEYS:
        s = inp.score(*k)
        model_vs_rest = [sps.spearmanr(s, rest[r]).statistic for r in w.index]
        rows.append({"model": k[0], "method": k[1], "condition": k[2],
                     "model_vs_rest": float(np.mean(model_vs_rest)),
                     "rater_vs_rest": float(np.mean(list(human_vs_rest.values()))),
                     "n_raters": int(w.shape[0])})
    df = pd.DataFrame(rows)
    df["pct_of_ceiling"] = df.model_vs_rest / df.rater_vs_rest
    return df


def ceiling_value(ceiling: pd.DataFrame) -> float:
    """The human ceiling: AVERAGE over all raters of rho(rater_i, mean of the other raters).
    human_ceiling() stores that same average in every row of `rater_vs_rest`; take the mean to make it explicit."""
    vals = ceiling.rater_vs_rest.unique()
    assert len(vals) == 1, "rater_vs_rest should be one averaged value"
    return float(vals[0])


def scale_validity(inp: Inputs) -> dict:
    df = pd.DataFrame({"rating": inp.human, "group": inp.sample.group})
    rng = np.random.default_rng(config.SEED_BOOTSTRAP)
    rows = []
    for g, sub in df.groupby("group"):
        v = sub.rating.to_numpy()
        bm = v[rng.integers(0, len(v), (config.N_BOOT, len(v)))].mean(axis=1)
        rows.append({"group": g, "group_name": config.GROUP_NAMES[g], "n": len(v), "mean_rating": v.mean(),
                     "lo": np.quantile(bm, 0.025), "hi": np.quantile(bm, 0.975), "sd": v.std(ddof=1)})
    jt = stats.jonckheere_terpstra(df.rating, df.group)
    return {"by_group": pd.DataFrame(rows), "jt": jt,
            "spearman_rating_vs_group": sps.spearmanr(df.rating, df.group).statistic}


# ------------------------------------------------------------------ 2x2

def condition_by_target(res: dict) -> pd.DataFrame:
    """Predicted: premise-only scores track OUR ratings better (d_human > 0) and paired scores
    track the LINGUISTS better (d_ling > 0). CIs from the shared bootstrap."""
    b, g = res["boots"], res["grid"].set_index(["model", "method", "condition", "target"])
    rows = []
    for m in config.MODELS:
        for meth in config.METHODS:
            keys = [(m, meth, c, t) for c in config.CONDITIONS for t in TARGETS]
            if not all(k in b for k in keys):
                continue
            dh = b[(m, meth, "premise", "human")] - b[(m, meth, "paired", "human")]
            dl = b[(m, meth, "paired", "linguist")] - b[(m, meth, "premise", "linguist")]
            est_h = g.loc[(m, meth, "premise", "human"), "rho"] - g.loc[(m, meth, "paired", "human"), "rho"]
            est_l = g.loc[(m, meth, "paired", "linguist"), "rho"] - g.loc[(m, meth, "premise", "linguist"), "rho"]
            row = {"model": m, "method": meth}
            for c in config.CONDITIONS:
                for t in TARGETS:
                    row[f"rho_{c}_{t}"] = g.loc[(m, meth, c, t), "rho"]
            for name, est, bb in [("d_human", est_h, dh), ("d_ling", est_l, dl), ("interaction", est_h + est_l, dh + dl)]:
                lo, hi = stats.ci(bb)
                row.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ rating vs entropy

def reading_category(n_readings: float, max_p: float) -> str:
    if n_readings <= 1:
        return "single reading"
    if max_p >= 0.9:
        return "dominant (max p >= .9)"
    if max_p <= 0.6:
        return "balanced (max p <= .6)"
    return "intermediate"


CATEGORY_ORDER = ["single reading", "dominant (max p >= .9)", "intermediate", "balanced (max p <= .6)"]


def rating_vs_entropy(inp: Inputs) -> dict:
    rows, cats = [], []
    for m in config.MODELS:
        for c in config.CONDITIONS:
            r, e = inp.score(m, "rating", c), inp.score(m, "entropy", c)
            ok = r.notna() & e.notna()
            rows.append({"model": m, "condition": c, "spearman_rating_entropy": sps.spearmanr(r[ok], e[ok]).statistic})
        nr, mp = inp.score(m, "entropy", "premise", "n_readings"), inp.score(m, "entropy", "premise", "max_p")
        cat = pd.Series([reading_category(a, b) for a, b in zip(nr, mp)], index=inp.items)
        df = pd.DataFrame({"category": cat, "human": inp.human, "model_rating": inp.score(m, "rating", "premise"),
                           "model_entropy": inp.score(m, "entropy", "premise")})
        g = df.groupby("category").agg(n=("human", "size"), human_mean=("human", "mean"),
                                       model_rating_mean=("model_rating", "mean"),
                                       model_entropy_mean=("model_entropy", "mean")).reindex(CATEGORY_ORDER)
        g["model"] = m
        cats.append(g.reset_index())
    return {"correlations": pd.DataFrame(rows), "by_category": pd.concat(cats, ignore_index=True)}


def illustrative_items(inp: Inputs, k: int = 3) -> pd.DataFrame:
    """Items where the models' premise-entropy answers agree on 'dominant' vs 'balanced'."""
    mp = pd.concat([inp.score(m, "entropy", "premise", "max_p") for m in config.MODELS], axis=1).mean(axis=1)
    nr = pd.concat([inp.score(m, "entropy", "premise", "n_readings") for m in config.MODELS], axis=1).min(axis=1)
    rating = pd.concat([inp.score(m, "rating", "premise") for m in config.MODELS], axis=1).mean(axis=1)
    ent = pd.concat([inp.score(m, "entropy", "premise") for m in config.MODELS], axis=1).mean(axis=1)
    df = pd.DataFrame({"premise": inp.sample.premise, "group": inp.sample.group, "human_mean": inp.human,
                       "llm_rating_mean": rating, "llm_entropy_mean": ent, "mean_max_p": mp, "min_n_readings": nr})
    amb = df[df.min_n_readings >= 2]
    dom = amb.sort_values("mean_max_p", ascending=False).head(k).assign(kind="dominant reading")
    bal = amb.sort_values("mean_max_p").head(k).assign(kind="balanced readings")
    return pd.concat([dom, bal]).reset_index()


# ------------------------------------------------------------------ runs, types, errors

def run_agreement(inp: Inputs) -> pd.DataFrame:
    import krippendorff
    rows = []
    sl = inp.scores_long[inp.scores_long.method == "rating"]
    for (m, c), g in sl.groupby(["model", "condition"]):
        w = g.pivot(index="run", columns="item_id", values="score").reindex(columns=inp.items)
        pairs = [sps.spearmanr(w.loc[a], w.loc[b], nan_policy="omit").statistic
                 for a, b in itertools.combinations(w.index, 2)]
        rows.append({"model": m, "condition": c, "n_runs": int(w.shape[0]),
                     "mean_pairwise_spearman": float(np.mean(pairs)) if pairs else np.nan,
                     "krippendorff_alpha_ordinal": float(krippendorff.alpha(w.to_numpy(float), level_of_measurement="ordinal"))
                     if w.shape[0] > 1 else np.nan,
                     "exact_agreement_all_runs": float((w.nunique(axis=0) == 1).mean())})
    return pd.DataFrame(rows)


def by_type(inp: Inputs, min_n: int = 15) -> pd.DataFrame:
    if inp.types is None:
        return pd.DataFrame()
    rows = []
    for t in config.TYPE_LABELS:
        ids = inp.types[inp.types == t].index
        row = {"type": t, "n": len(ids), "human_mean": inp.human.loc[ids].mean(),
               "linguist_mean": inp.ling.loc[ids].mean(), "small_n": len(ids) < min_n}
        for m in config.MODELS:
            s = inp.score(m, "rating", "premise").loc[ids]
            row[f"rho_{m}"] = sps.spearmanr(s, inp.human.loc[ids]).statistic if len(ids) >= 5 else np.nan
            row[f"llm_rating_{m}"] = s.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def error_analysis(inp: Inputs, k: int = 10) -> pd.DataFrame:
    """Items where the models' premise-only ratings and the human mean disagree most (percentile ranks)."""
    hp = inp.human.rank(pct=True)
    diffs = pd.concat([inp.score(m, "rating", "premise").rank(pct=True) - hp for m in config.MODELS], axis=1)
    df = pd.DataFrame({"premise": inp.sample.premise, "group": inp.sample.group, "human_mean": inp.human,
                       "linguist": inp.ling, "rank_diff_mean": diffs.mean(axis=1),
                       "models_agree_on_direction": (np.sign(diffs).nunique(axis=1) == 1)})
    if inp.types is not None:
        df["type"] = inp.types
    for m in config.MODELS:
        df[f"rating_{m}"] = inp.score(m, "rating", "premise")
    over = df.sort_values("rank_diff_mean", ascending=False).head(k).assign(direction="models > humans")
    under = df.sort_values("rank_diff_mean").head(k).assign(direction="humans > models")
    return pd.concat([over, under]).reset_index()


def sensitivity(inp: Inputs, full: dict) -> dict:
    """Rerun the main grid on premise_flag=True items plus all of group 0 (drops unflagged group-2 fill)."""
    keep = inp.sample[(inp.sample.premise_flag.astype(bool)) | (inp.sample.group == 0)].index.tolist()
    sub = main_grid(inp, items=keep, seed=config.SEED_BOOTSTRAP + 1)
    a = full["grid"].set_index(["model", "method", "condition", "target"])
    b = sub["grid"].set_index(["model", "method", "condition", "target"])
    cmp = pd.DataFrame({"rho_full": a.rho, "rho_subset": b.rho,
                        "diff_vs_base_full": a.vs_base_diff, "diff_vs_base_subset": b.vs_base_diff,
                        "beats_full": a.beats_baseline, "beats_subset": b.beats_baseline}).reset_index()
    cmp["conclusion_changed"] = (cmp.beats_full != cmp.beats_subset) | (np.sign(cmp.diff_vs_base_full) != np.sign(cmp.diff_vs_base_subset))
    return {"n_items": len(keep), "n_by_group": inp.sample.loc[keep].group.value_counts().sort_index().to_dict(),
            "comparison": cmp, "grid": sub["grid"], "baselines": sub["baselines"]}


# ------------------------------------------------------------------ robustness of the human target
# Inter-rater agreement on graded premise ambiguity is low, so we check that conclusions about the human
# target do not hinge on how the four raters are combined. All four raters stay in the PRIMARY analysis.

def _rho_ci(x, y, idx) -> tuple[float, float, float, np.ndarray]:
    """Spearman rho with a percentile CI (Spearman only; cheaper than correlation_with_ci)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = stats.spearman_boot(x, y, idx)
    lo, hi = stats.ci(b)
    return float(sps.spearmanr(x, y).statistic), lo, hi, b


def zscored_target(inp: Inputs) -> pd.Series:
    """Standardize each rater's first ratings (mean 0, SD 1 over the 210 items), then average per item.
    Removes differences in how raters use the scale (one rater's shift, another's use of the endpoints)."""
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items).astype(float)
    z = w.sub(w.mean(axis=1), axis=0).div(w.std(axis=1, ddof=1), axis=0)
    return z.mean(axis=0)


def premise_target_variant(inp: Inputs, main: dict, target: pd.Series, variant: str) -> pd.DataFrame:
    """Premise-only scores vs. an alternative human target, as in the main grid:
    Spearman with a 95% CI, a premise baseline refitted out of fold on THIS target, and a paired bootstrap.
    For a like-for-like Holm correction, the 6 one-sided p-values replace the 6 (premise, human) p-values
    in the main 24-comparison family before adjusting."""
    items, idx = main["items"], main["idx"]
    y = target.loc[items].astype(float)
    F = main["baseline_fits"]["features"]
    fit = baseline.oof_predictions(F[baseline.PREMISE_FEATURES], y)
    b_rho, b_lo, b_hi, b_boot = _rho_ci(fit["pred"].loc[items], y, idx)
    rows = []
    for m in config.MODELS:
        for meth in config.METHODS:
            rho, lo, hi, boot = _rho_ci(inp.score(m, meth, "premise").loc[items], y, idx)
            d = stats.paired_difference(boot, b_boot, rho, b_rho)
            rows.append({"variant": variant, "model": m, "method": meth, "rho": rho, "rho_lo": lo, "rho_hi": hi,
                         "baseline_rho": b_rho, "vs_base_diff": d["diff"], "vs_base_diff_lo": d["diff_lo"],
                         "vs_base_diff_hi": d["diff_hi"], "vs_base_p_one_sided": d["p_one_sided"]})
    df = pd.DataFrame(rows)
    g = main["grid"].copy()
    key = ["model", "method"]
    sel = (g.condition == "premise") & (g.target == "human")
    g.loc[sel, "vs_base_p_one_sided"] = (g.loc[sel, key].merge(df, on=key, how="left").vs_base_p_one_sided.to_numpy())
    ok = g.vs_base_p_one_sided.notna()
    g.loc[ok, "p_holm_new"] = stats.holm(g.loc[ok, "vs_base_p_one_sided"])
    df = df.merge(g.loc[sel, key + ["p_holm_new"]].rename(columns={"p_holm_new": "vs_base_p_holm"}), on=key)
    df["beats_baseline"] = df.vs_base_p_holm < 0.05
    ref = g.loc[sel, key].merge(main["grid"].loc[sel, key + ["rho", "vs_base_diff", "beats_baseline"]], on=key)
    df = df.merge(ref.rename(columns={"rho": "rho_main", "vs_base_diff": "vs_base_diff_main",
                                      "beats_baseline": "beats_main"}), on=key)
    df["conclusion_changed"] = (df.beats_baseline != df.beats_main) | (np.sign(df.vs_base_diff) != np.sign(df.vs_base_diff_main))
    return df


def human_target_robustness(inp: Inputs, main: dict) -> pd.DataFrame:
    """(1) z-scored target; (2) leave-one-rater-out targets (mean of the other raters)."""
    parts = [premise_target_variant(inp, main, zscored_target(inp), "z-scored mean")]
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items).astype(float)
    if w.shape[0] > 2:
        for r in w.index:
            parts.append(premise_target_variant(inp, main, w.drop(index=r).mean(axis=0), f"without {r}"))
    return pd.concat(parts, ignore_index=True)


def disagreement_target(inp: Inputs, main: dict) -> dict:
    """Human disagreement as a target (ChaosNLI-style): per-item SD of the raters' first ratings.
    Because ratings pile up at 1, SD is confounded with the mean (an item everyone rates 1 has SD 0),
    so we also report the partial Spearman controlling for the human mean rating."""
    idx = main["idx"]
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items).astype(float)
    sd = w.std(axis=0, ddof=1)
    mean = inp.human.loc[inp.items]
    r_sm, r_sm_lo, r_sm_hi, b_sm = _rho_ci(sd, mean, idx)
    rows = []
    for (m, meth, c) in SCORE_KEYS:
        x = inp.score(m, meth, c)
        rho, lo, hi, b_xs = _rho_ci(x, sd, idx)
        r_xm, _, _, b_xm = _rho_ci(x, mean, idx)
        part = lambda a, b_, c_: (a - b_ * c_) / np.sqrt((1 - b_ ** 2) * (1 - c_ ** 2))
        pb = part(b_xs, b_xm, b_sm)
        plo, phi = stats.ci(pb)
        rows.append({"model": m, "method": meth, "condition": c, "rho_with_sd": rho, "lo": lo, "hi": hi,
                     "partial_rho_given_mean": float(part(rho, r_xm, r_sm)), "partial_lo": plo, "partial_hi": phi})
    return {"table": pd.DataFrame(rows), "sd": sd, "rho_sd_mean": r_sm, "rho_sd_mean_ci": (r_sm_lo, r_sm_hi),
            "rho_sd_linguist": float(sps.spearmanr(sd, inp.ling.loc[inp.items]).statistic),
            "mean_sd": float(sd.mean()), "share_sd_zero": float((sd == 0).mean())}


def agreement_comparison(inp: Inputs, main: dict) -> pd.DataFrame:
    """Model-model vs. human-human agreement: mean pairwise Spearman (shared bootstrap CIs).
    Model premise-only ratings are means of 3 runs (more reliable than one human rating), so a
    single-run comparison (run 1) is also given."""
    idx = main["idx"]
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items).astype(float)
    sl = inp.scores_long
    def run1(m):
        s = sl[(sl.model == m) & (sl.method == "rating") & (sl.condition == "premise") & (sl.run == 1)]
        return s.set_index("item_id").score.reindex(inp.items)
    sets = {"human raters (single ratings)": {r: w.loc[r] for r in w.index},
            "models: premise rating, mean of 3 runs": {m: inp.score(m, "rating", "premise") for m in config.MODELS},
            "models: premise rating, run 1 only": {m: run1(m) for m in config.MODELS},
            "models: premise entropy": {m: inp.score(m, "entropy", "premise") for m in config.MODELS}}
    rows, boots = [], {}
    for name, d in sets.items():
        pairs = list(itertools.combinations(d, 2))
        if not pairs:
            continue
        est = [sps.spearmanr(d[a], d[b], nan_policy="omit").statistic for a, b in pairs]
        bb = np.mean([stats.spearman_boot(d[a].to_numpy(float), d[b].to_numpy(float), idx) for a, b in pairs], axis=0)
        boots[name] = bb
        lo, hi = stats.ci(bb)
        rows.append({"set": name, "n_pairs": len(pairs), "mean_pairwise_rho": float(np.mean(est)), "lo": lo, "hi": hi,
                     "pairs": "; ".join(f"{a}-{b}: {e:.2f}" for (a, b), e in zip(pairs, est))})
    df = pd.DataFrame(rows)
    h = "human raters (single ratings)"
    if h in boots:
        for i, r in df.iterrows():
            if r.set != h:
                dd = boots[r.set] - boots[h]
                df.loc[i, "diff_vs_humans"] = r.mean_pairwise_rho - df.loc[df.set == h, "mean_pairwise_rho"].iloc[0]
                df.loc[i, "diff_lo"], df.loc[i, "diff_hi"] = stats.ci(dd[np.isfinite(dd)])
    return df


def floor_effect(inp: Inputs) -> dict:
    """Rating distribution (share of 1s overall and per rater): a restricted range limits any correlation."""
    L = inp.ratings_long
    dist = L.pivot_table(index="rater", columns="rating", values="item_id", aggfunc="count", fill_value=0)
    dist = dist.reindex(columns=range(1, 6), fill_value=0)
    dist.loc["all raters"] = dist.sum(axis=0)
    out = dist.div(dist.sum(axis=1), axis=0).add_prefix("share_")
    out.insert(0, "n", dist.sum(axis=1))
    out["mean"] = pd.concat([L.groupby("rater").rating.mean(), pd.Series({"all raters": L.rating.mean()})])
    out["sd"] = pd.concat([L.groupby("rater").rating.std(), pd.Series({"all raters": L.rating.std()})])
    w = ratings.wide(L).reindex(columns=inp.items)
    n_one = (w == 1).sum(axis=0)
    return {"distribution": out.reset_index().rename(columns={"index": "rater"}),
            "share_1_overall": float(out.loc["all raters", "share_1"]),
            "items_all_raters_1": int((n_one == w.notna().sum(axis=0)).sum()),
            "items_majority_1": int((n_one > w.notna().sum(axis=0) / 2).sum()),
            "items_mean_le_1_5": int((inp.human <= 1.5).sum()), "n_items": len(inp.items)}


def alpha_ci(inp: Inputs, main: dict) -> dict:
    w = ratings.wide(inp.ratings_long).reindex(columns=main["items"]).astype(float)
    if w.shape[0] < 2:
        return {}
    a, boot = ratings.alpha_ordinal_boot(w, main["idx"])
    lo, hi = stats.ci(boot)
    return {"alpha": a, "lo": lo, "hi": hi, "n_boot": int(len(boot))}


def linguist_kappa(raw_dir: Path = config.RAW_AMBIENT) -> dict:
    """Agreement between AmbiEnt's linguists (linguist_annotations.jsonl) on a pair-level BINARY label:
    did the linguist give more than one NLI label? All pairs with exactly 2 linguists. Fleiss' kappa and
    raw percent agreement, with percentile CIs from 10,000 bootstrap resamples of PAIRS (seed SEED_BOOTSTRAP,
    the convention used everywhere else). Not the same task as our ratings: binary and pair-level here,
    1-5 and premise-level there, so the two statistics are only comparable, not equivalent."""
    d = data.linguist_binary_counts(raw_dir)
    c = d[["n_ambiguous", "n_not_ambiguous"]].to_numpy()
    k = stats.fleiss_kappa(c)
    idx = stats.boot_indices(len(c))
    kb, pb = stats.fleiss_kappa_boot(c, idx)
    (lo, hi), (plo, phi) = stats.ci(kb), stats.ci(pb)
    row = {"n_pairs": len(c), "linguists_per_pair": 2, "label": "gave more than one NLI label (yes/no)",
           "fleiss_kappa": k["kappa"], "kappa_lo": lo, "kappa_hi": hi,
           "percent_agreement": 100 * k["p_obs"], "agreement_lo": 100 * plo, "agreement_hi": 100 * phi,
           "chance_agreement": 100 * k["p_chance"], "share_ambiguous_labels": k["p_categories"][0],
           "pairs_both_ambiguous": int((d.n_ambiguous == 2).sum()), "pairs_split": int((d.n_ambiguous == 1).sum()),
           "pairs_neither_ambiguous": int((d.n_ambiguous == 0).sum()), "n_boot": int(len(idx))}
    return {**row, "table": pd.DataFrame([row])}


EXPOSURE_CSV = config.ROOT / "data" / "blindness_exposure.csv"


def exposure_check(inp: Inputs) -> dict:
    """Robustness check for the blindness breach documented in docs/blindness_exposure.md: the exposed rater's
    agreement with the mean of the other raters, and with linguist agreement, on the exposed items vs. the rest.
    The other raters (never exposed) are computed on the same two subsets as a reference for how much the
    item subset alone changes these numbers. Spearman with 95% bootstrap CIs over the items of each subset."""
    if inp.mode != "final" or not EXPOSURE_CSV.exists():
        return {}
    ex = pd.read_csv(EXPOSURE_CSV)
    if ex.empty:
        return {}
    rater = ex.rater.iloc[0]
    w = ratings.wide(inp.ratings_long).reindex(columns=inp.items).astype(float)
    if rater not in w.index or len(w) < 2:
        return {}
    exposed = set(ex.item_id)
    subsets = {"exposed": [i for i in inp.items if i in exposed],
               "not exposed": [i for i in inp.items if i not in exposed]}
    ling = inp.ling.reindex(inp.items).astype(float)
    rows = []
    for r in w.index:
        rest = w.drop(index=r).mean(axis=0)
        for sub, ids in subsets.items():
            idx = stats.boot_indices(len(ids))
            x = w.loc[r, ids].to_numpy(float)
            for target, y in (("mean of other raters", rest[ids]), ("linguist agreement", ling[ids])):
                yv = y.to_numpy(float)
                rho = sps.spearmanr(x, yv).statistic
                lo, hi = stats.ci(stats.spearman_boot(x, yv, idx))
                rows.append({"rater": r, "exposed_rater": r == rater, "subset": sub, "n_items": len(ids),
                             "target": target, "rho": rho, "rho_lo": lo, "rho_hi": hi})
    timing = ex.timing.value_counts().to_dict()
    return {"rater": rater, "n_exposed": len(subsets["exposed"]), "n_not_exposed": len(subsets["not exposed"]),
            "timing": timing, "table": pd.DataFrame(rows)}


def human_summary_lines(R: dict) -> list[str]:
    """The headline human-agreement numbers as text, shared by KEY_NUMBERS.md and the notebook so both always
    print identical values. Formatting follows the one rounding rule in fmt.py (alpha, kappa and mean ratings to
    three decimals: an item-group mean of 70 x 4 ratings can end in exactly 5 at the third decimal, e.g. 1.775)."""
    ac, sc, lk = R.get("alpha_ci") or {}, R["scale"], R.get("linguist_kappa") or {}
    rel = R["reliability"]
    L = []
    if ac:
        L.append(f"Our raters: Krippendorff's alpha (ordinal; {rel['n_raters']} raters, {rel['n_items']} premises, 1-5 scale) = "
                 f"{fmt.agree(ac['alpha'])}, 95% CI {fmt.ci(ac['lo'], ac['hi'], fmt.agree)} (bootstrap over items, {ac['n_boot']} resamples)")
    if lk:
        L.append(f"AmbiEnt linguists: Fleiss' kappa ({lk['n_pairs']} pairs with exactly 2 linguists; binary: gave more than "
                 f"one NLI label) = {fmt.agree(lk['fleiss_kappa'])}, 95% CI {fmt.ci(lk['kappa_lo'], lk['kappa_hi'], fmt.agree)}; "
                 f"raw agreement {fmt.pct_value(lk['percent_agreement'])} {fmt.ci(lk['agreement_lo'], lk['agreement_hi'], fmt.pct_value)}, "
                 f"chance agreement {fmt.pct_value(lk['chance_agreement'])} (bootstrap over pairs, {lk['n_boot']} resamples)")
    L.append("Mean rating by linguist-agreement group: " + ", ".join(
        f"{r.group_name} {fmt.mean(r.mean_rating)} {fmt.ci(r.lo, r.hi, fmt.mean)}" for r in sc["by_group"].itertuples()))
    return L


# ------------------------------------------------------------------ output helpers

def _tex_escape(x):
    return str(x).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&") \
        .replace("#", r"\#").replace(">=", r"$\geq$").replace("<=", r"$\leq$")


def save_table(df: pd.DataFrame, name: str, out: Path, caption: str = "", digits: int = 2) -> None:
    """CSV (full precision) + LaTeX booktabs table (rounded) in out/tables/."""
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / f"{name}.csv", index=False)
    t = df.copy()
    for c in t.columns:
        if not pd.api.types.is_numeric_dtype(t[c]) or pd.api.types.is_bool_dtype(t[c]):
            t[c] = t[c].map(lambda v: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else _tex_escape(v))
    t.columns = [_tex_escape(c) for c in t.columns]
    fmt = {c: f"{{:.{digits}f}}" for c in t.columns if pd.api.types.is_float_dtype(t[c])}
    tex = t.style.format(fmt, na_rep="--").hide(axis="index").to_latex(
        hrules=True, caption=caption or None, label=f"tab:{name}", position="t")
    (out / "tables" / f"{name}.tex").write_text(tex, encoding="utf-8")


def run_all(mode: str, make_figures: bool = True, verbose: bool = True, reuse_cache: bool = False) -> dict:
    """Compute everything (about 3 minutes, mostly the 10k-resample Kendall bootstraps) and write outputs.
    The computed results are cached in <out>/_cache.pkl; reuse_cache=True skips recomputation
    (e.g. to re-draw figures), but only if the inputs have not changed since."""
    import hashlib
    import pickle
    inp = load_inputs(mode)
    fp = hashlib.sha256(pd.util.hash_pandas_object(pd.concat(
        [inp.human, inp.scores.score, inp.ratings_long.rating.astype(float)], ignore_index=True)).values.tobytes()
        + (b"" if inp.types is None else pd.util.hash_pandas_object(inp.types.fillna("")).values.tobytes())
        + (EXPOSURE_CSV.read_bytes() if EXPOSURE_CSV.exists() else b"")
        + ANALYSIS_VERSION.encode()).hexdigest()
    cache = inp.out / "_cache.pkl"
    if reuse_cache and cache.exists():
        with open(cache, "rb") as fh:
            R = pickle.load(fh)
        if R.get("_fingerprint") == fp:
            if make_figures:
                from . import plots
                plots.make_all(R, inp.out, watermark=(mode == "synthetic"))
            (inp.out / "KEY_NUMBERS.md").write_text(key_numbers(R), encoding="utf-8")
            return R
    out = inp.out
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    for n in inp.notes:
        say("NOTE:", n)
    R = {"inputs": inp, "mode": mode}
    say("main grid (bootstrap 10k)...")
    R["main"] = main_grid(inp)
    R["reliability"] = human_reliability(inp)
    R["ceiling"] = human_ceiling(inp)
    R["scale"] = scale_validity(inp)
    R["two_by_two"] = condition_by_target(R["main"])
    R["rve"] = rating_vs_entropy(inp)
    R["illustrative"] = illustrative_items(inp)
    R["runs"] = run_agreement(inp)
    R["types"] = by_type(inp)
    R["errors"] = error_analysis(inp)
    say("sensitivity analysis...")
    R["sensitivity"] = sensitivity(inp, R["main"])
    F, y = R["main"]["baseline_fits"]["features"], R["main"]["baseline_fits"]["targets"]
    R["feature_corr"] = baseline.feature_correlations(F, y)
    R["types_report"] = _types_report(mode)
    say("robustness of the human target...")
    R["alpha_ci"] = alpha_ci(inp, R["main"])
    R["floor"] = floor_effect(inp)
    R["robust"] = human_target_robustness(inp, R["main"])
    R["disagreement"] = disagreement_target(inp, R["main"])
    R["agreement"] = agreement_comparison(inp, R["main"])
    R["linguist_kappa"] = linguist_kappa()
    R["exposure"] = exposure_check(inp)

    # ---- tables
    g = R["main"]["grid"].copy()
    g.insert(0, "model_label", g.model.map(MODEL_LABEL))
    cols = ["model_label", "method", "condition", "target", "rho", "rho_lo", "rho_hi", "tau_b", "tau_lo", "tau_hi",
            "vs_base_diff", "vs_base_diff_lo", "vs_base_diff_hi", "vs_base_p_holm", "beats_baseline"]
    if "vs_pairbase_diff" in g:
        cols += ["vs_pairbase_diff", "vs_pairbase_p_holm"]
    save_table(g[cols], "main_correlations", out, "Spearman and Kendall tau-b of each LLM score with each target, "
               "95% bootstrap CIs, and the paired-bootstrap difference from the premise baseline (Holm-corrected).")
    save_table(R["main"]["baselines"], "baselines", out, "Surface-feature baselines (out-of-fold predictions).")
    save_table(R["feature_corr"], "feature_correlations", out, "Spearman of each surface feature with each target.")
    if len(R["ceiling"]):
        save_table(R["ceiling"], "human_ceiling", out, "Model vs. leave-one-out human mean, compared with raters.")
    rel = R["reliability"]
    save_table(pd.DataFrame(rel["rater_vs_rest"]).merge(pd.DataFrame(rel["test_retest"]), on="rater", how="outer"),
               "human_reliability", out, "Per-rater agreement with the others and test-retest on 10 repeats.")
    save_table(R["scale"]["by_group"], "scale_validity", out, "Mean human rating by AmbiEnt linguist-agreement group.")
    save_table(R["two_by_two"], "condition_by_target", out, "Condition x target: predicted differences with 95% CIs.")
    save_table(R["rve"]["by_category"], "entropy_categories", out, "Premise-only entropy reading categories.")
    save_table(R["rve"]["correlations"], "rating_vs_entropy", out, "Spearman between each model's rating and entropy scores.")
    save_table(R["runs"], "run_agreement", out, "Agreement between the 3 rating runs per model and condition.")
    if len(R["types"]):
        save_table(R["types"], "by_type", out, "Results by ambiguity type (premise-only ratings).")
    else:  # no type labels: remove by-type outputs left over from an earlier run
        for stale in [out / "tables" / "by_type.csv", out / "tables" / "by_type.tex",
                      out / "figures" / "fig_by_type.pdf", out / "figures" / "fig_by_type.png"]:
            stale.unlink(missing_ok=True)
    save_table(R["errors"], "error_analysis", out, "Largest model-human rank disagreements (premise-only ratings).")
    save_table(R["floor"]["distribution"], "rating_distribution", out, "Distribution of first ratings per rater (floor effect).")
    save_table(R["robust"].drop(columns=["vs_base_p_one_sided"]), "human_target_robustness", out,
               "Premise-only correlations with alternative human targets: z-scored mean and leave-one-rater-out.")
    save_table(R["disagreement"]["table"], "human_disagreement_target", out,
               "Correlation of LLM scores with per-item SD of human ratings (raw and partial, controlling for the mean).")
    save_table(R["agreement"], "model_vs_human_agreement", out, "Mean pairwise Spearman among models vs. among human raters.")
    save_table(R["sensitivity"]["comparison"], "sensitivity", out,
               "Sensitivity: premise-flagged items plus group 0 vs. the full sample.")
    save_table(R["linguist_kappa"]["table"], "linguist_kappa", out,
               "Agreement between AmbiEnt's two linguists per pair on a binary label (gave more than one NLI label); "
               "Fleiss' kappa and raw agreement with 95% bootstrap CIs over pairs.")
    if R["exposure"]:
        save_table(R["exposure"]["table"], "blindness_exposure_check", out,
                   "Rater agreement on the items whose premise the exposed rater saw during development vs. the other items.")
    if make_figures:
        from . import plots
        say("figures...")
        plots.make_all(R, out, watermark=(mode == "synthetic"))
    (out / "KEY_NUMBERS.md").write_text(key_numbers(R), encoding="utf-8")
    R["_fingerprint"] = fp
    with open(out / "_cache.pkl", "wb") as fh:
        pickle.dump(R, fh)
    say(f"done -> {out}")
    return R


def _types_report(mode: str) -> dict:
    """Type-labeling report (kappa, AmbiEnt-category comparison), or {} when there are no final type labels.
    Type labeling was dropped from the study, so {} is the normal case."""
    d = config.TYPES_DIR if mode == "final" else config.SYNTH / "types"
    p = d / "types_report.json"
    return json.loads(p.read_text()) if p.exists() and (d / "item_types.csv").exists() else {}


def key_numbers(R: dict) -> str:
    """One page of the numbers needed for the paper, all computed here."""
    inp, g = R["inputs"], R["main"]["grid"]
    rel, sc = R["reliability"], R["scale"]
    f2 = fmt.rho          # Spearman / Kendall / Delta / partial correlations; see fmt.py for the rounding rule
    L = []
    if R["mode"] == "synthetic":
        L += ["# ⚠️ SYNTHETIC DATA: DO NOT REPORT ANY NUMBER ON THIS PAGE", ""]
    L += [f"# Key numbers ({R['mode']} mode)", "", "## Data",
          f"- Items: {len(inp.items)} (70 per linguist-agreement group); raters: {rel['n_raters']}",
          f"- premise_flag=True: {int(inp.sample.premise_flag.sum())}; sensitivity subset: "
          f"{R['sensitivity']['n_items']} items {R['sensitivity']['n_by_group']}", "",
          "## Human ratings",
          *[f"- {x}" for x in human_summary_lines(R)],
          f"- Mean pairwise Spearman between raters: {f2(rel['mean_pairwise_spearman'])}; mean rater-vs-rest Spearman: "
          f"{f2(rel['mean_rater_vs_rest'])}",
          "- The two agreement statistics are only comparable, not equivalent: the linguists made a binary, pair-level "
          "judgment (premise + hypothesis) on all AmbiEnt pairs; our raters made a 1-5, premise-level judgment on our 210 items.",
          f"- Test-retest (10 repeats): mean Spearman {f2(np.nanmean([r['spearman'] for r in rel['test_retest']]))}, "
          f"mean exact agreement {fmt.pct(np.mean([r['exact_agreement'] for r in rel['test_retest']]))}",
          f"- Jonckheere-Terpstra trend: J* = {sc['jt']['J_star']:.2f}, one-sided permutation p = {fmt.p(sc['jt']['p_one_sided'])}",
          ""]
    ac, fl = R["alpha_ci"], R["floor"]
    fd = fl["distribution"].set_index("rater")
    L += ["## Floor effect (restricted range)",
          f"- Share of ratings = 1: {fmt.pct(fl['share_1_overall'])} overall; per rater: "
          + ", ".join(f"{r} {fmt.pct(v)}" for r, v in fd.share_1.drop("all raters").items()),
          f"- Items rated 1 by every rater: {fl['items_all_raters_1']} of {fl['n_items']}; by a majority: "
          f"{fl['items_majority_1']}; mean rating <= 1.5: {fl['items_mean_le_1_5']}", ""]
    tr = R["types_report"]
    if tr:
        L += ["## Ambiguity types",
              f"- Cohen's kappa (n = {tr.get('n_overlap', '--')}): {fmt.agree(tr.get('cohen_kappa'))}; "
              f"agreement with AmbiEnt's labels on {tr.get('ambient_overlap_n')} items: {fmt.pct(tr.get('ambient_overlap_match_rate'))}",
              f"- Counts: {tr.get('type_counts')}", ""]
    else:
        L += ["## Ambiguity types", "- Not analyzed (type labeling dropped for time; future work). "
              "The prediction that lexical ambiguity is easiest is untested.", ""]
    L += ["## Baselines (out-of-fold Spearman, 95% CI)"]
    for r in R["main"]["baselines"].itertuples():
        L.append(f"- {r.baseline} -> {TARGET_LABEL[r.target]}: rho = {f2(r.rho)} {fmt.ci(r.rho_lo, r.rho_hi)} "
                 f"(CV repeats {f2(r.cv_rho_mean)} ± {f2(r.cv_rho_sd)})")
    L += ["", "## LLM scores vs. targets (Spearman [95% CI]; Δ vs premise baseline; Holm p)", "",
          "| model | method | condition | target | rho | tau-b | Δ vs baseline | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        L.append(f"| {MODEL_LABEL[r.model]} | {r.method} | {r.condition} | {TARGET_LABEL[r.target]} | "
                 f"{f2(r.rho)} {fmt.ci(r.rho_lo, r.rho_hi)} | {f2(r.tau_b)} | {fmt.rho(r.vs_base_diff, signed=True)} | "
                 f"{fmt.p(r.vs_base_p_holm)}{' ✓' if r.beats_baseline else ''} |")
    L.append(f"\nBeats the premise baseline after Holm: {int(g.beats_baseline.sum())} of {len(g)} comparisons.")
    if "vs_pairbase_p_holm" in g:
        gl = g[g.target == "linguist"]
        L.append(f"Beats the premise+hypothesis baseline (linguist target, Holm over {len(gl)}): "
                 f"{int((gl.vs_pairbase_p_holm < 0.05).sum())} of {len(gl)}.")
    if len(R["ceiling"]):
        c = R["ceiling"]
        best = c.loc[c.model_vs_rest.idxmax()]
        L += ["", "## Human ceiling",
              f"- Average rater vs. rest: rho = {f2(ceiling_value(c))} ({int(c.n_raters.iloc[0])} raters)",
              f"- Best model score vs. the same leave-one-out means: {MODEL_LABEL[best.model]} {best.method}/{best.condition} "
              f"rho = {f2(best.model_vs_rest)} ({fmt.pct(best.pct_of_ceiling)} of the human level)"]
    rb = R["robust"]
    L += ["", "## Robustness of the human target (premise-only; Δ vs a baseline refitted on each target; Holm as in the main family)"]
    for v, sub in rb.groupby("variant", sort=False):
        L.append(f"- {v}: rho " + ", ".join(f"{MODEL_LABEL[r.model]} {r.method} {f2(r.rho)}" for r in sub.itertuples())
                 + f"; beats baseline {int(sub.beats_baseline.sum())}/{len(sub)}; conclusions changed vs. main: "
                 f"{int(sub.conclusion_changed.sum())}")
    dg = R["disagreement"]
    L += ["", "## Human disagreement (per-item SD of the ratings) as a target",
          f"- Mean SD {dg['mean_sd']:.2f}; SD = 0 for {fmt.pct(dg['share_sd_zero'])} of items; Spearman(SD, mean rating) = "
          f"{f2(dg['rho_sd_mean'])} {fmt.ci(*dg['rho_sd_mean_ci'])}; Spearman(SD, linguist agreement) = {f2(dg['rho_sd_linguist'])}"]
    for r in dg["table"].itertuples():
        L.append(f"- {MODEL_LABEL[r.model]} {r.method}/{r.condition}: rho = {f2(r.rho_with_sd)} {fmt.ci(r.lo, r.hi)}; "
                 f"partial (given mean) = {f2(r.partial_rho_given_mean)} {fmt.ci(r.partial_lo, r.partial_hi)}")
    L += ["", "## Agreement among models vs. among human raters (mean pairwise Spearman [95% CI])"]
    for r in R["agreement"].itertuples():
        extra = (f"; Δ vs humans {fmt.rho(r.diff_vs_humans, signed=True)} {fmt.ci(r.diff_lo, r.diff_hi, signed=True)}"
                 if isinstance(getattr(r, "diff_vs_humans", np.nan), float) and np.isfinite(r.diff_vs_humans) else "")
        L.append(f"- {r.set}: {f2(r.mean_pairwise_rho)} {fmt.ci(r.lo, r.hi)}{extra}")
    t2 = R["two_by_two"]
    L += ["", "## Condition x target (positive = as predicted)"]
    for r in t2.itertuples():
        L.append(f"- {MODEL_LABEL[r.model]} {r.method}: d_human = {fmt.rho(r.d_human, signed=True)} "
                 f"{fmt.ci(r.d_human_lo, r.d_human_hi, signed=True)}, "
                 f"d_ling = {fmt.rho(r.d_ling, signed=True)} {fmt.ci(r.d_ling_lo, r.d_ling_hi, signed=True)}")
    L += ["", "## Rating vs. entropy"]
    for r in R["rve"]["correlations"].itertuples():
        L.append(f"- {MODEL_LABEL[r.model]} {r.condition}: Spearman(rating, entropy) = {f2(r.spearman_rating_entropy)}")
    L += ["", "## Run-to-run agreement (3 rating runs)"]
    for r in R["runs"].itertuples():
        L.append(f"- {MODEL_LABEL[r.model]} {r.condition}: mean pairwise Spearman {f2(r.mean_pairwise_spearman)}, "
                 f"alpha {fmt.agree(r.krippendorff_alpha_ordinal)}")
    sc_cmp = R["sensitivity"]["comparison"]
    L += ["", "## Sensitivity (premise-flagged items + group 0)",
          f"- Conclusions changed for {int(sc_cmp.conclusion_changed.sum())} of {len(sc_cmp)} comparisons"
          + (": " + "; ".join(f"{MODEL_LABEL[r.model]} {r.method}/{r.condition}/{r.target}"
                              for r in sc_cmp[sc_cmp.conclusion_changed].itertuples()) if sc_cmp.conclusion_changed.any() else ".")]
    exq = R.get("exposure") or {}
    if exq:
        t = exq["table"]
        fmt_r = lambda r: f"{f2(r.rho)} [{f2(r.rho_lo)}, {f2(r.rho_hi)}]"
        L += ["", f"## Blindness exposure check ({exq['rater']}; see docs/blindness_exposure.md)",
              f"- Items whose premise {exq['rater']} saw during development: {exq['n_exposed']}; other items: "
              f"{exq['n_not_exposed']}. Timing from the rating tool: "
              + ", ".join(f"{k} {v}" for k, v in sorted(exq["timing"].items()))]
        for target in ("mean of other raters", "linguist agreement"):
            me = t[(t.rater == exq["rater"]) & (t.target == target)].set_index("subset")
            others = t[(t.rater != exq["rater"]) & (t.target == target)]
            ref = "; ".join(f"{s} {f2(g.rho.min())} to {f2(g.rho.max())}" for s, g in others.groupby("subset"))
            L.append(f"- {exq['rater']} vs {target}: exposed (n = {me.loc['exposed', 'n_items']}) "
                     f"{fmt_r(me.loc['exposed'])}; not exposed (n = {me.loc['not exposed', 'n_items']}) "
                     f"{fmt_r(me.loc['not exposed'])}. Other raters on the same subsets (range): {ref}")
    meta = inp.prompt_meta
    if len(meta):
        L += ["", "## Pasting record",
              "- Model names: " + "; ".join(f"{MODEL_LABEL.get(k, k)}: {', '.join(sorted(v.model_name.astype(str).unique()))}"
                                            for k, v in meta.groupby("model")),
              f"- Dates: {meta.date.min()} to {meta.date.max()}; {len(meta)} prompts"]
    if inp.notes:
        L += ["", "## Notes"] + [f"- {n}" for n in inp.notes]
    return "\n".join(L) + "\n"
