"""Figures for the paper: ACL single-column width (7.7 cm = 3.03 in), 7 pt text,
colorblind-safe palette (validated with the dataviz skill's checker: blue / orange
/ aqua pass CVD separation). Model identity is ALWAYS color + marker shape, so
nothing depends on color alone (print, colorblind readers). Saved as PDF + PNG.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import config  # noqa: E402
from .analysis import CATEGORY_ORDER, MODEL_LABEL, ceiling_value  # noqa: E402

COL_W = 3.03
MODEL_COLOR = {"opus-5.5": "#257de0", "sonnet-5.5": "#f47230", "gemini": "#00b894"}
MODEL_MARKER = {"opus-5.5": "o", "sonnet-5.5": "s", "gemini": "^"}
INK, MUTED, GRID = "#1d2330", "#6b7380", "#e3e6ea"
ROW_LABEL = {("rating", "premise"): "Rating, premise", ("rating", "paired"): "Rating, paired",
             ("entropy", "premise"): "Entropy, premise", ("entropy", "paired"): "Entropy, paired"}


def style() -> None:
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 150, "legend.frameon": False})


def _save(fig, out: Path, name: str, watermark: bool) -> None:
    if watermark:
        fig.text(0.5, 0.5, "SYNTHETIC", rotation=30, ha="center", va="center", fontsize=26,
                 color="#d62728", alpha=0.18, weight="bold")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _rowwise(handles, ncol):
    """matplotlib fills legends column by column; reorder so they read row by row."""
    rows = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    return [r[c] for c in range(ncol) for r in rows if c < len(r)]


def _model_handles(hollow_note: bool = True):
    h = [Line2D([], [], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], ls="none", ms=4.5, label=MODEL_LABEL[m])
         for m in config.MODELS]
    if hollow_note:
        h += [Line2D([], [], color=MUTED, marker="o", ls="none", ms=4.5, label="premise-only"),
              Line2D([], [], color=MUTED, marker="o", mfc="white", ls="none", ms=4.5, label="paired")]
    return h


def fig_main(R: dict, out: Path, watermark: bool) -> None:
    g = R["main"]["grid"].set_index(["model", "method", "condition", "target"])
    bl = R["main"]["baselines"].set_index(["target", "baseline"])
    rows = list(ROW_LABEL)
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.5), sharex=True)
    for ax, t in zip(axes, ["human", "linguist"]):
        for i, (meth, cond) in enumerate(rows):
            for k, m in enumerate(config.MODELS):
                if (m, meth, cond, t) not in g.index or np.isnan(g.loc[(m, meth, cond, t), "rho"]):
                    continue
                r = g.loc[(m, meth, cond, t)]
                y = i + (k - 1) * 0.22
                ax.plot([r.rho_lo, r.rho_hi], [y, y], color=MODEL_COLOR[m], lw=1)
                ax.plot(r.rho, y, marker=MODEL_MARKER[m], color=MODEL_COLOR[m], ms=4,
                        mfc=MODEL_COLOR[m] if cond == "premise" else "white", mew=1)
        b = bl.loc[(t, "premise")]
        ax.axvspan(b.rho_lo, b.rho_hi, color="#9c9c9c", alpha=0.15, lw=0)
        ax.axvline(b.rho, color="#6b6b6b", ls="--", lw=0.8)
        if t == "linguist" and (t, "premise+hyp") in bl.index:
            ax.axvline(bl.loc[(t, "premise+hyp")].rho, color="#6b6b6b", ls=":", lw=1.0)
        if t == "human" and len(R["ceiling"]):
            ax.axvline(ceiling_value(R["ceiling"]), color=INK, lw=0.9)  # average over ALL raters
        ax.set_yticks(range(len(rows)), [ROW_LABEL[r] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.set_title(f"Target: {'our mean rating' if t == 'human' else 'linguist agreement (0-2)'}", loc="left")
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, lw=0.6)
    axes[-1].set_xlabel("Spearman ρ with target (95% bootstrap CI)")
    refs = [Line2D([], [], color="#6b6b6b", ls="--", lw=0.8, label="premise baseline (band: CI)"),
            Line2D([], [], color="#6b6b6b", ls=":", lw=1.0, label="premise+hyp baseline"),
            Line2D([], [], color=INK, lw=0.9, label="human ceiling (rater vs. rest)")]
    fig.tight_layout(h_pad=0.8)
    fig.legend(handles=_rowwise(_model_handles() + refs, 3)[:8], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.02), handletextpad=0.3, columnspacing=0.8, handlelength=1.6)
    _save(fig, out, "fig_main_correlations", watermark)


def fig_scale_validity(R: dict, out: Path, watermark: bool) -> None:
    inp, sv = R["inputs"], R["scale"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    rng = np.random.default_rng(0)
    for gr in (0, 1, 2):
        v = inp.human[inp.sample.group == gr]
        ax.scatter(gr + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color="#9c9c9c", alpha=0.5, lw=0)
    bg = sv["by_group"]
    ax.errorbar(bg.group, bg.mean_rating, yerr=[bg.mean_rating - bg.lo, bg.hi - bg.mean_rating], fmt="o-",
                color=INK, ms=4, lw=1.2, capsize=2)
    for r in bg.itertuples():
        ax.text(r.group + 0.24, r.mean_rating, f"{r.mean_rating:.2f}", va="center", fontsize=6.5)
    ax.set_xticks([0, 1, 2], ["unambiguous\n(0 of 2)", "mixed\n(1 of 2)", "ambiguous\n(2 of 2)"])
    ax.set_xlabel("AmbiEnt linguists who marked the pair ambiguous")
    ax.set_ylabel("Our mean rating (1-5)")
    ax.set_ylim(0.8, 5.2)
    jt = sv["jt"]
    ax.set_title(f"Jonckheere-Terpstra J* = {jt['J_star']:.1f}, p = {max(jt['p_one_sided'], 1 / (jt['n_perm'] + 1)):.4f}"
                 f" (one-sided)", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, out, "fig_scale_validity", watermark)


def fig_condition_by_target(R: dict, out: Path, watermark: bool) -> None:
    t = R["two_by_two"]
    if not len(t):
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    labels = []
    for i, r in enumerate(t.itertuples()):
        labels.append(f"{MODEL_LABEL[r.model]}, {r.method}")
        for dy, name, mfc in [(-0.15, "d_human", None), (0.15, "d_ling", "white")]:
            est, lo, hi = getattr(r, name), getattr(r, f"{name}_lo"), getattr(r, f"{name}_hi")
            ax.plot([lo, hi], [i + dy, i + dy], color=MODEL_COLOR[r.model], lw=1)
            ax.plot(est, i + dy, marker="o" if name == "d_human" else "D", ms=3.8, color=MODEL_COLOR[r.model],
                    mfc=mfc or MODEL_COLOR[r.model])
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.6)
    ax.set_xlabel("Difference in Spearman ρ (95% CI); > 0 = as predicted")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="none", ms=4,
                              label="ours: ρ(premise) − ρ(paired)"),
                       Line2D([], [], color=MUTED, marker="D", mfc="white", ls="none", ms=4,
                              label="linguists: ρ(paired) − ρ(premise)")],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1)
    fig.tight_layout()
    _save(fig, out, "fig_condition_by_target", watermark)


CAT_STYLE = {"single reading": dict(marker=".", color="#b5b5b5", s=6),
             "dominant (max p >= .9)": dict(marker="^", color="#1d2330", s=10, facecolors="none"),
             "intermediate": dict(marker="o", color="#8a8a8a", s=5),
             "balanced (max p <= .6)": dict(marker="o", color="#1d2330", s=10)}


def fig_entropy_vs_rating(R: dict, out: Path, watermark: bool) -> None:
    from .analysis import reading_category
    inp = R["inputs"]
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.9), sharex=True, sharey=True)
    for ax, m in zip(axes, config.MODELS):
        x, y = inp.score(m, "rating", "premise"), inp.score(m, "entropy", "premise")
        nr, mp = inp.score(m, "entropy", "premise", "n_readings"), inp.score(m, "entropy", "premise", "max_p")
        cat = pd.Series([reading_category(a, b) for a, b in zip(nr, mp)], index=inp.items)
        jit = np.random.default_rng(1).uniform(-0.06, 0.06, len(x))
        for c in CATEGORY_ORDER:
            sel = cat == c
            st = dict(CAT_STYLE[c])
            fc = st.pop("facecolors", None)
            ax.scatter(x[sel] + jit[sel], y[sel], lw=0.6, label=c.replace(">=", "≥").replace("<=", "≤"), **st,
                       **({"facecolors": fc} if fc else {}))
        ax.set_title(MODEL_LABEL[m], loc="left", color=MODEL_COLOR[m])
        ax.set_ylabel("Entropy (bits)")
    axes[-1].set_xlabel("Rating (mean of 3 runs), premise-only")
    fig.tight_layout(h_pad=0.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=6, handletextpad=0.1,
               columnspacing=0.8)
    _save(fig, out, "fig_entropy_vs_rating", watermark)


def fig_distributions(R: dict, out: Path, watermark: bool) -> None:
    inp = R["inputs"]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.5), sharey="row")
    for i, meth in enumerate(config.METHODS):
        bins = np.arange(5 / 6, 5.2, 1 / 3) if meth == "rating" else np.arange(0, 2.45, 0.2)
        for j, cond in enumerate(config.CONDITIONS):
            ax = axes[i, j]
            for m in config.MODELS:
                ax.hist(inp.score(m, meth, cond).dropna(), bins=bins, histtype="step", color=MODEL_COLOR[m], lw=1)
            ax.set_title(ROW_LABEL[(meth, cond)], loc="left")
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel("Items")
    axes[1, 0].set_xlabel("Entropy (bits)")
    axes[1, 1].set_xlabel("Label entropy (bits)")
    axes[0, 0].set_xlabel("Rating")
    axes[0, 1].set_xlabel("Rating")
    fig.legend(handles=[Line2D([], [], color=MODEL_COLOR[m], label=MODEL_LABEL[m]) for m in config.MODELS],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    _save(fig, out, "fig_score_distributions", watermark)


def fig_by_type(R: dict, out: Path, watermark: bool) -> None:
    t = R["types"]
    inp = R["inputs"]
    if not len(t):
        return
    t = t[t.n > 0].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL_W, 0.3 * len(t) + 0.8))
    rng = np.random.default_rng(config.SEED_BOOTSTRAP)
    for i, r in enumerate(t.itertuples()):
        v = inp.human[inp.types == r.type].to_numpy()
        bm = v[rng.integers(0, len(v), (2000, len(v)))].mean(axis=1)
        ax.plot(np.quantile(bm, [0.025, 0.975]), [i, i], color=INK, lw=1)
        ax.plot(r.human_mean, i, "o", color=INK, ms=4.5)
        for k, m in enumerate(config.MODELS):
            ax.plot(t.loc[i, f"llm_rating_{m}"], i + (k - 1) * 0.16, MODEL_MARKER[m], color=MODEL_COLOR[m], ms=3.5,
                    mfc="white")
        ax.text(5.35, i, f"n={r.n}", va="center", fontsize=6, color=MUTED)
    ax.set_yticks(range(len(t)), t.type)
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(1, 5.3)
    ax.set_xlabel("Mean rating (premise-only)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", ls="none", ms=4.5, label="humans (95% CI)")]
              + [Line2D([], [], color=MODEL_COLOR[m], marker=MODEL_MARKER[m], mfc="white", ls="none", ms=4,
                        label=MODEL_LABEL[m]) for m in config.MODELS],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout()
    _save(fig, out, "fig_by_type", watermark)


def make_all(R: dict, out: Path, watermark: bool = False) -> None:
    style()
    for f in (fig_main, fig_scale_validity, fig_condition_by_target, fig_entropy_vs_rating, fig_distributions,
              fig_by_type):
        f(R, out, watermark)
