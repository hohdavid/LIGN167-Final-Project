"""One rounding rule for every number shown in the notebook and in results/KEY_NUMBERS.md.

    Spearman rho, Kendall tau, differences in rho (Delta) and partial correlations   2 decimals
    Krippendorff's alpha, Fleiss' and Cohen's kappa                                   3 decimals
    mean ratings (1-5 scale)                                                          3 decimals
    p-values                                                                          3 decimals ("< 0.001" below that)
    shares                                                                            percentages, 1 decimal

Quantities the rule does not cover (entropy in bits, SDs, test statistics, probabilities, counts) are
left as they were. A value that rounds to zero is printed without a sign ("0.00", never "-0.00").
"""
from __future__ import annotations

import math

import pandas as pd


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _fixed(x, d: int, signed: bool = False) -> str:
    if _missing(x):
        return "NaN"
    s = f"{float(x):.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"
    return ("+" + s) if signed and float(s) > 0 else s


def rho(x, signed: bool = False) -> str:
    """Spearman rho, Kendall tau, a difference in rho (Delta), a partial correlation."""
    return _fixed(x, 2, signed)


def agree(x) -> str:
    """Krippendorff's alpha, Fleiss' or Cohen's kappa."""
    return _fixed(x, 3)


def mean(x) -> str:
    """A mean rating on the 1-5 scale."""
    return _fixed(x, 3)


def p(x) -> str:
    if _missing(x):
        return "NaN"
    return "< 0.001" if float(x) < 0.0005 else f"{float(x):.3f}"


def pct(share) -> str:
    """A share (0-1), written as a percentage."""
    return "NaN" if _missing(share) else f"{100 * float(share):.1f}%"


def pct_value(percent) -> str:
    """A number that is already a percentage (0-100)."""
    return "NaN" if _missing(percent) else f"{float(percent):.1f}%"


def ci(lo, hi, f=rho, signed: bool = False) -> str:
    if f is rho:
        return f"[{rho(lo, signed)}, {rho(hi, signed)}]"
    return f"[{f(lo)}, {f(hi)}]"


KIND = {"rho": rho, "agree": agree, "mean": mean, "p": p, "pct": pct}

# Column name -> kind, for every numeric column the notebook displays. Columns not listed keep pandas' format.
COLUMNS = {
    **dict.fromkeys([
        "rho", "rho_lo", "rho_hi", "tau_b", "cv_rho_mean", "cv_rho_sd",
        "vs_base_diff", "vs_base_diff_lo", "vs_base_diff_hi", "vs_pairbase_diff", "vs_pairbase_diff_lo", "vs_pairbase_diff_hi",
        "spearman_vs_rest", "spearman", "model_vs_rest", "rater_vs_rest", "min_rho", "max_rho", "baseline_rho",
        "rho_main", "rho_with_sd", "partial_rho_given_mean", "partial_lo", "partial_hi", "mean_pairwise_rho",
        "diff_vs_humans", "diff_lo", "diff_hi", "d_human", "d_human_lo", "d_human_hi", "d_ling", "d_ling_lo",
        "d_ling_hi", "spearman_rating_entropy", "mean_pairwise_spearman", "rho_full", "rho_subset",
        "diff_vs_base_full", "diff_vs_base_subset", "Spearman with our ratings", "Spearman with linguist agreement"], "rho"),
    **dict.fromkeys(["krippendorff_alpha_ordinal", "cohen_kappa", "fleiss_kappa"], "agree"),
    **dict.fromkeys(["vs_base_p", "vs_base_p_holm", "vs_pairbase_p", "vs_pairbase_p_holm", "p_one_sided"], "p"),
    **dict.fromkeys(["mean_rating", "human_mean", "model_rating_mean", "llm_rating_mean",
                     "rating_opus-5.5", "rating_sonnet-5.5", "rating_gemini"], "mean"),
    **dict.fromkeys(["share_1", "share_2", "share_3", "share_4", "share_5", "exact_agreement", "within_one",
                     "temporary_chat", "pct_of_ceiling", "exact_agreement_all_runs",
                     "share at floor (rating 1 / entropy 0)"], "pct"),
}


def table(df: pd.DataFrame, **kinds: str) -> pd.DataFrame:
    """A copy of df for display, with every known numeric column formatted by the rule.
    kinds overrides the kind of a column by name (e.g. lo="mean" where lo/hi are a CI on a mean rating)."""
    out = df.copy()
    for c in out.columns:
        kind = kinds.get(str(c), COLUMNS.get(str(c)))
        if kind and pd.api.types.is_numeric_dtype(out[c]) and not pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].map(KIND[kind])
    return out
