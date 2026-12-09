"""Statistics: bootstrap correlations, paired comparisons, Holm, Jonckheere-Terpstra.

Every bootstrap in the project uses ONE shared matrix of resample indices
(10,000 x 210, seed config.SEED_BOOTSTRAP). Using the same resamples for a
model and the baseline makes their difference a *paired* bootstrap: item
difficulty that helps or hurts both cancels out.

Kendall's tau-b is reported next to Spearman because linguist agreement takes
only three values (0/1/2), so it has very many ties, and tau-b corrects for ties
on both variables.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import config


def boot_indices(n: int, B: int = config.N_BOOT, seed: int = config.SEED_BOOTSTRAP) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def _rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / den


def spearman_boot(x, y, idx: np.ndarray) -> np.ndarray:
    """Spearman rho on every bootstrap resample (ties get average ranks, as in scipy)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return _rowwise_pearson(stats.rankdata(x[idx], axis=1), stats.rankdata(y[idx], axis=1))


def kendall_b_boot(x, y, idx: np.ndarray, chunk: int = 400) -> np.ndarray:
    """Kendall tau-b on every resample, vectorized over all item pairs.

    tau-b = sum(sign(dx) * sign(dy)) / sqrt(#pairs not tied in x * #pairs not tied in y)
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.triu_indices(idx.shape[1], k=1)
    out = np.empty(idx.shape[0])
    for s in range(0, idx.shape[0], chunk):
        xi, yi = x[idx[s:s + chunk]], y[idx[s:s + chunk]]
        dx = np.sign(xi[:, i] - xi[:, j]).astype(np.int8)
        dy = np.sign(yi[:, i] - yi[:, j]).astype(np.int8)
        num = (dx.astype(np.int32) * dy).sum(axis=1)
        den = np.sqrt((dx != 0).sum(axis=1).astype(float) * (dy != 0).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s:s + chunk] = num / den
    return out


def ci(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    b = boot[np.isfinite(boot)]
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def correlation_with_ci(x, y, idx: np.ndarray) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y).statistic
    tau = stats.kendalltau(x, y, variant="b").statistic
    rb, tb = spearman_boot(x, y, idx), kendall_b_boot(x, y, idx)
    lo, hi = ci(rb)
    tlo, thi = ci(tb)
    return {"rho": rho, "rho_lo": lo, "rho_hi": hi, "tau_b": tau, "tau_lo": tlo, "tau_hi": thi,
            "n": int(len(x)), "_rho_boot": rb}


def paired_difference(boot_a: np.ndarray, boot_b: np.ndarray, est_a: float, est_b: float) -> dict:
    """a - b on shared resamples. One-sided p for H1: a > b."""
    d = boot_a - boot_b
    d = d[np.isfinite(d)]
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = (1 + np.sum(d <= 0)) / (len(d) + 1)
    return {"diff": est_a - est_b, "diff_lo": float(lo), "diff_hi": float(hi), "p_one_sided": float(p)}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (m - rank) * p[k])
        adj[k] = min(1.0, running)
    return adj


def jonckheere_terpstra(values, groups, n_perm: int = config.N_BOOT, seed: int = config.SEED_PERM) -> dict:
    """Test for an increasing trend across ordered groups (0 < 1 < 2).

    J = sum over group pairs g < h of #(x_g < x_h) + 0.5 * #(ties). Large J = increasing.
    p is from a permutation test (group labels shuffled, seeded), so ties need no
    special formula. Also returns the standardized effect J* = (J - E[J]) / SD under permutation.
    """
    v = np.asarray(values, float)
    g = np.asarray(groups)
    levels = np.sort(np.unique(g))

    def J(labels):
        tot = 0.0
        for a_i, a in enumerate(levels):
            xa = v[labels == a]
            for b in levels[a_i + 1:]:
                xb = v[labels == b]
                diff = xb[None, :] - xa[:, None]
                tot += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        return tot

    obs = J(g)
    rng = np.random.default_rng(seed)
    perm = np.array([J(rng.permutation(g)) for _ in range(n_perm)])
    return {"J": float(obs), "J_star": float((obs - perm.mean()) / perm.std()),
            "p_one_sided": float((1 + np.sum(perm >= obs)) / (n_perm + 1)), "n_perm": n_perm}


# ------------------------------------------------------------------ Fleiss' kappa

def fleiss_kappa(counts) -> dict:
    """Fleiss' kappa for an items x categories matrix of rating COUNTS, with the same number m >= 2 of
    ratings per item (Fleiss 1971). Returns kappa, observed agreement P_bar (for m = 2: the share of items
    whose two ratings agree) and chance agreement P_e (from the pooled category proportions)."""
    c = np.asarray(counts, dtype=float)
    m = c.sum(axis=1)
    if not np.all(m == m[0]) or m[0] < 2:
        raise ValueError("every item needs the same number (>= 2) of ratings")
    m = m[0]
    p_i = ((c ** 2).sum(axis=1) - m) / (m * (m - 1))      # agreeing rater pairs / all rater pairs, per item
    p_bar = p_i.mean()
    p_j = c.sum(axis=0) / c.sum()
    p_e = (p_j ** 2).sum()
    return {"kappa": (p_bar - p_e) / (1 - p_e), "p_obs": p_bar, "p_chance": p_e, "p_categories": p_j}


def fleiss_kappa_boot(counts, idx: np.ndarray, chunk: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Fleiss' kappa and observed agreement on every bootstrap resample of ITEMS (rows of idx).
    Exact: each resample's sums are (item multiplicities) @ (per-item quantities)."""
    c = np.asarray(counts, dtype=float)
    m = c.sum(axis=1)[0]
    p_i = ((c ** 2).sum(axis=1) - m) / (m * (m - 1))
    n = len(c)
    kap, pobs = np.empty(len(idx)), np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        blk = idx[s:s + chunk]
        w = np.zeros((len(blk), n))
        np.add.at(w, (np.repeat(np.arange(len(blk)), n), blk.ravel()), 1.0)   # how often each item was drawn
        pb = w @ p_i / n
        pj = (w @ c) / (n * m)
        pe = (pj ** 2).sum(axis=1)
        kap[s:s + chunk], pobs[s:s + chunk] = (pb - pe) / (1 - pe), pb
    return kap, pobs
