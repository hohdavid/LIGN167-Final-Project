import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from ambig import baseline, stats


def test_vectorized_correlations_match_scipy():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 3, 60).astype(float)          # heavy ties, like linguist agreement
    y = x + rng.normal(0, 1, 60).round(1)
    idx = stats.boot_indices(60, B=25, seed=1)
    rb, tb = stats.spearman_boot(x, y, idx), stats.kendall_b_boot(x, y, idx, chunk=7)
    for k in range(25):
        assert rb[k] == pytest.approx(sps.spearmanr(x[idx[k]], y[idx[k]]).statistic)
        assert tb[k] == pytest.approx(sps.kendalltau(x[idx[k]], y[idx[k]], variant="b").statistic)


def test_bootstrap_is_reproducible():
    assert (stats.boot_indices(50, 100) == stats.boot_indices(50, 100)).all()


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03, 0.5])
    assert adj.tolist() == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_jonckheere_detects_trend():
    g = np.repeat([0, 1, 2], 30)
    up = g + np.random.default_rng(3).normal(0, 1, 90)
    assert stats.jonckheere_terpstra(up, g, n_perm=2000)["p_one_sided"] < 0.01
    flat = np.random.default_rng(4).normal(0, 1, 90)
    assert stats.jonckheere_terpstra(flat, g, n_perm=2000)["p_one_sided"] > 0.05


def test_oof_predictions_never_see_their_item():
    # if the target is pure noise, out-of-fold predictions should not correlate with it,
    # whereas in-sample fitted values would (overfitting with 7 features on 40 items)
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(40, 7)), index=[f"q{i}" for i in range(40)])
    y = pd.Series(rng.normal(size=40), index=X.index)
    oof = baseline.oof_predictions(X, y, repeats=5)
    assert sps.spearmanr(oof["pred"], y).statistic < 0.3



def test_alpha_ordinal_boot_matches_krippendorff_package():
    import krippendorff
    from ambig import ratings
    rng = np.random.default_rng(0)
    w = pd.DataFrame(rng.integers(1, 6, (4, 60)).astype(float))
    w.iloc[0, 3] = np.nan                                             # a missing rating is handled
    resample = rng.integers(0, 60, 60)
    full, boot = ratings.alpha_ordinal_boot(w, np.vstack([np.arange(60), resample]))
    assert full == pytest.approx(krippendorff.alpha(w.to_numpy(), level_of_measurement="ordinal"))
    assert boot[0] == pytest.approx(full)                             # identity resample
    assert boot[1] == pytest.approx(krippendorff.alpha(w.iloc[:, resample].to_numpy(), level_of_measurement="ordinal"))


def test_fleiss_kappa_hand_example():
    # 4 items, 2 raters, binary: agree on items 1-3, disagree on item 4.
    # P_bar = 3/4; pooled proportions: ambiguous 3/8, not 5/8 -> P_e = 9/64 + 25/64 = 34/64
    # kappa = (48/64 - 34/64) / (30/64) = 14/30
    counts = [[2, 0], [0, 2], [0, 2], [1, 1]]
    k = stats.fleiss_kappa(counts)
    assert k["p_obs"] == pytest.approx(0.75)
    assert k["p_chance"] == pytest.approx(34 / 64)
    assert k["kappa"] == pytest.approx(14 / 30)
    with pytest.raises(ValueError):
        stats.fleiss_kappa([[2, 0], [1, 2]])     # unequal number of ratings per item


def test_fleiss_kappa_matches_krippendorff_identity():
    """With 2 raters and no missing data, Fleiss' kappa (= Scott's pi) and Krippendorff's nominal alpha
    satisfy 1 - alpha = (1 - kappa) * (n - 1) / n, where n = 2 * items is the number of ratings."""
    import krippendorff
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 300)
    b = np.where(rng.random(300) < 0.7, a, rng.integers(0, 2, 300))
    counts = np.stack([(a == 1).astype(int) + (b == 1), (a == 0).astype(int) + (b == 0)], axis=1)
    k = stats.fleiss_kappa(counts)["kappa"]
    alpha = krippendorff.alpha(reliability_data=np.stack([a, b]).astype(float), level_of_measurement="nominal")
    n = 2 * 300
    assert 1 - alpha == pytest.approx((1 - k) * (n - 1) / n)


def test_fleiss_kappa_boot_is_exact():
    rng = np.random.default_rng(5)
    amb = rng.integers(0, 3, 80)
    counts = np.stack([amb, 2 - amb], axis=1)
    idx = stats.boot_indices(80, B=30, seed=11)
    idx[0] = np.arange(80)                                    # identity resample = full data
    kap, pobs = stats.fleiss_kappa_boot(counts, idx, chunk=7)
    for b in range(30):
        ref = stats.fleiss_kappa(counts[idx[b]])
        assert kap[b] == pytest.approx(ref["kappa"]) and pobs[b] == pytest.approx(ref["p_obs"])
    assert kap[0] == pytest.approx(stats.fleiss_kappa(counts)["kappa"])
