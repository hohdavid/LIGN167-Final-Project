"""Surface-feature baseline: can cheap features of the text predict ambiguity?

What the baseline is
--------------------
A plain linear regression that predicts a human ambiguity score from a few
surface features of the sentence, none of which requires understanding it:

  * ``len``    : number of word tokens (longer sentences have more room for
                 attachment and scope ambiguity);
  * ``zipf``   : mean word frequency on the Zipf scale (wordfreq; about 1 = very
                 rare, 7 = "the"). Frequent words tend to be polysemous;
  * ``senses`` : mean number of WordNet synsets (dictionary senses) per CONTENT
                 word. A direct proxy for lexical ambiguity.

Tokenization (documented because the features depend on it)
-------------------------------------------------------------
Lowercase the text and take every match of ``[a-z]+(?:'[a-z]+)?``: runs of
letters, optionally with one apostrophe part, so "don't" and "Maria's" stay
one token. Punctuation and digits are dropped. "Content words" are tokens not
in NLTK's English stopword list. A word unknown to wordfreq gets Zipf 0, and a
word with no WordNet synsets counts as 0 senses (both are rare here).

Two baselines
-------------
* PREMISE baseline (3 features of the premise): used for both human targets.
* PREMISE + HYPOTHESIS baseline (the same 3 features for the hypothesis, plus
  the content-word overlap between the two (Jaccard), a classic surface cue
  in NLI): used for the linguist-agreement target only, because the paired
  LLM condition also sees the hypothesis, so the baseline gets it too.

Why out-of-fold predictions
---------------------------
The LLMs are never fitted to our human data: they produce scores "blind". A
regression fitted and evaluated on the same 210 items would get an unfair
advantage (it has seen the answers). So we use 10-fold cross-validation:
every item's prediction comes from a model that was fitted on the other 90%
of items and never saw it. The fold split is random, so we repeat it with 20
different seeds and average each item's out-of-fold predictions; the spread
of rho across repeats is reported too. Features are standardized inside each
training fold (a Pipeline), so no information leaks from the held-out fold.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
PREMISE_FEATURES = ["p_len", "p_zipf", "p_senses"]
PAIR_FEATURES = PREMISE_FEATURES + ["h_len", "h_zipf", "h_senses", "ph_overlap"]


def _nltk():
    import nltk
    if str(config.NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(config.NLTK_DIR))
    from nltk.corpus import stopwords, wordnet
    return set(stopwords.words("english")), wordnet


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def sentence_features(text: str, stop: set, wn) -> dict:
    from wordfreq import zipf_frequency
    toks = tokenize(text)
    content = [t for t in toks if t not in stop]
    return {
        "len": len(toks),
        "zipf": float(np.mean([zipf_frequency(t, "en") for t in toks])) if toks else 0.0,
        "senses": float(np.mean([len(wn.synsets(t)) for t in content])) if content else 0.0,
        "_content": set(content),
    }


def features(sample: pd.DataFrame) -> pd.DataFrame:
    stop, wn = _nltk()
    rows = []
    for r in sample.itertuples():
        p = sentence_features(r.premise, stop, wn)
        h = sentence_features(r.hypothesis, stop, wn)
        union = p["_content"] | h["_content"]
        rows.append({"item_id": r.item_id, "p_len": p["len"], "p_zipf": p["zipf"], "p_senses": p["senses"],
                     "h_len": h["len"], "h_zipf": h["zipf"], "h_senses": h["senses"],
                     "ph_overlap": len(p["_content"] & h["_content"]) / len(union) if union else 0.0})
    return pd.DataFrame(rows).set_index("item_id")


def oof_predictions(X: pd.DataFrame, y: pd.Series, seed: int = config.SEED_CV,
                    folds: int = config.CV_FOLDS, repeats: int = config.CV_REPEATS) -> dict:
    """Repeated K-fold out-of-fold predictions. Returns {'pred': Series, 'rho_repeats': array}."""
    X, y = X.loc[y.index], y.astype(float)
    preds = np.zeros((repeats, len(y)))
    rhos = []
    for r in range(repeats):
        kf = KFold(n_splits=folds, shuffle=True, random_state=seed + r)
        for tr, te in kf.split(X):
            model = make_pipeline(StandardScaler(), LinearRegression())
            model.fit(X.iloc[tr], y.iloc[tr])
            preds[r, te] = model.predict(X.iloc[te])
        rhos.append(stats.spearmanr(preds[r], y).statistic)
    full = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    coefs = pd.Series(full[-1].coef_, index=X.columns, name="std_coef")
    return {"pred": pd.Series(preds.mean(axis=0), index=y.index, name="baseline_pred"),
            "rho_repeats": np.array(rhos), "coef_full_fit": coefs}


def feature_correlations(F: pd.DataFrame, targets: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for tname, y in targets.items():
        for c in F.columns:
            res = stats.spearmanr(F.loc[y.index, c], y)
            rows.append({"target": tname, "feature": c, "spearman": res.statistic, "p": res.pvalue})
    return pd.DataFrame(rows)
