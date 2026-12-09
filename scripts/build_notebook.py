"""Generate notebook.ipynb (annotated end-to-end walkthrough) with nbformat.

    python scripts/build_notebook.py
    AMBIG_MODE=synthetic jupyter nbconvert --to notebook --execute --inplace notebook.ipynb   # development
    jupyter nbconvert --to notebook --execute --inplace notebook.ipynb                       # final (default)

The notebook imports everything from src/ and reads saved data only. Edit
this script, not the .ipynb, so the notebook stays reproducible.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =============================================================================== title
md(r"""
# Graded ambiguity: do LLM judgments track human judgments?

**LIGN 167 final project, group 17.** Can large language models produce *graded* ambiguity judgments that correlate with human graded judgments, and do they beat a surface-feature baseline?

This notebook is the annotated walkthrough of the whole pipeline. It imports all code from `src/ambig/`, reads only saved data (no APIs: every model output was pasted by hand from chat apps), and computes every number and figure it shows. Each design choice is explained where it is first used.
""")

md(r"""
## How to run on real data

**Files that must exist** (the next cell checks them):

| File | Made by |
|---|---|
| `data/sample_210.csv` | `python scripts/build_sample.py` (already in the repo) |
| `data/human_ratings/item_means.csv`, `ratings_long.csv`, `reliability.json` | `python scripts/merge_ratings.py` (after saving every rater's pasted block in `data/human_ratings/raw/`) |
| `data/llm_outputs/item_scores.csv`, `item_scores_long.csv`, `prompt_meta.csv` | `python scripts/ingest_pasted.py` (paste-station exports in `data/llm_outputs/raw/`) |

**Commands, in order** (from the repo root, with the virtual environment active):

```bash
python scripts/merge_ratings.py            # 1. human ratings  -> item means + reliability
python scripts/ingest_pasted.py            # 2. pasted LLM replies -> per-item scores
python scripts/run_analysis.py --mode final            # 3. optional: tables/figures without the notebook
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb   # 4. this notebook
```

Ambiguity-type labels are **not** needed: type labeling was dropped (§6). Every type-dependent part is skipped when `data/types/item_types.csv` does not exist.

The notebook runs in **final** mode by default and refuses synthetic data. For development, set the environment variable `AMBIG_MODE=synthetic`: outputs then go to `results/_synthetic/`, every figure is watermarked SYNTHETIC, and premise text is hidden (one of us is also a rater and must stay blind).
""")

code(r"""
import os, sys, json, math
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "src"))

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from ambig import analysis, baseline, config, data, examples, ingest, prompts, stats

MODE = os.environ.get("AMBIG_MODE", "final")
assert MODE in ("final", "synthetic")
pd.set_option("display.precision", 3, "display.max_colwidth", 90, "display.width", 160)

base = config.DATA if MODE == "final" else config.SYNTH
needed = {
    "sample": config.SAMPLE_CSV,
    "human item means": (config.HUMAN_OUT if MODE == "final" else base / "human_ratings") / "item_means.csv",
    "human ratings (long)": (config.HUMAN_OUT if MODE == "final" else base / "human_ratings") / "ratings_long.csv",
    "type labels (dropped; not needed)": (config.TYPES_DIR if MODE == "final" else base / "types") / "item_types.csv",
    "LLM scores": (config.LLM_OUT if MODE == "final" else base / "llm_outputs") / "item_scores.csv",
    "LLM per-run scores": (config.LLM_OUT if MODE == "final" else base / "llm_outputs") / "item_scores_long.csv",
    "prompt metadata": (config.LLM_OUT if MODE == "final" else base / "llm_outputs") / "prompt_meta.csv",
}
for k, p in needed.items():
    status = "OK " if p.exists() else ("absent" if "not needed" in k else "MISSING")
    print(f"{status:7s}  {k:34s} {p.relative_to(config.ROOT)}")
if MODE == "synthetic":
    display(Markdown("## ⚠️ SYNTHETIC MODE: every number below is fake. Do not report anything from this run."))

def hide_text(df):
    # Premise text is shown only in final mode (a rater must stay blind during development).
    if MODE != "final" and "premise" in df:
        df = df.assign(premise="[hidden in synthetic mode]")
    return df

def fig(name):
    display(Image(filename=str(OUT / "figures" / f"{name}.png"), width=480))
""")

md(r"""
Everything is computed once by `analysis.run_all`: about 3 minutes, mostly the 10,000-resample Kendall bootstraps. Results are cached in `results/_cache.pkl` and reused only if the input data are unchanged. The same call writes every table (`results/tables/*.csv` and booktabs `.tex`), every figure (`results/figures/*.pdf/png`) and `results/KEY_NUMBERS.md`.
""")

code(r"""
R = analysis.run_all(MODE, reuse_cache=True)
OUT = R["inputs"].out
inp = R["inputs"]
for n in inp.notes:
    print("NOTE:", n)
""")

# =============================================================================== 1. motivation
md(r"""
## 1. Motivation and the TA's comments

Prior work mostly treats ambiguity as **binary**: a sentence (or NLI pair) either is ambiguous or is not. Readers, however, experience ambiguity as **graded**: some sentences have a second reading that hardly anyone would pick, while others are genuinely torn between readings. We ask whether LLMs can reproduce that gradation.

Where each comment from the proposal feedback is addressed:

| TA comment | Where |
|---|---|
| A mathematical model of graded ambiguity: entropy of the reading distribution, e.g. P(A\|S)=0.99, P(B\|S)=0.01 | §2 (examples), §7 (the ENTROPY method), §12 (rating vs. entropy) |
| "Can you provide motivating examples of continuous ambiguity?" | §2 |
| "Be clear how you are differing from Liu et al. (2023)" | §3 |
| "I assume Liu et al. were testing fine-tuned NLI models?" | §3 (both: prompted LMs *and* fine-tuned NLI models) |
| "Why two methods? Do you predict some a priori difference?" | §7 and the written prediction in §12 |
| "Human judgments are for the premise-hypothesis pair? The entailment could be unambiguous even if the premise is ambiguous" | §4 (filter), §7 (two conditions), §11 (condition × target) |
""")

# =============================================================================== 2. examples
md(r"""
## 2. Motivating examples of continuous ambiguity

These four sentences are the worked examples our raters saw in the rating tool, with the same anchors (they are also in the LLM prompts). They were written for this project; none of their key phrases occurs in AmbiEnt. The reading probabilities are **our illustrative guesses**, not measurements. They show what the entropy view adds:

* "bank" is *technically* ambiguous, but one reading dominates, so the entropy is low;
* "Flying planes can be dangerous" is balanced between two readings, so the entropy is 1 bit, the maximum for two readings.

A binary label calls both sentences simply "ambiguous".
""")
code(r"""
display(examples.examples_table())
print("The TA's example, P(A|S)=0.99 and P(B|S)=0.01: entropy =",
      round(examples.entropy_bits([0.99, 0.01]), 3), "bits (vs. 1 bit for a 50/50 split)")
""")

# =============================================================================== 3. Liu et al.
md(r"""
## 3. How this project differs from Liu et al. (2023)

*We checked every statement below against the text of the EMNLP 2023 paper (pages 790–807).*

**What Liu et al. did.**

* **The data set.** AmbiEnt has 1,645 NLI examples: 142 curated by the authors, plus examples generated by InstructGPT and filtered for likely ambiguity with a multilabel RoBERTa model. University-level linguistics students labeled the generated examples, two per example, giving each a **label set** plus a disambiguating rewrite per label (§2.3); a third expert (an author) validated and consolidated the annotations. "Ambiguous" means "more than one label" (§2). By design, only ambiguities that *affect the NLI label* count (footnote 3).
* **Pretrained LMs, prompted rather than fine-tuned (§4).** They tested LLaMa, GPT-3, FLAN-T5, InstructGPT, ChatGPT and GPT-4 with three tests: generating disambiguations (EDIT-F1 and human-judged correctness, where GPT-4 was judged correct 32% of the time vs. 89.7% crowdworker agreement with AmbiEnt), true/false questions about possible interpretations, and continuation likelihoods (KL ranking). These tests use only the ambiguous examples, and the outcomes are **binary/categorical** (correct or incorrect).
* **Fine-tuned NLI models (§5).** They tested RoBERTa-large models fine-tuned on existing NLI data with label variation (UNLI regression, AmbiNLI, distribution distillation, multilabel MNLI/ChaosNLI, multilabel WANLI, a classifier over label sets), mapped to **label sets** and scored by exact match and F1. So, to answer the TA's question: **both** kinds of model, prompted LMs and fine-tuned NLI models.
* **Human label variation (§3).** Nine crowdworkers each gave a single label to ambiguous examples. Their disagreement on an ambiguous example was largely resolved once it was disambiguated. This is variation in *labels*, not a judgment of *how* ambiguous a sentence is.

**What we do differently.**

1. **Graded human targets.** We collect new 1–5 ratings of how ambiguous each premise is. We also use the *pre-validation* linguist annotations as a 3-level graded signal (0, 1 or 2 linguists marked the pair ambiguous), instead of the consolidated binary label set.
2. **Graded model scores, compared by correlation.** Current chat LLMs give a 1–5 rating, or a distribution over readings that we turn into an entropy. Liu et al. never compare model scores with graded human judgments of ambiguity.
3. **A surface-feature baseline** that the LLMs must beat, evaluated out of fold.
4. **Premise-only vs. paired conditions** to separate "the sentence is ambiguous" from "the ambiguity changes the entailment label" (AmbiEnt's definition, and the TA's point).
""")

# =============================================================================== 4. data
md(r"""
## 4. Data: from AmbiEnt's linguist annotations to 210 items

Source: `AmbiEnt/linguist_annotations.jsonl` (2,020 pre-validation pairs; fields `id`, `premise`, `hypothesis`, `worker_ids`, `annotations`, `disambiguations`) and `AmbiEnt/ambient_full.jsonl` (the final benchmark; fields include `premise_ambiguous` and `hypothesis_ambiguous`), copied into `data/raw/ambient/` with the commit recorded.

An annotation is a label set such as `entailment|neutral`. An annotator marked a pair **ambiguous** iff the set has more than one label. **Linguist agreement** is the number of the two annotators who did so: 0 = unambiguous, 1 = mixed, 2 = ambiguous. Pairs with 1 or 3 annotators are excluded so that the scale is always "out of 2".

The proposal described the 2,020 pairs as roughly half unambiguous, 39% mixed and 11% ambiguous. The cell below recomputes these shares, and the candidate counts after each filter.
""")
code(r"""
pool, stage_counts = data.build_pool()
display(stage_counts)
two = stage_counts.loc["1_exactly_two_annotators", [0, 1, 2]]
print("Share of 2-annotator pairs by agreement (0/1/2):", (two / two.sum()).round(3).to_dict())
""")
md(r"""
**Filters, and one deviation from the proposal.** The proposal said: keep pairs where the *premise* is ambiguous, one pair per premise, and only items retained in the final validated benchmark. The linguist file does not record *where* the ambiguity is. Only the final benchmark has a `premise_ambiguous` flag, which the authors added during validation. The strict filter turned out to be unusable:
""")
code(r"""
ling, final = data.load_linguist(), data.load_final()
retained = ling[ling.n_annotators == 2].merge(final, on="ambient_id")
strict = retained[retained.premise_flag].groupby("linguist_agreement").size()
print("Retained 2-annotator pairs with premise_ambiguous=True, by group:", strict.to_dict())
print("Group-0 pairs under the strict filter that the validators flagged as premise-ambiguous:",
      f"{int(strict.get(0, 0))} of {int(strict.get(0, 0))} (by construction, all of them)")
""")
md(r"""
The strict filter leaves fewer than 70 group-2 items. Its group 0 would also consist *entirely* of premises that the validators called ambiguous even though neither linguist did, which is an odd "unambiguous" group. **We therefore relaxed the premise filter** (we kept the "retained in the final benchmark" filter):

1. exactly two annotators; retained in the final benchmark;
2. **drop pairs flagged `hypothesis_ambiguous`**, so the ambiguity (if any) is not located in the hypothesis. This is what matters for a premise-only rating, and it addresses the TA's premise-vs-pair comment;
3. one pair per premise (seeded random choice).

**Sampling.** 70 per group (seed 167). In groups 1 and 2 we sampled `premise_ambiguous=True` items first and filled the rest from unflagged items; group 0 is a simple random sample. The 210 items were then shuffled and given opaque ids `q001`–`q210`, so an id says nothing about its group. Every item keeps a `premise_flag` column, used in the sensitivity analysis (§16).
""")
code(r"""
s = inp.sample
display(pd.crosstab(s.group, s.sampled_as, margins=True))
display(pd.crosstab(s.group, s.premise_flag, margins=True))
""")

# =============================================================================== 5. humans
md(r"""
## 5. Human ratings

**The tool** (`tools/rate.html`) is one self-contained HTML file that raters open by double-click:

* Raters see the **premise only**, with no hypotheses, labels or group information, on a 1–5 scale with written anchors and the worked examples of §2.
* The item order is shuffled with a seed derived from the rater's name.
* **10 items reappear later without warning** (220 screens), to measure test-retest consistency.
* An item's score is the **mean of the raters' first ratings**.
* Results come back as a checksummed text block; `scripts/merge_ratings.py` verifies the checksum and recomputes each rater's expected order.
* Raters are anonymized as R1, R2, …; the name mapping is kept out of the repository.

**Reliability** below: Krippendorff's α (ordinal), Spearman ρ between every pair of raters, each rater's ρ with the mean of the *other* raters, and test-retest on the 10 repeats.
""")
code(r"""
rel = R["reliability"]
print(f"{rel['n_raters']} raters x {rel['n_items']} items; Krippendorff alpha (ordinal) = {rel['krippendorff_alpha_ordinal']:.3f}; "
      f"mean pairwise Spearman = {rel['mean_pairwise_spearman']:.3f}")
display(pd.DataFrame(rel["rater_vs_rest"]).merge(pd.DataFrame(rel["test_retest"]), on="rater"))
""")
md(r"""
### Low agreement between raters is a finding, not a data error

On our data, raters agree only weakly on *how* ambiguous a premise is, even though each rater is fairly consistent with themselves on the repeated items. We read this as a result: **graded judgments of premise ambiguity are highly subjective**, at least for AmbiEnt's short, mostly LLM-generated premises. It fits Liu et al.'s observation (their §3) that ambiguity shows up as disagreement between annotators.

**All four raters stay in the primary analysis.** We make no post-hoc exclusions. §10 checks that no single rater, and no rater's way of using the scale, drives the conclusions.

Two things to keep in mind:

* **α has a bootstrap CI** (10,000 resamples of items, the same index matrix as every other statistic). By Krippendorff's own guidance, α ≥ .667 is the minimum for tentative conclusions and α ≥ .8 for firm ones.
* **AmbiEnt's linguists for reference.** Next to our α we print Fleiss' κ for AmbiEnt's own linguists: every pair annotated by exactly two linguists, with a binary label per linguist ("gave more than one NLI label"), and a bootstrap CI over pairs. The tasks differ (binary and pair-level for the linguists; 1–5 and premise-level for us; all AmbiEnt pairs vs. our 210 items), so the two numbers are only **comparable**, not equivalent.
* **Floor effect.** On our data, ratings pile up at 1, and raters differ in how they use the scale (the table below gives the share of each rating per rater). When most items sit at the bottom of the scale, the *range* left for ranking is narrow. This restricted range is a likely cause of the low correlations between raters, and it also limits how high any model can correlate with the human mean.
""")
code(r"""
ac, fl = R["alpha_ci"], R["floor"]
for line in analysis.human_summary_lines(R)[:-1]:      # the same lines as in KEY_NUMBERS.md
    print(line)
if ac:
    print("Our alpha's CI is " + ("below .667: too low even for tentative conclusions about the raters' shared scale."
                                  if ac["hi"] < 0.667 else "at or above .667 at its upper end."))
print(f"Share of ratings = 1: {fl['share_1_overall']:.0%} overall. Items rated 1 by every rater: {fl['items_all_raters_1']} of "
      f"{fl['n_items']}; by a majority of raters: {fl['items_majority_1']}; human mean <= 1.5: {fl['items_mean_le_1_5']}")
display(fl["distribution"])
""")
md(r"""
**Scale validity.** If our 1–5 scale measures the same thing as AmbiEnt's linguists, mean ratings should rise from the unambiguous to the mixed to the ambiguous group (the proposal's first predicted outcome). We test for this ordered trend with the **Jonckheere–Terpstra** test, with a seeded permutation p-value (10,000 permutations) so that ties need no special formula.
""")
code(r"""
print(analysis.human_summary_lines(R)[-1])               # the same line as in KEY_NUMBERS.md
display(R["scale"]["by_group"])
jt = R["scale"]["jt"]
print(f"Jonckheere-Terpstra: J = {jt['J']:.0f}, standardized J* = {jt['J_star']:.2f}, one-sided p = {jt['p_one_sided']:.4f} "
      f"(smallest possible with {jt['n_perm']} permutations: {1 / (jt['n_perm'] + 1):.4f})")
fig("fig_scale_validity")
""")

# =============================================================================== 6. types
md(r"""
## 6. Ambiguity types: dropped

The proposal planned to label each item's ambiguity type (lexical, syntactic, …) and to test whether **lexical ambiguity is the easiest to detect**, for humans and models alike. AmbiEnt's own type labels cover only 100 examples, so this would have meant labeling all 210 items ourselves, with a second labeler for agreement. **We dropped this for time, so the lexical-is-easiest prediction is left untested** (see §17, §18).

The code for it remains: a labeling tool, guidelines, Cohen's κ, and a comparison with AmbiEnt's categories. If final labels exist (`data/types/item_types.csv`), the cell below and §14 show them. Otherwise they are skipped.
""")
code(r"""
tr = R["types_report"]
if inp.types is None or not tr:
    print("No type labels: by-type results, types in the error analysis and the AmbiEnt-category comparison are skipped.")
else:
    print({k: tr.get(k) for k in ["n_overlap", "cohen_kappa", "percent_agreement", "n_adjudicated",
                                  "ambient_overlap_n", "ambient_overlap_match_rate"]})
    cats = pd.Series([c["category"] for c in data.read_jsonl(config.RAW_AMBIENT / "category_annotations.jsonl")])
    amb = cats.str.split(", ").explode().replace({"figurative": "other", "coreference": "coreferential"}).value_counts()
    display(pd.concat([pd.Series(tr["type_counts"], name="ours (n)"),
                       (amb / len(cats)).rename("AmbiEnt's 100 annotated examples (share)")], axis=1))
""")

# =============================================================================== 7. LLM scoring
md(r"""
## 7. LLM scoring by manual pasting

**Models.** Claude Opus 5.5 and Claude Sonnet 5.5 (claude.ai), and Gemini 4 Hydrogen (Gemini app). The exact model name shown in each app was recorded with every prompt (table below). **Cost: $0, and no APIs.** Every prompt was pasted by hand into a fresh chat following `docs/pasting_protocol.md`, and every reply was pasted back into `tools/paste_station.html`, which validates it on the spot.

**Chat setup.** Every prompt got a new chat with memory off. For Claude this was a *temporary* chat. For Gemini it was a *regular* chat, with memory and personalization turned off and the model fixed to 4 Hydrogen, because Gemini's temporary chat only offers "Auto" model routing, which would not let us control which model answered. The `chat_setup` column below records this per model and comes from the project settings (`config.CHAT_SETUP`). The paste station's "Temporary chat" box stayed checked for the Gemini prompts, so the recorded `temporary_chat` value for Gemini does **not** reflect the actual setup (regular chats, memory and personalization off). We left the pasted data unchanged.

**Two conditions** (the TA's premise-vs-pair point):

* **premise-only**: the model sees exactly what our raters saw; compared mainly with *our* ratings;
* **paired**: premise + hypothesis, and the question is whether the hypothesis follows under one reading of the premise but not another; compared mainly with *linguist agreement*.

The full 2 × 2 (each condition × each target) is in §11.

**Two methods, each in its own chat:**

1. **RATING 1–5**, with the same anchors and examples the human raters saw. 3 runs; the score is the mean.
2. **ENTROPY** (the TA's suggestion). The model lists the distinct plausible readings with probabilities (at most 5 readings of at most 15 words each, so a 70-item answer fits in one reply). The score is the Shannon entropy in bits, after renormalizing the probabilities to sum to 1. In the paired condition each reading also carries the NLI label of the hypothesis under that reading, and the main score is the entropy of the **label** distribution (two readings with the same label count as one outcome): this is the "does the label change?" quantity the linguists judged. 1 run.

**Why entropy replaces the proposal's yes/no method.** The proposal asked "can this be understood in more than one way?" several times and used the proportion of "yes". With a handful of manual runs, that proportion can take only a few values, too coarse to rank 210 items, and more runs multiply the manual pasting:
""")
code(r"""
for k in (3, 5, 10):
    n_prompts = k * len(config.CONDITIONS) * (210 // config.CHUNK_SIZE) * len(config.MODELS)
    print(f"{k:2d} yes/no runs -> possible scores {sorted({round(i / k, 2) for i in range(k + 1)})}  "
          f"({n_prompts} extra prompts to paste across the 3 models)")
d = prompts.design([f"q{i:03d}" for i in range(1, 211)])
print(f"Our design: {len(d)} prompts in total ({len(d) // len(config.MODELS)} per model)")
""")
md(r"""
**A priori difference between the methods (the TA's question).** A rating compresses the *number* of readings, how plausible they are, and the rater's own threshold into one number on a bounded scale. Entropy separates "a second reading exists" from "the readings compete". We therefore expect entropy to distinguish *dominant-reading* items from *balanced* ones better than ratings do, while ratings may track our 1–5 human ratings more closely because they use the same anchors. The formal prediction is written in §12, before its results.

**Chunks and order.** Each run shuffles the 210 items with a recorded seed and splits them into 3 chunks of 70, one per prompt: 2 conditions × 4 runs × 3 chunks = 24 prompts per model. The seed depends on condition, method and run but **not on the model**, so all three models see identical chunks; context effects within a chunk are the same for every model. Prompts demand a JSON array keyed by the opaque ids.
""")
code(r"""
meta = inp.prompt_meta
display(meta.groupby("model").agg(prompts=("pid", "size"), model_names=("model_name", lambda x: sorted(set(map(str, x)))),
                                  first_date=("date", "min"), last_date=("date", "max"),
                                  multi_part_replies=("n_parts", lambda x: int((x > 1).sum())),
                                  chat_setup=("chat_setup", "first"),
                                  temporary_chat=("temporary_chat", lambda x: float((x == True).mean()))))  # noqa: E712
""")

# =============================================================================== 8. baseline
md(r"""
## 8. The surface-feature baseline

The LLMs must beat a cheap baseline that does not understand the text: a **linear regression** on surface features (`src/ambig/baseline.py` documents every detail):

* **token count:** longer sentences have more room for attachment and scope ambiguity;
* **mean Zipf word frequency** (wordfreq): frequent words tend to have many senses;
* **mean WordNet synsets per content word** (NLTK; stopwords excluded): a direct proxy for lexical ambiguity.

Tokenization: the text is lowercased and every `[a-z]+(?:'[a-z]+)?` match is a token (so "don't" stays one token; punctuation and digits are dropped).

**Out-of-fold evaluation.** The LLMs never see our human data, so a regression fitted and scored on the same items would have an unfair advantage. Instead, every item's prediction comes from a model fitted on the other 90% of items (10-fold cross-validation), repeated over 20 random fold splits and averaged. The regression is fitted separately for each target.

**Second baseline (linguist target).** The paired LLM condition sees the hypothesis, so for linguist agreement we also report a premise + hypothesis baseline: the same three features for the hypothesis, plus the content-word overlap (Jaccard) between premise and hypothesis.
""")
code(r"""
display(R["main"]["baselines"][["target", "baseline", "rho", "rho_lo", "rho_hi", "tau_b", "cv_rho_mean", "cv_rho_sd"]])
fc = R["feature_corr"].pivot(index="feature", columns="target", values="spearman")
display(fc.rename(columns={"human": "Spearman with our ratings", "linguist": "Spearman with linguist agreement"}))
""")

# =============================================================================== 9. main results
md(r"""
## 9. Main results: LLM scores vs. human targets

For each model × method × condition × target, we report:

* **Spearman ρ**, and **Kendall's τ-b**, because linguist agreement has only three values and therefore heavy ties, which τ-b corrects for;
* **95% bootstrap CIs** from 10,000 resamples of items. One shared, seeded index matrix is used for *every* statistic.

**How to read these results.** Because human agreement is low (§5), the human-rating target is noisy. Two consequences:

* For that target, the **reference line is the human ceiling** (the average rater's agreement with the others, the solid line in the top panel; §10), not ρ = 1. A model at the ceiling agrees with the raters as well as they agree with each other.
* The **cleaner test** is the paired condition against **linguist agreement** (bottom panel, and §11). That target comes from trained annotators with an explicit criterion (does a second reading change the NLI label?), and it is independent of our raters.

**"Beats the baseline"** is a **paired bootstrap**: on each resample we compute ρ(model) − ρ(baseline), so item-level difficulty cancels. The one-sided p-value is the share of resamples with a difference ≤ 0, and it is Holm-corrected across all 24 comparisons. With 10,000 resamples the smallest attainable p-value is limited, as the cell shows.
""")
code(r"""
g = R["main"]["grid"]
cols = ["model", "method", "condition", "target", "rho", "rho_lo", "rho_hi", "tau_b", "vs_base_diff",
        "vs_base_diff_lo", "vs_base_diff_hi", "vs_base_p_holm", "beats_baseline"]
display(g[cols].sort_values(["target", "condition", "method", "model"]))
n = len(g)
print(f"Smallest attainable one-sided p = 1/(B+1) = {1 / (config.N_BOOT + 1):.5f}; after Holm over {n}: {n / (config.N_BOOT + 1):.4f}")
print(f"Beat the premise baseline (Holm p < .05): {int(g.beats_baseline.sum())} of {n}")
if "vs_pairbase_p_holm" in g:
    gl = g[g.target == "linguist"]
    print(f"Beat the premise+hypothesis baseline (linguist target, Holm over {len(gl)}): {int((gl.vs_pairbase_p_holm < .05).sum())} of {len(gl)}")
fig("fig_main_correlations")
""")

# =============================================================================== 10. ceiling + robustness
md(r"""
## 10. The human ceiling and the robustness of the human target

### 10.1 Human ceiling: the reference line for model performance

The **human ceiling** is how well one rater agrees with the others: for each rater *i*, ρ(rater *i*, mean of the other raters), averaged over **all** raters. To compare like with like, each model score is correlated with *the same* leave-one-out means and averaged in the same way. (Correlating the model with the full mean would favor the model: the full mean of *k* raters is less noisy than the mean of *k* − 1.) With agreement this low, a model *can* exceed the ceiling: it would then agree with the average rater better than raters agree with one another.
""")
code(r"""
c = R["ceiling"]
if len(c):
    print(f"Human ceiling (average rater vs. rest over {int(c.n_raters.iloc[0])} raters): rho = {analysis.ceiling_value(c):.3f}")
    print(f"Model scores at or above the ceiling: {int((c.pct_of_ceiling >= 1).sum())} of {len(c)}")
    display(c.sort_values("model_vs_rest", ascending=False))
else:
    print("Need at least 2 raters.")
""")
md(r"""
### 10.2–10.3 Do the conclusions depend on how the raters are combined?

We rerun the main **premise-only** correlations with the human target (3 models × 2 methods) on alternative targets:

* **10.2 z-scored mean.** Each rater's ratings are standardized (mean 0, SD 1) before averaging. This removes differences in scale use: one rater shifting everything up, another using mainly the endpoints.
* **10.3 Leave one rater out.** The target is the mean of the other three raters, once for each rater.

For each target, the out-of-fold premise baseline is **refitted on that target**, and the paired bootstrap uses the same resamples as the main grid. For a like-for-like Holm correction, the six new p-values replace the six (premise-only, our ratings) p-values in the main 24-comparison family. `conclusion_changed` flags any change in whether the model beats the baseline, or in the sign of its difference from the baseline.
""")
code(r"""
rb = R["robust"]
summary = rb.groupby("variant", sort=False).agg(min_rho=("rho", "min"), max_rho=("rho", "max"),
                                               baseline_rho=("baseline_rho", "first"),
                                               beats_baseline=("beats_baseline", "sum"), conclusions_changed=("conclusion_changed", "sum"))
display(summary)
print(f"Conclusions changed in {int(rb.conclusion_changed.sum())} of {len(rb)} (variant x model x method) comparisons.")
display(rb[["variant", "model", "method", "rho", "rho_lo", "rho_hi", "rho_main", "vs_base_diff", "vs_base_p_holm",
            "beats_baseline", "beats_main", "conclusion_changed"]])
""")
md(r"""
### 10.4 Human disagreement as a target (ChaosNLI-style)

Instead of asking whether models track *how ambiguous* people find an item, we can ask whether they track *where people disagree*: the per-item **SD of the four ratings**. A model that represents ambiguity well might give higher entropy, or a mid-scale rating, exactly where humans split.

**Caveat:** because ratings pile up at 1, SD is confounded with the mean (an item everyone rates 1 has SD 0, so a higher mean also leaves more room for disagreement). We therefore also report the **partial Spearman** correlation controlling for the human mean: does the model track disagreement *beyond* the average level of ambiguity?
""")
code(r"""
dg = R["disagreement"]
print(f"Mean per-item SD = {dg['mean_sd']:.2f}; items with SD = 0 (all raters agree exactly): {dg['share_sd_zero']:.0%}")
print(f"Spearman(SD, human mean) = {dg['rho_sd_mean']:.2f} [{dg['rho_sd_mean_ci'][0]:.2f}, {dg['rho_sd_mean_ci'][1]:.2f}]; "
      f"Spearman(SD, linguist agreement) = {dg['rho_sd_linguist']:.2f}")
display(dg["table"])
""")
md(r"""
### 10.5 Do models agree with each other more than humans do?

This compares the mean pairwise Spearman ρ among the three models' premise-only scores with the mean pairwise ρ among the human raters. One subtlety: a model's rating is the mean of 3 runs, which is more reliable than one human rating, so the **run-1-only** row gives a single-judgment comparison. High agreement between models combined with low agreement between humans would suggest that the models share a notion of ambiguity (perhaps from similar training) that individual readers do not share.
""")
code(r"""
display(R["agreement"])
""")

# =============================================================================== 11. 2x2
md(r"""
## 11. Condition × target

The proposal predicted that **premise-only scores match our ratings better** (our raters saw only the premise) and **paired scores match the linguists better** (the linguists judged whether the *label* changes, which requires the hypothesis). This is also the TA's point: a premise can be ambiguous while the entailment is not. Below, *d_human* = ρ(premise-only, ours) − ρ(paired, ours) and *d_ling* = ρ(paired, linguists) − ρ(premise-only, linguists). Both are positive if the prediction holds. CIs come from the shared bootstrap.

If adding the hypothesis changes nothing (both differences ≈ 0), the model is probably ignoring it.

Given the low agreement between our raters (§5), **the linguist comparison (*d_ling*, and the paired rows against linguist agreement in §9) is the cleaner test** of whether models capture ambiguity. It is measured against an independent annotation with an explicit criterion, so it does not inherit our raters' noise.
""")
code(r"""
display(R["two_by_two"][["model", "method", "d_human", "d_human_lo", "d_human_hi", "d_ling", "d_ling_lo", "d_ling_hi"]])
fig("fig_condition_by_target")
""")

# =============================================================================== 12. rating vs entropy
md(r"""
## 12. Rating vs. entropy

### Prediction (written before the results below were computed)

* **P1.** For each model, rating and entropy scores are positively but imperfectly correlated: they measure overlapping but different things.
* **P2.** Entropy separates *technically ambiguous but one dominant reading* items (the TA's P = 0.99/0.01 case) from *truly balanced* ones. Items where a model lists ≥ 2 readings with max p ≥ .9 should get low entropy (well under 1 bit) even when that model's 1–5 rating for them is around 3, because the anchor for 3 reads "a second reading exists, but one clearly dominates". Balanced items (max p ≤ .6) should get high entropy *and* high ratings.
* **P3.** Our human ratings will be lower for the models' "dominant" items than for their "balanced" items. If humans rate the two groups the same, the entropy distinction is not one that readers feel.
* **P4.** Against our human ratings (premise-only), the rating method will do at least as well as entropy, because it shares the raters' anchors. Entropy's relative advantage, if any, should appear against linguist agreement, which asks whether a second reading changes the label.
""")
md(r"""
### Results
""")
code(r"""
display(R["rve"]["correlations"])
display(R["rve"]["by_category"])
fig("fig_entropy_vs_rating")
fig("fig_score_distributions")
""")
md(r"""
**Illustrative items**: the items where the three models' premise-only entropy answers most clearly say "one dominant reading" vs. "balanced readings", with the human mean rating for comparison.
""")
code(r"""
display(hide_text(R["illustrative"])[["kind", "item_id", "premise", "group", "human_mean", "llm_rating_mean",
                                       "llm_entropy_mean", "mean_max_p", "min_n_readings"]])
""")

# =============================================================================== 13. runs
md(r"""
## 13. Run-to-run agreement

Chat apps don't expose temperature or seeds, so we measure how stable each model is: the agreement between its 3 rating runs (each run with a different item order and chunk membership). Low agreement would mean a single run is a noisy measurement, and that averaging over runs matters.
""")
code(r"""
display(R["runs"])
""")

# =============================================================================== 14. types
md(r"""
## 14. Results by ambiguity type (not run)

Type labeling was dropped (§6), so this section is empty and the proposal's lexical-is-easiest prediction is untested. If type labels are added later, this cell shows, for each type: the mean human rating, the mean LLM rating, and the within-type Spearman ρ between each model's premise-only rating and our mean rating. Types with fewer than 15 items would be flagged (`small_n`).
""")
code(r"""
if len(R["types"]):
    display(R["types"])
    fig("fig_by_type")
else:
    print("Skipped: no type labels.")
""")

# =============================================================================== 15. errors
md(r"""
## 15. Error analysis: where models and humans disagree most

Each item gets a **percentile rank** under the human mean rating and under each model's premise-only rating. We average (model rank − human rank) over the three models: positive means the models find the item more ambiguous than people do. `models_agree_on_direction` is True when all three models err in the same direction, which points to a systematic difference rather than noise.
""")
code(r"""
cols = ["direction", "item_id", "premise", "group", "human_mean", "rank_diff_mean", "models_agree_on_direction"]
cols += [c for c in ["type"] if c in R["errors"]] + [c for c in R["errors"] if c.startswith("rating_")]
display(hide_text(R["errors"])[cols])
""")

# =============================================================================== 16. sensitivity
md(r"""
## 16. Sensitivity analysis: premise-flagged items only

In groups 1 and 2 we sampled validator-flagged premises first and filled the rest with unflagged items (§4). Here we rerun the main grid (including refitting the out-of-fold baselines) on **`premise_flag = True` items plus all of group 0**, which drops the unflagged group-2 fill items. If a model-vs-baseline conclusion (its direction, or significance after Holm correction) changes, it is flagged.
""")
code(r"""
sens = R["sensitivity"]
dropped = inp.sample[~(inp.sample.premise_flag.astype(bool) | (inp.sample.group == 0))]
print(f"Subset: {sens['n_items']} items, by group {sens['n_by_group']}; dropped {len(dropped)} items, "
      f"by group {dropped.group.value_counts().to_dict()}")
cmp = sens["comparison"]
print(f"Conclusions changed: {int(cmp.conclusion_changed.sum())} of {len(cmp)}")
display(cmp)
""")

# =============================================================================== 17. limitations
md(r"""
## 17. Limitations

* **Sampling widens the ambiguity range.** Groups 1–2 were sampled flagged-first, and the groups are balanced (70/70/70) rather than proportional to AmbiEnt's distribution. This widens the spread of ambiguity in the sample. The effect is the same for every scorer (humans, all LLMs, the baselines), so **comparisons between scorers stay fair, but absolute ρ values are likely optimistic** relative to a random sample of AmbiEnt pairs. The sensitivity analysis (§16) drops the unflagged group-2 items (count printed there) and checks whether conclusions change.
* **LLM-generated text.** AmbiEnt's generated examples were written by InstructGPT and filtered for likely ambiguity, so results may not transfer to naturally occurring text.
* **Possible contamination.** AmbiEnt, including the linguist annotations, has been public since 2023, so the models may have seen it in training.
* **Low agreement between raters and a floor effect.** Four raters agree only weakly (§5), and most ratings are 1s. The restricted range limits every correlation with the human mean, and the item means are noisy. We report the human ceiling as the reference (§10.1) and check whether conclusions change under a z-scored target and when any one rater is left out (§10.2–10.3; a flagged change can be a sign flip of a near-zero difference, so read the table). The cleaner test is the comparison with linguist agreement (§11).
* **Small rater pool.** With four raters, the human ceiling itself is uncertain. The first author is also a rater, though the ratings were finished before any prompt or model output was seen.
* **Blindness breach for one rater.** R1 (the first author) saw the premise text of 19 of the 210 items during development (no hypotheses, NLI labels or model outputs): a terminal diff displayed them while R1's rating session was under way (`docs/blindness_exposure.md`, from the session logs). By the rating tool's own timing, most had already been rated when they were displayed; for the rest the order is uncertain (counts below). The cell below compares R1's agreement on these items with the other items.
* **No ambiguity-type analysis.** Type labeling was dropped for time (§6), so we cannot say which *kinds* of ambiguity models track well or badly, and the proposal's prediction that lexical ambiguity is easiest is untested. The error analysis (§15) lists items without a type. Labeling the 210 items with two labelers is the obvious next step.
* **Manual chat protocol.**
  * We can't set temperature, sampling or seeds.
  * Served model versions can change silently (we recorded names and dates, §7).
  * The chat setup is not identical across models: Claude prompts went into temporary chats, while Gemini prompts went into regular chats (temporary chat only offers "Auto" routing, so the model could not be fixed there). Memory and personalization were off for Gemini, so no earlier chat should be used as context, but we cannot verify this from outside the app.
  * Each prompt contains 70 items, so judgments can be affected by the other items in the chunk (context effects). Reshuffling per run and giving all models identical chunks limits, but does not remove, this.
* **Entropy is a verbalized distribution.** It is what the model *says* the probabilities are, not its internal probability. It comes from 1 run, while ratings come from 3, so the two methods are not equally reliable.
* **Different constructs.** Linguist agreement measures *label-affecting* ambiguity of the pair on a 3-level scale; our ratings measure ambiguity of the premise on its own. §11 is designed around this difference.
* **Baseline CIs.** The out-of-fold baseline predictions are held fixed inside the bootstrap, so the CIs ignore variability from refitting.
""")
code(r"""
exq = R.get("exposure") or {}
if exq:
    print(f"Blindness exposure check for {exq['rater']}: {exq['n_exposed']} exposed items, {exq['n_not_exposed']} other items; "
          f"timing from the rating tool: {exq['timing']}")
    t = exq["table"].assign(rho_ci=lambda d: d.apply(lambda r: f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]", axis=1))
    display(t.pivot_table(index=["target", "rater"], columns="subset", values="rho_ci", aggfunc="first"))
else:
    print("No exposure check (it needs data/blindness_exposure.csv and final mode).")
""")

md(r"""
## 18. Deviations from the proposal

| Proposal | What we did | Why |
|---|---|---|
| Keep only pairs whose ambiguity is in the premise | Exclude hypothesis-ambiguous pairs; flagged-first sampling in groups 1–2; `premise_flag` column and a sensitivity analysis | The strict filter leaves fewer than 70 group-2 items, and its group 0 would consist entirely of validator-flagged ambiguous premises (§4) |
| Yes/no "more than one reading?" × 10, score = proportion "yes" | ENTROPY of a model-stated reading distribution (label entropy in the paired condition) | The TA's suggestion. Proportions from a few manual runs are too coarse, and 10 runs would multiply the pasting (§7) |
| Rating averaged over 5 runs | 3 runs | Manual pasting cost; run-to-run agreement is reported (§13) |
| Gemini 3.8 Flash | Gemini 4 Hydrogen in the Gemini app, model fixed in the picker, name recorded per prompt | $0 constraint; the model available in the app |
| API-style controlled sampling | Manual chat protocol, fresh chat per prompt, memory off; temporary chats for Claude, regular chats with memory and personalization off for Gemini | $0 / no API keys; Gemini's temporary chat only offers "Auto" model routing |
| (not in the proposal) | The chat setup per model is taken from the project settings (`config.CHAT_SETUP`), not from the paste station's "Temporary chat" box | The box stayed checked for the Gemini prompts, which were pasted into regular chats with memory and personalization off; the recorded box state for Gemini does not reflect the actual setup. The pasted data were not changed |
| Label each item's ambiguity type (lexical / syntactic / semantic); predict lexical is easiest | Dropped; future work. The lexical-is-easiest prediction is untested | Time |
| A separate set of sentences from outside AmbiEnt | Not done | Scope; noted as future work |
| Spearman vs. baseline | Added Kendall τ-b, paired bootstrap with Holm correction, a premise+hypothesis baseline, a human ceiling, a sensitivity analysis | Ties in linguist agreement; fair comparisons |
""")

# =============================================================================== key numbers
md(r"""
## Key numbers

Everything needed for the paper, generated by `analysis.key_numbers` (also saved as `results/KEY_NUMBERS.md`).
""")
code(r"""
print((OUT / "KEY_NUMBERS.md").read_text())
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, ROOT / "notebook.ipynb")
print(f"wrote notebook.ipynb ({len(cells)} cells)")
