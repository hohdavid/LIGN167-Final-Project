# Graded ambiguity: do LLM judgments track human judgments?

LIGN 167 (Deep Learning for NLU) final project, group 17.

**Question.** Can large language models produce *graded* ambiguity judgments that correlate with human graded judgments, and do they beat a surface-feature baseline?

**Data.** 210 premise–hypothesis pairs from the pre-validation linguist annotations of AmbiEnt (Liu et al., 2023), 70 per linguist-agreement group (0, 1 or 2 of 2 linguists marked the pair ambiguous). We collect new 1–5 ambiguity ratings of the premises, and we score each item with three chat LLMs (Claude Opus 5.5, Claude Sonnet 5.5, Gemini 4 Hydrogen), using two methods (1–5 rating; entropy of a reading distribution) under two conditions (premise only; premise + hypothesis). **No APIs:** all model outputs come from manually pasting prompts into the free/standard chat apps ($0).

## Setup

Python ≥ 3.11 (developed on 3.13). From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_ambient.py --nltk                 # AmbiEnt data (if missing) + WordNet/stopwords
python -m pytest -q                                    # optional; the JS-parity tests also need node
```

## Order of work

| Step | Who | What |
|---|---|---|
| 1 | first author + 2–3 raters | **Ratings.** Send `tools/rate.html` with `docs/message_to_raters.md`. Each rater pastes back a results block; save it as `data/human_ratings/raw/<name>.txt`, then run `python scripts/merge_ratings.py`. |
| 2 | first author | **Pasting.** *Only after step 1* (the prompts reveal hypotheses). Read `docs/pasting_protocol.md`, open `tools/paste_station.html`, and follow `prompts_to_paste/CHECKLIST.md`. Put the downloaded results in `data/llm_outputs/raw/` and run `python scripts/ingest_pasted.py`. |
| 3 | anyone | **Analysis.** `python scripts/run_analysis.py --mode final`, then run `notebook.ipynb` top to bottom. |

## Reproducing everything from saved data

```bash
python scripts/build_sample.py           # data/sample_210.csv (deterministic; prints counts only)
python scripts/build_tools.py            # tools/rate.html (+ the unused type-labeling tool, see below)
python scripts/make_prompts.py           # prompts_to_paste/ (72 prompts) + tools/paste_station.html
python scripts/merge_ratings.py          # human ratings -> item means + reliability
python scripts/ingest_pasted.py          # LLM replies -> per-item scores
python scripts/run_analysis.py --mode final
python scripts/build_notebook.py         # regenerates notebook.ipynb (edit this script, not the .ipynb)
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

The notebook's first cell lists the files it needs and the order of commands. It runs in final mode by default; for a development run on synthetic data, use `AMBIG_MODE=synthetic jupyter nbconvert --to notebook --execute --output /tmp/nb_synth.ipynb notebook.ipynb` (writing the output elsewhere keeps fake numbers out of `notebook.ipynb`). The last cell prints `results/KEY_NUMBERS.md`.

**Synthetic data for development.** `python scripts/make_synthetic.py` writes a clearly labeled fake data set to `data/synthetic/`. You can run every script with `--synthetic` (analysis: `--mode synthetic`), which writes to `results/_synthetic/` with "SYNTHETIC" watermarks. Final mode refuses any synthetic input.

All randomness uses fixed seeds (`src/ambig/config.py`). Every number in `results/` is computed by code.

**Ambiguity types: dropped.** Labeling each item's ambiguity type was dropped for time and is future work. The analysis and the notebook skip the by-type results, the type column of the error analysis and the comparison with AmbiEnt's categories whenever `data/types/item_types.csv` does not exist. The tooling is still in the repo if someone picks it up: `tools/label_types.html`, `docs/type_guidelines.md`, `python scripts/merge_types.py`, and `python scripts/make_synthetic.py --with-types` for synthetic labels.

## Privacy

Raters and labelers appear only as **R1, R2, …** in every output. The name → id mapping is in `data/private/people_map.csv`, and the raw submissions (which contain names) are in `data/human_ratings/raw/` and `data/types/raw/`. All of these are gitignored.

## Folder layout

```
data/
  raw/ambient/          AmbiEnt files used (CC BY 4.0) + the commit they came from
  sample_210.csv        the 210 items (opaque ids q001-q210)
  human_ratings/        raw/ (gitignored), item_means.csv, ratings_long.csv, reliability.json
  types/                unused (type labeling dropped): raw/ (gitignored), subset50_ids.txt
  llm_outputs/          raw/ (paste-station exports), item_scores*.csv, prompt_meta.csv
  synthetic/            SYNTHETIC development data (never used for results)
  private/              people_map.csv (gitignored)
src/ambig/              library code (data, ratings, prompts, ingest, baseline, stats, analysis, plots, ...)
src/html_templates/     templates + common.js for the self-contained HTML tools
tools/                  generated tools: rate.html, paste_station.html (label_types.html: unused)
scripts/                command-line steps (see above)
prompts_to_paste/       72 prompt files per model, manifest.json, CHECKLIST.md
docs/                   message_to_raters.md, type_guidelines.md, pasting_protocol.md
results/                tables/ (CSV + LaTeX booktabs), figures/ (PDF + PNG), KEY_NUMBERS.md
tests/                  pytest suite
notebook.ipynb          annotated end-to-end walkthrough
```

## Reference

Alisa Liu, Zhaofeng Wu, Julian Michael, Alane Suhr, Peter West, Alexander Koller, Swabha Swayamdipta, Noah A. Smith, Yejin Choi. 2023. *We're Afraid Language Models Aren't Modeling Ambiguity.* EMNLP 2023. Data: github.com/alisawuffles/ambient (CC BY 4.0).
