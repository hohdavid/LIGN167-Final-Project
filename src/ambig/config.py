"""Central configuration: paths and random seeds.

Every random operation in the project takes its seed from here so the whole
pipeline is reproducible. Change a seed only on purpose and say so in the
notebook.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---- data locations -------------------------------------------------------
DATA = ROOT / "data"
RAW_AMBIENT = DATA / "raw" / "ambient"
SAMPLE_CSV = DATA / "sample_210.csv"
HUMAN_RAW = DATA / "human_ratings" / "raw"
HUMAN_OUT = DATA / "human_ratings"
TYPES_DIR = DATA / "types"
LLM_RAW = DATA / "llm_outputs" / "raw"
LLM_OUT = DATA / "llm_outputs"
SYNTH = DATA / "synthetic"
PEOPLE_MAP = DATA / "private" / "people_map.csv"   # gitignored: real names -> R1, R2, ...

PROMPTS_DIR = ROOT / "prompts_to_paste"
TOOLS_DIR = ROOT / "tools"
TEMPLATES_DIR = ROOT / "src" / "html_templates"
RESULTS = ROOT / "results"
RESULTS_SYNTH = RESULTS / "_synthetic"
NLTK_DIR = ROOT / ".nltk_data"

AMBIENT_REPO = "https://github.com/alisawuffles/ambient.git"
AMBIENT_FILES = [
    "AmbiEnt/linguist_annotations.jsonl",
    "AmbiEnt/ambient_full.jsonl",
    "AmbiEnt/analysis/category_annotations.jsonl",
]

# ---- seeds ------------------------------------------------------------------
SEED_SAMPLE = 167          # sampling the 210 items, dedup choice, id shuffle
SEED_TYPE_SUBSET = 1670    # which 50 items the second type labeler sees
SEED_PROMPTS = 16700       # base seed for prompt shuffles (per-run seeds derived from it)
SEED_BOOTSTRAP = 2026      # shared bootstrap index matrix
SEED_CV = 42               # base seed for repeated K-fold baseline
SEED_PERM = 7              # permutation tests
SEED_SYNTH = 999           # synthetic data generation

# ---- design constants ---------------------------------------------------------
N_PER_GROUP = 70
GROUP_NAMES = {0: "unambiguous", 1: "mixed", 2: "ambiguous"}
N_REPEATS = 10             # unannounced repeated items in rate.html
REPEAT_MIN_GAP = 40        # min screens between first showing and repeat
N_TYPE_SUBSET = 50
CHUNK_SIZE = 70
N_BOOT = 10_000
CV_FOLDS = 10
CV_REPEATS = 20

TYPE_LABELS = ["lexical", "syntactic", "scopal", "coreferential", "pragmatic", "other", "none"]
NLI_LABELS = ["entailment", "neutral", "contradiction"]

MODELS = {  # slot key -> display name (the exact served model name is recorded at paste time)
    "opus-5.5": "Claude Opus 5.5 (claude.ai)",
    "sonnet-5.5": "Claude Sonnet 5.5 (claude.ai)",
    "gemini": "Gemini 4 Hydrogen (Gemini app)",
}
# How each app is used. Gemini's temporary chat only offers "Auto" model routing, so Gemini prompts go into a
# regular (non-temporary) chat with the model fixed to 4 Hydrogen and memory + personalization turned off.
# A temporary_chat=False record is therefore expected for Gemini and is never an ingest error.
CHAT_SETUP = {
    "opus-5.5": {"temporary_chat": True, "setup": "temporary chat, memory off"},
    "sonnet-5.5": {"temporary_chat": True, "setup": "temporary chat, memory off"},
    "gemini": {"temporary_chat": False,
               "setup": "regular chat (temporary chat only offers Auto routing), model fixed to 4 Hydrogen, "
                        "memory and personalization off"},
}
CONDITIONS = ["premise", "paired"]
METHODS = ["rating", "entropy"]
N_RATING_RUNS = 3
