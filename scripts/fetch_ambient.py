"""Fetch the AmbiEnt data files (and optionally NLTK data) into the repo.

    python scripts/fetch_ambient.py          # AmbiEnt jsonl files
    python scripts/fetch_ambient.py --nltk   # also WordNet + stopwords into .nltk_data/

Shallow-clones github.com/alisawuffles/ambient into a temporary directory,
copies the three jsonl files we need into data/raw/ambient/, and records the
commit SHA so the exact data version is known. AmbiEnt is CC BY 4.0.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config  # noqa: E402


def fetch_ambient() -> None:
    config.RAW_AMBIENT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--depth", "1", "--quiet", config.AMBIENT_REPO, tmp], check=True)
        sha = subprocess.run(["git", "-C", tmp, "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        for rel in config.AMBIENT_FILES:
            src = Path(tmp) / rel
            shutil.copy2(src, config.RAW_AMBIENT / src.name)
            print(f"copied {rel} -> data/raw/ambient/{src.name}")
    (config.RAW_AMBIENT / "AMBIENT_COMMIT.txt").write_text(
        f"source: {config.AMBIENT_REPO}\ncommit: {sha}\nlicense: CC BY 4.0 (Liu et al., 2023)\n")
    print(f"AmbiEnt commit {sha}")


def fetch_nltk() -> None:
    import nltk
    config.NLTK_DIR.mkdir(exist_ok=True)
    for pkg in ["wordnet", "omw-1.4", "stopwords"]:
        nltk.download(pkg, download_dir=str(config.NLTK_DIR), quiet=True)
    print(f"NLTK data in {config.NLTK_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nltk", action="store_true", help="also download NLTK WordNet/stopwords")
    ap.add_argument("--nltk-only", action="store_true")
    a = ap.parse_args()
    if not a.nltk_only:
        fetch_ambient()
    if a.nltk or a.nltk_only:
        fetch_nltk()
