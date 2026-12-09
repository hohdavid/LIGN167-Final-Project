"""Synthetic paste-station export (SYNTHETIC; for building Phases 4-5 only).

Model scores are noisy functions of the synthetic latent ambiguity z
(scripts/make_synthetic.py). Paired-condition scores also lean on the
linguist group, so the 2x2 condition x target analysis has something to
find. Replies are formatted like real chat output: code fences, some cut
into two parts, some probability sums off by ~10%.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config

NOISE = {"opus-5.5": 0.55, "sonnet-5.5": 0.7, "gemini": 0.95}


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _entry(iid, method, condition, a, rng):
    if method == "rating":
        return {"id": iid, "rating": int(np.clip(np.rint(3 + 1.3 * a), 1, 5))}
    k = 1 if a < -1.0 else int(np.clip(2 + rng.poisson(max(a, 0) * 0.8), 2, 5))
    if k == 1:
        ps = np.array([1.0])
    else:
        bal = _sigmoid(1.6 * a)
        p1 = 1 - bal * (1 - 1 / k)
        rest = rng.dirichlet(np.ones(k - 1) * 3) * (1 - p1)
        ps = np.round(np.concatenate([[p1], rest]), 2)
        ps[0] = round(1 - ps[1:].sum(), 2)
    if rng.random() < 0.05:
        ps = np.round(ps * 0.88, 2)  # a model that doesn't make probabilities sum to 1
    readings = [{"reading": f"SYNTH reading {j + 1} of {iid}", "p": float(p)} for j, p in enumerate(ps)]
    if condition == "paired":
        first = rng.choice(config.NLI_LABELS)
        change = _sigmoid(1.5 * a)
        for j, r in enumerate(readings):
            r["label"] = str(first if j == 0 or rng.random() > change else rng.choice(config.NLI_LABELS))
    return {"id": iid, "readings": readings}


def write_synthetic_pastes(sample: pd.DataFrame, z: pd.Series, rng: np.random.Generator) -> None:
    mpath = config.PROMPTS_DIR / "manifest.json"
    if not mpath.exists():
        print("(no prompts manifest yet: skipping synthetic LLM pastes)")
        return
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    group = dict(zip(sample.item_id, sample.group))
    model_bias = {m: rng.normal(0, 0.2) for m in NOISE}
    records, attempts = {}, {}
    for p in manifest["prompts"]:
        m = p["model"]
        entries = []
        for iid in p["ids"]:
            latent = z[iid] if p["condition"] == "premise" else 0.55 * z[iid] + 0.6 * (group[iid] - 1)
            a = latent + model_bias[m] + rng.normal(0, NOISE[m])
            entries.append(_entry(iid, p["method"], p["condition"], a, rng))
        body = json.dumps(entries, indent=1)
        if rng.random() < 0.15:  # cut-off reply + "continue"
            cut = int(len(body) * rng.uniform(0.4, 0.8))
            parts = ["```json\n" + body[:cut], "```json\n" + body[cut:] + "\n```"]
        else:
            parts = ["```json\n" + body + "\n```"]
        if rng.random() < 0.05:
            attempts[p["pid"]] = [{"at": "2026-12-10T10:00:00.000Z", "model_name": f"SYNTH-{m}",
                                   "reason": "SYNTH usage limit", "parts": [""]}]
        records[p["pid"]] = {"pid": p["pid"], "model_slot": m, "model_name": f"SYNTH-{m}",
                             "date": f"2026-12-{10 + int(p['pid'][1:]) // 24:02d}", "temporary_chat": config.CHAT_SETUP[m]["temporary_chat"],
                             "parts": parts, "parsed": entries, "extraction_note": "", "warnings": [],
                             "saved_at": f"2026-12-10T{int(p['pid'][1:]) // 6:02d}:00:00.000Z"}
    out = config.SYNTH / "llm_outputs" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    export = {"SYNTHETIC": True, "tool": "paste_station.html v1", "manifest_hash": manifest["manifest_hash"],
              "exported_at": "2026-12-12T00:00:00.000Z", "n_saved": len(records),
              "n_prompts": manifest["n_prompts"], "records": records, "attempts": attempts}
    (out / "SYNTHETIC_paste_results.json").write_text(json.dumps(export, indent=1), encoding="utf-8")
