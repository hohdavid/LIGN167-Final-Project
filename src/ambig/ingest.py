"""Re-validate paste-station exports and turn model replies into per-item scores.

The parsing/validation here mirrors common.js (tests/ checks they agree), so a
reply the paste station accepted is accepted here too, and anything edited
in the export afterwards is caught.

Scores
------
* rating  : the integer 1-5 per run; item score = mean over the 3 runs.
* entropy, premise-only : Shannon entropy (bits) of the reading probabilities
  after renormalizing them to sum to 1.  0 = one reading; 1 = two equally
  likely readings; log2(5) = 2.32 is the maximum with 5 readings.
* entropy, paired : probabilities are summed per NLI label (two readings that
  both give "entailment" count as one label outcome), and the score is the
  entropy of that 3-way label distribution (max log2(3) = 1.58). This is what
  the linguists judged: whether the label changes across readings. Reading
  entropy is kept as a secondary score.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

FENCE = re.compile(r"```[a-zA-Z]*[ \t]*\r?\n?")


def strip_fences(part: str) -> str:
    return FENCE.sub("", str(part)).replace("```", "").strip()


def salvage_objects(text: str) -> list:
    out, stack = [], []
    in_str = esc = False
    start = -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch in "[{":
            if ch == "{" and (not stack or (len(stack) == 1 and stack[0] == "[")):
                start = i
            stack.append(ch)
        elif ch in "]}":
            if stack:
                stack.pop()
            if ch == "}" and start >= 0 and (not stack or (len(stack) == 1 and stack[0] == "[")):
                try:
                    out.append(json.loads(text[start:i + 1]))
                except json.JSONDecodeError:
                    pass
                start = -1
            if not stack:
                start = -1
    return out


def extract_json_array(parts: list[str]) -> tuple[str | None, str]:
    cleaned = [c for c in (strip_fences(p) for p in parts) if c]
    joined = "".join(cleaned)
    s, e = joined.find("["), joined.rfind("]")
    if s >= 0 and e > s:
        cand = joined[s:e + 1]
        try:
            if isinstance(json.loads(cand), list):
                return cand, ""
        except json.JSONDecodeError:
            pass
    objs = []
    for c in cleaned:
        objs += salvage_objects(c)
    if not objs:
        return None, "No JSON entries found in the reply."
    return json.dumps(objs), f"Assembled from {len(objs)} complete entries across {len(cleaned)} part(s)."


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(text: str | None, method: str, condition: str, ids: list[str]) -> dict:
    out = {"ok": False, "errors": [], "warnings": [], "missing": [], "duplicates": [], "unknown": []}
    if text is None:
        out["errors"].append("No JSON entries found in the reply.")
        return out
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        out["errors"].append(f"Not valid JSON: {e}")
        return out
    if not isinstance(data, list):
        out["errors"].append("Top level is not a JSON array.")
        return out
    want, seen = set(ids), {}
    for i, row in enumerate(data, 1):
        if not isinstance(row, dict):
            out["errors"].append(f"entry {i}: not an object")
            continue
        iid = row.get("id")
        if not isinstance(iid, str):
            out["errors"].append(f"entry {i}: missing string id")
            continue
        if iid not in want:
            out["unknown"].append(iid)
            continue
        seen[iid] = seen.get(iid, 0) + 1
        if method == "rating":
            r = row.get("rating")
            if not (_is_num(r) and float(r).is_integer() and 1 <= r <= 5):
                out["errors"].append(f"entry {i} ({iid}): rating must be an integer 1-5, got {r!r}")
        else:
            rd = row.get("readings")
            if not isinstance(rd, list) or not rd:
                out["errors"].append(f"entry {i} ({iid}): readings must be a non-empty array")
                continue
            tot = 0.0
            for k, x in enumerate(rd, 1):
                if not isinstance(x, dict):
                    out["errors"].append(f"entry {i} ({iid}) reading {k}: not an object")
                    continue
                if not isinstance(x.get("reading"), str) or not x["reading"].strip():
                    out["errors"].append(f"entry {i} ({iid}) reading {k}: missing reading text")
                p = x.get("p")
                if not (_is_num(p) and 0 <= p <= 1):
                    out["errors"].append(f"entry {i} ({iid}) reading {k}: p must be a number in [0,1], got {p!r}")
                else:
                    tot += p
                if condition == "paired" and x.get("label") not in config.NLI_LABELS:
                    out["errors"].append(f"entry {i} ({iid}) reading {k}: bad label {x.get('label')!r}")
            if tot <= 0:
                out["errors"].append(f"entry {i} ({iid}): probabilities sum to 0")
            elif abs(tot - 1) > 0.05:
                out["warnings"].append(f"entry {i} ({iid}): probabilities sum to {tot:.3f} (will be renormalized)")
    out["duplicates"] = [k for k, c in seen.items() if c > 1]
    out["missing"] = [k for k in ids if k not in seen]
    if out["missing"]:
        out["errors"].append(f"{len(out['missing'])} id(s) missing")
    if out["duplicates"]:
        out["errors"].append(f"duplicate id(s): {out['duplicates']}")
    if out["unknown"]:
        out["errors"].append(f"id(s) not in this prompt: {out['unknown']}")
    out["ok"] = not out["errors"]
    return out


# ------------------------------------------------------------------- scoring

def entropy_bits(ps) -> float:
    ps = np.asarray([p for p in ps if p > 0], dtype=float)
    if ps.size == 0:
        return float("nan")
    ps = ps / ps.sum()
    return float(-(ps * np.log2(ps)).sum())


def score_entry(row: dict, method: str, condition: str) -> dict:
    if method == "rating":
        return {"score": float(row["rating"])}
    rd = row["readings"]
    ps = [float(x["p"]) for x in rd]
    tot = sum(ps)
    res = {"reading_H": entropy_bits(ps), "n_readings": len(rd), "max_p": max(ps) / tot if tot else np.nan,
           "p_sum_raw": tot}
    if condition == "paired":
        lab = {l: 0.0 for l in config.NLI_LABELS}
        for x in rd:
            lab[x["label"]] += float(x["p"])
        res["label_H"] = entropy_bits(lab.values())
        res["n_labels"] = sum(v > 0 for v in lab.values())
        res["score"] = res["label_H"]
    else:
        res["score"] = res["reading_H"]
    return res


def load_exports(raw_dir: Path) -> tuple[dict, dict, list[str]]:
    """Merge all export files: newest saved_at wins per prompt. Returns (records, attempts, log)."""
    records, attempts, log = {}, {}, []
    for f in sorted(Path(raw_dir).glob("*.json")):
        ex = json.loads(f.read_text(encoding="utf-8"))
        for pid, r in ex.get("records", {}).items():
            r = dict(r, _file=f.name, _manifest=ex.get("manifest_hash"))
            if pid in records and records[pid]["saved_at"] != r["saved_at"]:
                log.append(f"{pid}: in several exports; using the newest ({max(records[pid]['saved_at'], r['saved_at'])})")
            if pid not in records or r["saved_at"] > records[pid]["saved_at"]:
                records[pid] = r
        for pid, a in ex.get("attempts", {}).items():
            attempts.setdefault(pid, [])
            known = {x["at"] for x in attempts[pid]}
            attempts[pid] += [x for x in a if x["at"] not in known]
    return records, attempts, log


def ingest(manifest: dict, records: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Returns (per-run long scores, per-prompt metadata, problems)."""
    rows, meta, problems = [], [], []
    for p in manifest["prompts"]:
        pid = p["pid"]
        r = records.get(pid)
        if r is None:
            problems.append({"pid": pid, "model": p["model"], "problem": "missing (not saved)"})
            continue
        if r.get("_manifest") != manifest["manifest_hash"]:
            problems.append({"pid": pid, "model": p["model"], "problem": f"export manifest {r.get('_manifest')} != current"})
        text, note = extract_json_array(r["parts"])
        v = validate(text, p["method"], p["condition"], p["ids"])
        if not v["ok"]:
            problems.append({"pid": pid, "model": p["model"], "problem": "; ".join(v["errors"][:5])})
            continue
        meta.append({"pid": pid, "model": p["model"], "model_name": r.get("model_name", ""), "date": r.get("date", ""),
                     "temporary_chat": r.get("temporary_chat"),
                     "chat_setup": config.CHAT_SETUP.get(p["model"], {}).get("setup", ""), "condition": p["condition"], "method": p["method"],
                     "run": p["run"], "chunk": p["chunk"], "seed": p["seed"], "n_parts": len(r["parts"]),
                     "extraction_note": note, "n_warnings": len(v["warnings"])})
        for pos, row in enumerate(json.loads(text)):
            rows.append({"item_id": row["id"], "model": p["model"], "condition": p["condition"], "method": p["method"],
                         "run": p["run"], "pid": pid, **score_entry(row, p["method"], p["condition"])})
    return pd.DataFrame(rows), pd.DataFrame(meta), problems


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    """One score per item x model x condition x method (rating = mean of runs)."""
    agg = {"score": "mean", "run": "nunique"}
    for c in ["reading_H", "label_H", "n_readings", "max_p", "n_labels"]:
        if c in long:
            agg[c] = "mean"
    out = long.groupby(["item_id", "model", "condition", "method"], as_index=False).agg(agg)
    return out.rename(columns={"run": "n_runs"})
