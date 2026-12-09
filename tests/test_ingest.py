import json
import math
import shutil
import subprocess

import pytest

from ambig import config, ingest, prompts

COMMON_JS = config.TEMPLATES_DIR / "common.js"
IDS = ["q001", "q002", "q003"]
GOOD_R = [{"id": i, "rating": 2} for i in IDS]
GOOD_E = [{"id": i, "readings": [{"reading": "a", "p": 0.7, "label": "entailment"},
                                 {"reading": "b", "p": 0.3, "label": "neutral"}]} for i in IDS]
CASES = [
    ("rating", "premise", ["```json\n" + json.dumps(GOOD_R) + "\n```"]),
    ("rating", "premise", [json.dumps(GOOD_R)[:30], json.dumps(GOOD_R)[30:]]),          # exact continuation
    ("rating", "premise", [json.dumps(GOOD_R)[:45], json.dumps(GOOD_R[1:])]),           # cut + re-ask answer
    ("rating", "premise", [json.dumps(GOOD_R[:2])]),                                    # missing one
    ("rating", "premise", [json.dumps(GOOD_R + [{"id": "q001", "rating": 2}])]),        # duplicate
    ("rating", "premise", [json.dumps([{"id": "q001", "rating": 2.5}] + GOOD_R[1:])]),  # non-integer
    ("rating", "premise", [json.dumps([{"id": "q009", "rating": 2}] + GOOD_R)]),        # unknown id
    ("rating", "premise", ["I can't help with that."]),
    ("entropy", "paired", [json.dumps(GOOD_E)]),
    ("entropy", "paired", [json.dumps(GOOD_E).replace('"neutral"', '"maybe"', 1)]),
    ("entropy", "premise", [json.dumps(GOOD_E).replace("0.3", "0.1")]),                 # sum 0.8 -> warning
    ("entropy", "premise", [json.dumps(GOOD_E).replace("0.7", '"high"', 1)]),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("method,condition,parts", CASES)
def test_js_and_python_validators_agree(method, condition, parts):
    spec = json.dumps({"method": method, "condition": condition, "ids": IDS})
    code = (f"const C=require({json.dumps(str(COMMON_JS))});const ex=C.extractJsonArray({json.dumps(parts)});"
            f"const v=C.validateReply(ex.text,{spec});process.stdout.write(JSON.stringify({{ok:v.ok,missing:v.missing,"
            f"dup:v.duplicates,unknown:v.unknown,nerr:v.errors.length,nwarn:v.warnings.length,text:ex.text}}));")
    js = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    text, _ = ingest.extract_json_array(parts)
    py = ingest.validate(text, method, condition, IDS)
    assert (js["text"] is None) == (text is None)
    if text is not None:
        assert json.loads(js["text"]) == json.loads(text)
    assert js["ok"] == py["ok"]
    assert js["missing"] == py["missing"] and js["dup"] == py["duplicates"] and js["unknown"] == py["unknown"]
    assert js["nwarn"] == len(py["warnings"])
    assert (js["nerr"] > 0) == (len(py["errors"]) > 0)


def test_entropy_math():
    assert ingest.entropy_bits([1.0]) == 0
    assert ingest.entropy_bits([0.5, 0.5]) == pytest.approx(1)
    assert ingest.entropy_bits([0.4, 0.4]) == pytest.approx(1)            # renormalized
    assert ingest.entropy_bits([0.99, 0.01]) == pytest.approx(0.0808, abs=1e-3)  # the TA's example
    row = {"id": "q", "readings": [{"reading": "a", "p": 0.5, "label": "entailment"},
                                   {"reading": "b", "p": 0.5, "label": "entailment"}]}
    s = ingest.score_entry(row, "entropy", "paired")
    assert s["reading_H"] == pytest.approx(1) and s["label_H"] == 0 and s["score"] == 0
    row["readings"][1]["label"] = "contradiction"
    assert ingest.score_entry(row, "entropy", "paired")["score"] == pytest.approx(1)
    assert ingest.score_entry(row, "entropy", "premise")["score"] == pytest.approx(1)


def test_prompt_design():
    ids = [f"q{i:03d}" for i in range(1, 211)]
    d = prompts.design(ids)
    assert len(d) == 72 and len({p["pid"] for p in d}) == 72
    for m in config.MODELS:
        mine = [p for p in d if p["model"] == m]
        assert len(mine) == 24
        for key in {(p["condition"], p["method"], p["run"]) for p in mine}:
            run = [p for p in mine if (p["condition"], p["method"], p["run"]) == key]
            assert sorted(sum((p["ids"] for p in run), [])) == ids       # each run covers all items once
    # same chunks for all models; different shuffles for different runs
    key = lambda p: (p["condition"], p["method"], p["run"], p["chunk"])
    chunks = {}
    for p in d:
        chunks.setdefault(key(p), set()).add(tuple(p["ids"]))
    assert all(len(v) == 1 for v in chunks.values())
    seeds = {(p["condition"], p["method"], p["run"]): p["seed"] for p in d}
    assert len(set(seeds.values())) == len(seeds) == 8


def test_entropy_prompt_has_caps():
    t = prompts.render("entropy", "premise", [{"id": "q001", "premise": "x", "hypothesis": "y"}])
    assert "at most 5 readings" in t and "at most 15 words" in t
    t = prompts.render("rating", "premise", [{"id": "q001", "premise": "x", "hypothesis": "y"}])
    assert "Hypothesis" not in t.split("Sentences:")[1]


def test_gemini_regular_chat_is_not_an_error():
    """Gemini is pasted into a regular chat by design (temporary chat only offers Auto routing)."""
    assert config.CHAT_SETUP["gemini"]["temporary_chat"] is False
    ids = ["q001", "q002"]
    manifest = {"manifest_hash": "h", "prompts": [
        {"pid": "P01", "model": "gemini", "condition": "premise", "method": "rating", "run": 1, "chunk": 1,
         "seed": 1, "ids": ids},
        {"pid": "P02", "model": "opus-5.5", "condition": "premise", "method": "rating", "run": 1, "chunk": 1,
         "seed": 1, "ids": ids}]}
    body = json.dumps([{"id": i, "rating": 2} for i in ids])
    records = {pid: {"pid": pid, "_manifest": "h", "model_name": "x", "date": "2026-12-09",
                     "temporary_chat": tc, "parts": [body]}
               for pid, tc in [("P01", False), ("P02", True)]}
    long, meta, problems = ingest.ingest(manifest, records)
    assert problems == [] and len(long) == 4
    assert meta.set_index("model").chat_setup["gemini"].startswith("regular chat")
