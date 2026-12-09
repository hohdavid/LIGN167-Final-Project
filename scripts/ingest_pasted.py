"""Re-validate paste-station exports and write per-item LLM scores.

    python scripts/ingest_pasted.py               # data/llm_outputs/raw/*.json -> data/llm_outputs/
    python scripts/ingest_pasted.py --synthetic   # data/synthetic/llm_outputs/raw -> data/synthetic/llm_outputs/

Put every "Download results" file from the paste station in the raw folder
(several exports are fine; the newest save of each prompt wins).
Outputs: item_scores_long.csv (per run), item_scores.csv (aggregated),
prompt_meta.csv (model name, date, etc. per prompt), ingest_report.txt.
Exit code 1 if any prompt is missing or invalid.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config, guard, ingest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = (config.SYNTH / "llm_outputs") if a.synthetic else config.LLM_OUT
    raw = out / "raw"
    manifest = json.loads((config.PROMPTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = sorted(raw.glob("*.json"))
    if not files:
        print(f"No export files in {raw}")
        return 1
    if not a.synthetic:
        guard.check_final_inputs(files)
    records, attempts, log = ingest.load_exports(raw)
    long, meta, problems = ingest.ingest(manifest, records)

    lines = [f"Exports read: {[f.name for f in files]}", f"Saved prompts: {len(records)} / {manifest['n_prompts']}"]
    lines += log
    per_model = {}
    for p in manifest["prompts"]:
        per_model.setdefault(p["model"], [0, 0])
        per_model[p["model"]][1] += 1
    for m in meta.itertuples():
        per_model[m.model][0] += 1
    lines += [f"  {m:12s} valid {v}/{t}" for m, (v, t) in per_model.items()]
    if len(meta):
        lines.append("Model names recorded per slot (should be one per slot):")
        for slot, g in meta.groupby("model"):
            names = g.model_name.value_counts().to_dict()
            flag = "" if len(names) == 1 else "   <-- MORE THAN ONE NAME"
            lines.append(f"  {slot:12s} {names}{flag}")
        lines.append(f"Dates: {meta.date.min()} .. {meta.date.max()}")
        # Informational only, never a problem: Gemini is used in a regular chat by design (config.CHAT_SETUP),
        # because Gemini's temporary chat only offers "Auto" model routing.
        lines.append("Chat setup per slot (temporary-chat box as recorded; informational, not an error):")
        for slot, g in meta.groupby("model"):
            setup = config.CHAT_SETUP.get(slot, {})
            n_temp = int((g.temporary_chat == True).sum())  # noqa: E712
            note = ""
            if setup.get("temporary_chat") is True and n_temp < len(g):
                note = f"   <-- {len(g) - n_temp} not marked temporary; expected temporary chat"
            lines.append(f"  {slot:12s} temporary box checked {n_temp}/{len(g)}; setup: {setup.get('setup', '?')}{note}")
        lines.append(f"Prompts assembled from >1 part: {int((meta.n_parts > 1).sum())}; "
                     f"prompts with probability-sum warnings: {int((meta.n_warnings > 0).sum())}")
    n_failed_attempts = sum(len(v) for v in attempts.values())
    lines.append(f"Logged failed attempts: {n_failed_attempts} (across {len(attempts)} prompts)")
    if problems:
        lines.append(f"PROBLEMS ({len(problems)}):")
        lines += [f"  {p['pid']} [{p['model']}]: {p['problem']}" for p in problems]
    report = "\n".join(lines)
    print(report)
    if len(long):
        long.to_csv(out / "item_scores_long.csv", index=False)
        agg = ingest.aggregate(long)
        agg.to_csv(out / "item_scores.csv", index=False)
        meta.to_csv(out / "prompt_meta.csv", index=False)
        print(f"\nWrote {len(agg)} item x model x condition x method scores -> {out / 'item_scores.csv'}")
    (out / "ingest_report.txt").write_text(("SYNTHETIC\n" if a.synthetic else "") + report + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
