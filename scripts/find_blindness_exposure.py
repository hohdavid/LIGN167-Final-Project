"""Find which sampled sentences a rater could have seen before rating, from Claude Code session logs.

    python scripts/find_blindness_exposure.py [--logs DIR_OR_JSONL ...] [--rater R1]

Background: rater R1 is also the first author, who ran the development sessions. The rule was that no
sampled sentence is ever shown in those sessions; this script checks the session logs for breaches.

What it does
* Walks EVERY string in every record of the given session logs (*.jsonl; default: this project's folder
  under ~/.claude/projects, including subagent logs), and looks for the full text of each sampled premise
  and hypothesis (case, quotes and whitespace normalized). A 40-character prefix match is reported as
  "partial" (for example a pandas column that truncates the text).
* Classifies where each match sits, because not everything in a log is shown on screen:
    - "terminal diff": the diff of files changed by a Bash command, which the terminal displays;
    - "bash output", "assistant message", "tool call", "user message": displayed;
    - "read result": collapsed in the terminal ("Read N lines") unless expanded, so NOT counted;
    - subagent logs and internal records (attachments, queued messages, API request logs): NOT displayed.
* Bounds when the rater FIRST rated each item, from the rating block's start/finish times and the
  seconds counted per screen (rate.html counts time on each screen, capped at 5 minutes, and screens are
  first visited in order):  earliest = start + counted seconds up to and including the screen;
  latest = finish - counted seconds of all later screens. Both clocks are the rater's computer.
* Writes data/blindness_exposure.csv (ids and times only) and docs/blindness_exposure.md.
  Never prints sentence text.
"""
from __future__ import annotations

import argparse
import codecs
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambig import config, data, people, ratings  # noqa: E402

OUT_CSV = config.ROOT / "data" / "blindness_exposure.csv"
OUT_MD = config.ROOT / "docs" / "blindness_exposure.md"
PREFIX = 40
DISPLAYED = {"terminal diff", "bash output", "assistant message", "tool call", "user message"}


def norm(s: str) -> str:
    if "\\u" in s:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = codecs.decode(s.encode("latin-1", "backslashreplace"), "unicode_escape")
        except Exception:  # noqa: BLE001
            pass
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("\\'", "'").replace('\\"', '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def walk(o, path=""):
    if isinstance(o, str):
        yield path, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")


def default_logs() -> list[Path]:
    proj = Path.home() / ".claude" / "projects" / str(config.ROOT).replace("/", "-")
    return sorted(proj.glob("*.jsonl")) + sorted(proj.glob("*/subagents/*.jsonl"))


def channel(rec: dict, path: str, tool_names: dict, is_subagent: bool) -> str:
    typ = rec.get("type")
    if is_subagent:
        return "subagent log"
    if typ not in ("user", "assistant"):
        return f"internal record ({typ})"
    if ".bashEditDiff" in path:
        return "terminal diff"
    if typ == "assistant":
        return "tool call" if ".input" in path else "assistant message"
    content = rec.get("message", {}).get("content")
    if isinstance(content, str):
        return "user message"
    m = re.match(r"\.message\.content\[(\d+)\]", path)
    part = content[int(m.group(1))] if m and content else None
    if isinstance(part, dict) and part.get("type") == "text":
        return "user message"
    results = [p for p in content or [] if isinstance(p, dict) and p.get("type") == "tool_result"]
    tool = tool_names.get(results[0].get("tool_use_id"), "") if results else ""
    if tool == "Read" or ".toolUseResult.file" in path:
        return "read result"
    if tool == "Bash" or ".toolUseResult.stdout" in path or ".toolUseResult.stderr" in path:
        return "bash output"
    return f"tool result ({tool or 'unknown'})"


def source_of(rec: dict, path: str, tool_inputs: dict) -> str:
    """The file a match came from: the diffed file for a terminal diff, the file read for a read result."""
    def short(f):
        f = Path(f)
        try:
            return str(f.relative_to(config.ROOT))
        except ValueError:
            return f".../{f.parent.name}/{f.name}"
    m = re.search(r"\.bashEditDiff\.files\[(\d+)\]", path)
    if m:
        return short(rec["toolUseResult"]["bashEditDiff"]["files"][int(m.group(1))]["filePath"])
    res = rec.get("toolUseResult")
    if isinstance(res, dict) and isinstance(res.get("file"), dict) and res["file"].get("filePath"):
        return short(res["file"]["filePath"])
    content = rec.get("message", {}).get("content")
    for p in content if isinstance(content, list) else []:
        if isinstance(p, dict) and p.get("type") == "tool_result":
            fp = tool_inputs.get(p.get("tool_use_id"), {}).get("file_path")
            if fp:
                return short(fp)
    return ""


def scan(logs: list[Path], sample: pd.DataFrame) -> pd.DataFrame:
    prem = {r.item_id: norm(r.premise) for r in sample.itertuples()}
    hyp = {r.item_id: norm(r.hypothesis) for r in sample.itertuples()}
    rows = []
    for fn in logs:
        sub = "subagents" in fn.parts
        recs = []
        for x in fn.read_text(encoding="utf-8").splitlines():
            try:
                recs.append(json.loads(x))
            except json.JSONDecodeError:      # e.g. the last line of a log that is still being written
                continue
        tool_names = {p["id"]: p["name"] for r in recs if r.get("type") == "assistant"
                      for p in r.get("message", {}).get("content", []) if isinstance(p, dict) and p.get("type") == "tool_use"}
        tool_inputs = {p["id"]: p.get("input", {}) for r in recs if r.get("type") == "assistant"
                       for p in r.get("message", {}).get("content", []) if isinstance(p, dict) and p.get("type") == "tool_use"}
        for ln, rec in enumerate(recs):
            for path, s in walk(rec):
                if len(s) < 15:
                    continue
                ns = norm(s)
                for iid, t in prem.items():
                    kind = "full" if t in ns else ("partial" if len(t) > PREFIX and t[:PREFIX] in ns else None)
                    if kind:
                        rows.append({"log": fn.name, "record": ln, "time_utc": rec.get("timestamp"), "item_id": iid,
                                     "text": "premise", "match": kind, "channel": channel(rec, path, tool_names, sub),
                                     "source": source_of(rec, path, tool_inputs)})
                    # a hypothesis counts only if it occurs outside its own premise (some hypotheses repeat a clause)
                    h = hyp[iid]
                    if len(h) >= 15 and h in ns.replace(t, " "):
                        rows.append({"log": fn.name, "record": ln, "time_utc": rec.get("timestamp"), "item_id": iid,
                                     "text": "hypothesis", "match": "full", "channel": channel(rec, path, tool_names, sub),
                                     "source": source_of(rec, path, tool_inputs)})
    df = pd.DataFrame(rows, columns=["log", "record", "time_utc", "item_id", "text", "match", "channel", "source"])
    df["displayed"] = df.channel.isin(DISPLAYED)
    return df.drop_duplicates(["log", "record", "item_id", "text", "match", "channel"])


def rating_times(rater: str) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    m = people.load_map(config.PEOPLE_MAP)
    subs = [s for s in ratings.read_raw_dir(config.HUMAN_RAW) if s.fmt == "block" and m.get(s.norm) == rater]
    if not subs:
        raise SystemExit(f"no rating block for {rater} in {config.HUMAN_RAW}")
    s = subs[0]
    start, fin = pd.Timestamp(s.started), pd.Timestamp(s.finished)
    secs = np.array([sc[3] for sc in s.screens], dtype=float)
    early = start + pd.to_timedelta(np.cumsum(secs), unit="s")
    late = fin - pd.to_timedelta(secs[::-1].cumsum()[::-1] - secs, unit="s")
    t = pd.DataFrame({"item_id": [sc[0] for sc in s.screens], "is_repeat": [sc[1] for sc in s.screens],
                      "screen": np.arange(1, len(secs) + 1), "rated_earliest_utc": early, "rated_latest_utc": late})
    return t[t.is_repeat == 0].drop(columns="is_repeat").set_index("item_id"), start, fin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", type=Path, help="session .jsonl files or folders (default: this project's)")
    ap.add_argument("--rater", default="R1")
    a = ap.parse_args()
    logs = []
    for p in a.logs or []:
        logs += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    logs = logs or default_logs()
    if not logs:
        raise SystemExit("no session logs found")
    sample = data.load_sample().reset_index()
    times, start, fin = rating_times(a.rater)
    hits = scan(logs, sample)
    hits["time"] = pd.to_datetime(hits.time_utc, utc=True)
    hits = hits[hits.time.notna() & (hits.time <= fin)]            # only what existed before the rater finished

    shown = hits[hits.displayed & (hits.text == "premise") & (hits.match == "full")]
    first = shown.sort_values("time").groupby("item_id").first()
    out = first[["time", "channel", "source", "log", "record"]].rename(columns={"time": "exposed_at_utc"}).join(times)
    out["timing"] = np.where(out.rated_latest_utc < out.exposed_at_utc, "rated before exposure",
                             np.where(out.rated_earliest_utc > out.exposed_at_utc, "rated after exposure", "uncertain"))
    out.insert(0, "rater", a.rater)
    out = out.reset_index().sort_values("item_id")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["log"]).to_csv(OUT_CSV, index=False)

    other = hits[~hits.index.isin(shown.index)]
    fmt = lambda t: pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%SZ")
    n_by = out.timing.value_counts().to_dict()
    md = ["# Blindness exposure of rater " + a.rater, "",
          "_Generated by `scripts/find_blindness_exposure.py` from the Claude Code session logs; do not edit by hand._", "",
          f"Rater {a.rater}'s rating session: {fmt(start)} to {fmt(fin)} (from the rating block).", "",
          "## Items whose premise was displayed before the rater finished", "",
          f"**{len(out)} of {len(sample)} premises** were displayed in full "
          f"({'; '.join(sorted(set(out.channel + ' of ' + out.source))) or 'none'}). No hypothesis, NLI label or model output was "
          "displayed with them.", ""]
    if len(out):
        md += ["| item | displayed at (UTC) | channel | rated (first showing), earliest–latest (UTC) | timing |",
               "|---|---|---|---|---|"]
        md += [f"| {r.item_id} | {fmt(r.exposed_at_utc)} | {r.channel} | {fmt(r.rated_earliest_utc)} – {fmt(r.rated_latest_utc)} | {r.timing} |"
               for r in out.itertuples()]
        md += ["", "Timing counts: " + ", ".join(f"{k}: {v}" for k, v in sorted(n_by.items())), "",
               "The timing bounds come from the rating tool's own clock (time on each screen, capped at 5 minutes, and the "
               "start/finish stamps). They bound the FIRST rating of each item; a rating changed later with the Back button "
               "would not show up here. They also assume the rating tool and the session ran on the same computer clock.", ""]
    notes = {"disagreements_to_adjudicate.csv": "`data/synthetic/types/disagreements_to_adjudicate.csv` was a development "
                                                 "file (synthetic type labels next to the real premise text). When type "
                                                 "labeling was made optional, `scripts/make_synthetic.py` deleted it, and the "
                                                 "terminal displayed the deleted lines as a diff.",
             "liu2023.txt": "`liu2023.txt` is the text extracted from Liu et al. (2023), the published AmbiEnt paper, read "
                            "by the assistant to check the related-work section; the paper prints a few AmbiEnt items as examples."}
    srcs = set(hits.source)
    md += [f"* {v}" for k, v in notes.items() if any(str(s).endswith(k) for s in srcs)] + [""]
    md += ["## Other matches (not counted as exposure)", ""]
    if len(other):
        g = other.groupby(["channel", "source", "text", "match"]).item_id.apply(lambda x: ", ".join(sorted(set(x)))).reset_index()
        md += ["| channel | source | text | match | items |", "|---|---|---|---|---|"]
        md += [f"| {r.channel} | {r.source} | {r.text} | {r.match} | {r.item_id} |" for r in g.itertuples()]
        md += ["", "\"read result\": a file read by the assistant, which the terminal shows collapsed unless expanded. "
               "\"partial\": only the first 40 characters matched. Internal records and subagent logs are not displayed.", ""]
    else:
        md += ["None.", ""]
    md += ["## Limits of this check", "",
           "* It covers only what passed through the logged Claude Code sessions. Anything seen elsewhere (an editor, a "
           "file browser, a spreadsheet) cannot be detected.",
           "* Matching is on full normalized text, so a heavily reformatted display would be missed; the partial "
           "(prefix) matches above are listed for that reason.", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"logs scanned: {len(logs)}; displayed premises before {a.rater} finished: {len(out)} "
          f"{sorted(out.item_id)}; timing: {n_by}")
    print(f"other matches (not counted): {len(other)} rows, items {sorted(set(other.item_id))}")
    print(f"wrote {OUT_CSV.relative_to(config.ROOT)} and {OUT_MD.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
