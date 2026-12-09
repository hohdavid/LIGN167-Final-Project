import base64
import json

import pandas as pd
import pytest

from ambig import checksum, config, guard, ratings, seq

IDS = [f"q{i:03d}" for i in range(1, 211)]


def make_block(name="Alex O'Neil", value=lambda iid, rep: 3, notes=None):
    s = seq.build_rating_sequence(IDS, seq.person_seed(name, seq.RATE_SALT), 10, 40)
    toks = [f"{i}{'*' if rep else ''}:{value(i, rep)}" for i, rep in s]
    return checksum.make_block("AMBIG-RATINGS v1", [
        ("tool", "rate.html v1"), ("rater", name), ("seed", "0"), ("started", "a"), ("finished", "b"),
        ("screens", str(len(s))), ("ratings", ",".join(toks)), ("seconds", ",".join(["5"] * len(s))),
        ("notes_b64", base64.b64encode(json.dumps(notes or {}).encode()).decode())])


def parsed(text):
    sub = ratings.parse_block_text(text, "t")
    ratings.check_submission(sub, IDS)
    return sub


def test_valid_block_has_no_problems_or_warnings():
    sub = parsed(make_block())
    assert sub.problems == [] and sub.warnings == [] and sub.checksum_ok


def test_tampered_block_fails_checksum():
    text = make_block().replace(":3,", ":4,", 1)
    assert any("checksum" in p for p in parsed(text).problems)


def test_smart_quotes_and_crlf_are_tolerated():
    text = make_block().replace("O'Neil", "O’Neil").replace("\n", "\r\n") + "   "
    sub = parsed(text)
    assert sub.checksum_ok and sub.checksum_note == "smart quotes straightened"


def test_incomplete_block_is_flagged():
    text = make_block()
    lines = text.split("\n")
    lines = [ln if not ln.startswith("ratings:") else ",".join(ln.split(",")[:100]) for ln in lines]
    assert any("incomplete" in p for p in parsed("\n".join(lines)).problems)


def test_first_rating_is_used_for_repeats():
    sub = parsed(make_block(value=lambda iid, rep: 5 if rep else 2))
    long = ratings.to_long([sub])
    assert (long.rating == 2).all() and (long.repeat_rating.dropna() == 5).all()
    assert long.repeat_rating.notna().sum() == 10 and len(long) == 210


def test_reliability_perfect_agreement():
    subs = [parsed(make_block(name=n, value=lambda iid, rep: int(iid[1:]) % 5 + 1)) for n in ["A a", "B b", "C c"]]
    rel = ratings.reliability_summary(ratings.to_long(subs))
    assert rel["krippendorff_alpha_ordinal"] == pytest.approx(1.0)
    assert rel["mean_pairwise_spearman"] == pytest.approx(1.0)
    assert all(r["exact_agreement"] == 1.0 for r in rel["test_retest"])


def test_multiple_blocks_in_one_paste(tmp_path):
    (tmp_path / "x.txt").write_text("hi\n" + make_block("A a") + "\n\nand\n" + make_block("B b") + "\nbye")
    subs = ratings.read_raw_dir(tmp_path)
    assert [s.rater for s in subs] == ["A a", "B b"] and all(s.checksum_ok for s in subs)


def test_guard_refuses_synthetic(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(guard.MARK + "\n" + make_block("SYNTH-Rater"))
    with pytest.raises(guard.SyntheticDataError):
        guard.check_final_inputs([p])
    with pytest.raises(guard.SyntheticDataError):
        guard.check_final_inputs([config.SYNTH / "anything.csv"])
    clean = tmp_path / "ok.txt"
    clean.write_text(make_block("Real Person"))
    guard.check_final_inputs([clean])  # no error


def test_sample_ids_do_not_encode_group():
    from ambig import data
    s = data.load_sample()
    assert len(s) == 210 and s.item_id.is_unique and (s.groupby("group").size() == 70).all()
    # ids were assigned after shuffling: group should not be sorted by id
    assert s.sort_values("item_id").group.diff().fillna(0).ne(0).sum() > 50
    assert s.premise.nunique() == 210 and not s.hypothesis_flag.any()
