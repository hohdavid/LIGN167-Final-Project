"""FINAL mode must refuse synthetic inputs, even when they are copied into the real folders."""
import shutil

import pytest

from ambig import analysis, config, guard


def _redirect(monkeypatch, tmp_path):
    for name in ["HUMAN_OUT", "HUMAN_RAW", "LLM_OUT", "LLM_RAW", "TYPES_DIR"]:
        monkeypatch.setattr(config, name, tmp_path / name)
    for d in (config.HUMAN_RAW, config.HUMAN_OUT, config.LLM_OUT):
        d.mkdir(parents=True, exist_ok=True)
    config.LLM_RAW.mkdir(parents=True, exist_ok=True)
    (config.TYPES_DIR / "raw").mkdir(parents=True)


@pytest.mark.skipif(not (config.SYNTH / "human_ratings" / "item_means.csv").exists(), reason="run make_synthetic first")
def test_final_mode_refuses_synthetic_copies(monkeypatch, tmp_path):
    _redirect(monkeypatch, tmp_path)
    for f in ["item_means.csv", "ratings_long.csv"]:
        shutil.copy(config.SYNTH / "human_ratings" / f, config.HUMAN_OUT / f)
    for f in ["item_scores.csv", "item_scores_long.csv", "prompt_meta.csv"]:
        shutil.copy(config.SYNTH / "llm_outputs" / f, config.LLM_OUT / f)
    for f in (config.SYNTH / "human_ratings" / "raw").iterdir():
        shutil.copy(f, config.HUMAN_RAW / f.name)
    with pytest.raises(guard.SyntheticDataError):
        analysis.load_inputs("final")
    # even with the raw files removed, the SYNTH- model names in prompt_meta give it away
    for f in config.HUMAN_RAW.iterdir():
        f.unlink()
    with pytest.raises(guard.SyntheticDataError):
        analysis.load_inputs("final")


def test_final_mode_without_data_says_what_is_missing(monkeypatch, tmp_path):
    _redirect(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="missing inputs"):
        analysis.load_inputs("final")


@pytest.mark.skipif(not (config.SYNTH / "human_ratings" / "item_means.csv").exists(), reason="run make_synthetic first")
def test_ceiling_is_average_over_all_raters():
    from ambig import ratings
    inp = analysis.load_inputs("synthetic")
    c = analysis.human_ceiling(inp)
    per_rater = ratings.rater_vs_rest(ratings.wide(inp.ratings_long).reindex(columns=inp.items))
    assert c.n_raters.iloc[0] == len(per_rater) > 1
    assert analysis.ceiling_value(c) == pytest.approx(per_rater.spearman_vs_rest.mean())


@pytest.mark.skipif(not (config.SYNTH / "human_ratings" / "item_means.csv").exists(), reason="run make_synthetic first")
def test_types_are_optional(monkeypatch, tmp_path):
    """Type labeling was dropped: with no item_types.csv everything type-related is skipped, without errors."""
    inp = analysis.load_inputs("synthetic")
    inp.types = None
    assert analysis.by_type(inp).empty
    err = analysis.error_analysis(inp)
    assert "type" not in err and len(err) == 20
    monkeypatch.setattr(config, "SYNTH", tmp_path)          # a types folder with a report but no final labels
    (tmp_path / "types").mkdir()
    (tmp_path / "types" / "types_report.json").write_text('{"n_overlap": 50}')
    assert analysis._types_report("synthetic") == {}
