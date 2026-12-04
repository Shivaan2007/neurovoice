import json

import pytest
from streamlit.testing.v1 import AppTest

from app import content
from app.content import (
    BANDS,
    band_view,
    headline_numbers,
    higher_reliability,
    leakage_rows,
    load_metrics,
    result_card_html,
    to_percent,
)

METRICS = load_metrics()


def test_every_api_band_has_wording():
    assert set(BANDS) == {"lower", "uncertain", "higher"}
    assert band_view("something new") == BANDS["uncertain"]  # unknown → the cautious wording


@pytest.mark.parametrize("p, pct", [(0.62, 62.0), (-1, 0.0), (7, 100.0), (None, 50.0)])
def test_to_percent_clamps(p, pct):
    assert to_percent(p) == pct


def test_result_card_shows_band_probability_and_cut():
    html = result_card_html(0.62, "higher", 0.6)
    assert "Higher than the model" in html and "0.62" in html and "uncertainty band ends at 0.60" in html
    assert "nv-amber" in html and "left:62.0%" in html
    assert "band ends" not in result_card_html(0.4, "uncertain", None)


def test_result_card_never_uses_verdict_words():
    for band in BANDS:
        text = result_card_html(0.5, band, 0.6).lower()
        assert "you have" not in text and "diagnos" not in text


def test_higher_reliability_quotes_crossfit_not_in_sample():
    meta = json.loads((content.ROOT / "models" / "meta.json").read_text())
    msg = higher_reliability(meta)
    assert f"{meta['band_precision']['higher_crossfit']:.0%}" in msg
    assert "not been measured" in higher_reliability({})


def test_findings_numbers_come_from_results():
    rows = leakage_rows(METRICS)
    demo = METRICS["leakage_demo"]
    assert {r["auroc"] for r in rows} == {
        demo["mdvr_kcl_5s_windows"]["naive_random_auroc"],
        demo["mdvr_kcl_5s_windows"]["speaker_grouped_auroc"],
        demo["uci_3_recordings_per_subject"]["naive_random_auroc"],
        demo["uci_3_recordings_per_subject"]["subject_grouped_auroc"],
    }
    values = [n["value"] for n in headline_numbers(METRICS)]
    assert values[0] == "0.97 → 0.74" and len(values) == 3


def test_findings_survive_missing_results(tmp_path):
    empty = load_metrics(tmp_path / "missing.json")
    assert empty == {} and leakage_rows(empty) == [] and headline_numbers(empty) == []


def test_app_renders_without_the_api():
    at = AppTest.from_file(str(content.ROOT / "app" / "streamlit_app.py"),
                           default_timeout=60).run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert {"Try it", "What we found", "About", "Record", "Upload a file"} <= set(labels)
    page = " ".join(m.value for m in at.markdown)
    assert "North Wind and the Sun" in page and "Not a diagnosis" in at.warning[0].value
