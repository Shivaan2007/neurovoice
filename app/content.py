"""Words and numbers the app shows, kept apart from Streamlit so they can be tested."""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "metrics.json"
FIGURE_PATH = ROOT / "results" / "roc_calibration.png"
REPO_URL = "https://github.com/Shivaan2007/neurovoice"

# The passage the MDVR-KCL speakers read (a standard public-domain phonetics text), so
# app users give the model the same kind of speech it was trained on.
PASSAGE = (
    "The North Wind and the Sun were disputing which was the stronger, when a traveler "
    "came along wrapped in a warm cloak. They agreed that the one who first succeeded in "
    "making the traveler take his cloak off should be considered stronger than the other."
)

BANDS = {
    "higher": {
        "tone": "amber",
        "label": "Higher than the model's uncertainty band",
        "summary": "A weak signal, not a finding about you. Many things change a voice "
                   "(a cold, tiredness, the microphone), and some people without "
                   "Parkinson's land here too.",
    },
    "uncertain": {
        "tone": "neutral",
        "label": "Not enough confidence to say",
        "summary": "The model is not confident either way. This is the most common result, "
                   "and it is the honest one for a model trained on 37 people.",
    },
    "lower": {
        "tone": "green",
        "label": "Lower than the model's uncertainty band",
        "summary": "The model leans away from Parkinson's, but it cannot rule anything out.",
    },
}


def band_view(band: str) -> dict:
    return BANDS.get(band, BANDS["uncertain"])


def to_percent(p) -> float:
    """Position on a 0-100 bar; anything odd lands in the middle instead of breaking the page."""
    try:
        return round(min(max(float(p), 0.0), 1.0) * 100, 1)
    except (TypeError, ValueError):
        return 50.0


def result_card_html(probability: float, band: str, high: float | None) -> str:
    v = band_view(band)
    cut = (f'<div class="nv-cut" style="left:{to_percent(high)}%"></div>'
           f'<div class="nv-cut-label" style="left:{to_percent(high)}%">'
           f"uncertainty band ends at {float(high):.2f}</div>") if high is not None and high < 1 else ""
    return (
        f'<div class="nv-card nv-{v["tone"]}">'
        f'<div class="nv-band">{escape(v["label"])}</div>'
        f'<div class="nv-bar">{cut}'
        f'<div class="nv-dot" style="left:{to_percent(probability)}%"></div></div>'
        '<div class="nv-scale"><span>0</span><span>calibrated probability '
        f"<b>{to_percent(probability) / 100:.2f}</b></span><span>1</span></div>"
        f'<p class="nv-summary">{escape(v["summary"])}</p>'
        "</div>"
    )


def higher_reliability(meta: dict) -> str:
    """Honest, cross-fitted reliability of the "higher" band, read from the model's metadata."""
    bp = meta.get("band_precision", {})
    est = bp.get("higher_crossfit")
    folds = [f for f in bp.get("crossfit_higher_per_fold", []) if f]
    if est is None:
        return "How often this level is right on new people has not been measured."
    spread = (f" It ranged from {min(folds):.0%} to {max(folds):.0%} across test groups."
              if folds else "")
    return (f"On speakers the model had never heard, this level was right about {est:.0%} "
            f"of the time, tested on a small group of speakers.{spread}")


def load_metrics(path: Path = METRICS_PATH) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def leakage_rows(metrics: dict) -> list[dict]:
    """AUROC with a random split vs a by-person split, for the leakage chart."""
    demo = metrics.get("leakage_demo", {})
    rows = []
    for key, name, grouped in [
        ("mdvr_kcl_5s_windows", "MDVR-KCL (English speech)", "speaker_grouped_auroc"),
        ("uci_3_recordings_per_subject", "UCI (sustained vowels)", "subject_grouped_auroc"),
    ]:
        d = demo.get(key)
        if d and "naive_random_auroc" in d and grouped in d:
            rows.append({"dataset": name, "split": "Random split (leaky)",
                         "auroc": d["naive_random_auroc"]})
            rows.append({"dataset": name, "split": "Split by person (honest)",
                         "auroc": d[grouped]})
    return rows


def headline_numbers(metrics: dict) -> list[dict]:
    """The three numbers at the top of the findings tab; missing ones are skipped."""
    out = []
    mdvr = metrics.get("leakage_demo", {}).get("mdvr_kcl_5s_windows", {})
    if {"naive_random_auroc", "speaker_grouped_auroc"} <= mdvr.keys():
        out.append({"label": "Leaky test → honest test",
                    "value": f"{mdvr['naive_random_auroc']:.2f} → "
                             f"{mdvr['speaker_grouped_auroc']:.2f}",
                    "help": "AUROC on MDVR-KCL: random split vs split by speaker."})
    unseen = metrics.get("unseen_speakers_mdvr_kcl_random_forest", {})
    if "auroc_speaker" in unseen:
        out.append({"label": "New speakers (AUROC)",
                    "value": f"{unseen['auroc_speaker']:.2f}",
                    "help": "Speaker-level AUROC on people it never heard. 0.5 is chance."})
    clf = metrics.get("dataset_classifier", [])
    best = max((c for c in clf if "window_accuracy" in c),
               key=lambda c: c["window_accuracy"], default=None)
    if best:
        out.append({"label": "Datasets told apart",
                    "value": f"{best['window_accuracy']:.0%}",
                    "help": "Accuracy at telling MDVR-KCL clips from Italian clips, "
                            f"against {best['chance_majority_class']:.0%} by guessing."})
    return out
