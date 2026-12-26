import hashlib
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.content import (  # noqa: E402
    FIGURE_PATH,
    PASSAGE,
    REPO_URL,
    headline_numbers,
    higher_reliability,
    leakage_rows,
    load_metrics,
    result_card_html,
)

API = "http://localhost:8000"
TIMEOUT_S = 60  # feature extraction (pyin) can take a while on a slow host

CSS = """
<style>
header[data-testid="stHeader"] {background: transparent}
.block-container, [data-testid="stMainBlockContainer"] {padding-top: 2.2rem; max-width: 44rem}
h1, h2, h3, h4, .nv-title, .nv-band {font-family: Georgia, "Times New Roman", serif !important}
.nv-hero {border-bottom: 3px solid #0f766e; padding-bottom: .7rem}
.nv-title {font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: #134e4a}
.nv-hero p {color: #52605e; margin: .35rem 0 0}
.nv-notice {font-size: .88rem; color: #7c4a03; background: #fdf3dc; border-radius: 8px;
  padding: .5rem .8rem; margin: .2rem 0}
.nv-step {font-weight: 600; margin: .2rem 0 .1rem}
.nv-passage {font-family: Georgia, serif; font-size: 1.08rem; line-height: 1.6;
  padding: .9rem 1.1rem; background: #fff; border: 1px solid #e4dfd3; border-radius: 12px}
.nv-card {border-radius: 14px; padding: 1.2rem 1.3rem; margin: .4rem 0 .8rem;
  background: #fff; border: 1px solid #e4dfd3; border-top: 6px solid #94a3a0}
.nv-card.nv-amber {border-top-color: #d97706}
.nv-card.nv-green {border-top-color: #0f766e}
.nv-band {font-size: 1.4rem; font-weight: 700; line-height: 1.25}
.nv-summary {margin: .4rem 0 1.2rem; color: #3f4f4c}
.nv-bar {position: relative; margin-bottom: 2.6rem; height: 12px; border-radius: 6px; background: #e7e3d8}
.nv-fill {height: 100%; border-radius: 6px; background: #94a3a0}
.nv-amber .nv-fill {background: #d97706}
.nv-green .nv-fill {background: #0f766e}
.nv-cut {position: absolute; top: -5px; height: 22px; border-left: 2px solid #17252a}
.nv-cut-label {position: absolute; top: 20px; transform: translateX(-50%);
  font-size: .75rem; color: #52605e; white-space: nowrap}
.nv-score {margin: 0; font-size: .95rem}
.nv-score b {font-size: 1.6rem; color: #17252a}
.nv-fine {font-size: .8rem; color: #6b7775}
</style>
"""


def error_detail(r: requests.Response) -> str:
    try:
        return r.json().get("detail", "Something went wrong.")
    except ValueError:  # non-JSON error, e.g. a proxy error page
        return f"Something went wrong (HTTP {r.status_code})."


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_meta() -> dict:
    # Raises when the API is not up yet, so a failure is never cached.
    return requests.get(f"{API}/model-info", timeout=5).json().get("meta", {})


def model_meta() -> dict:
    try:
        return _fetch_meta()
    except Exception:
        return {}


def analyse(audio) -> tuple[int, dict | str]:
    """(HTTP status, result or error message); status 0 if the service is unreachable.

    Streamlit reruns the script on every click, so each clip is posted once, cached by content.
    """
    data = audio.getvalue()
    key = hashlib.sha1(data).hexdigest()
    done = st.session_state.setdefault("results", {})
    if key not in done:
        with st.spinner("Listening to your clip... this can take up to a minute."):
            try:
                r = requests.post(f"{API}/predict",
                                  files={"file": (audio.name or "rec.wav", data)},
                                  timeout=TIMEOUT_S)
                done[key] = (r.status_code, r.json() if r.ok else error_detail(r))
            except requests.RequestException:
                # not cached: the service may just be starting up
                return 0, "Could not reach the prediction service. Please try again."
    return done[key]


def show_result(res: dict, meta: dict) -> None:
    st.markdown(result_card_html(res["probability"], res["band"], meta.get("high")),
                unsafe_allow_html=True)
    if res["band"] == "higher":
        st.info(higher_reliability(meta))
    st.caption(res["notice"])
    st.caption("Temporary copies of your audio were deleted after scoring.")


def try_it_tab(meta: dict) -> None:
    st.markdown('<p class="nv-step">Press record and read this aloud</p>'
                f'<div class="nv-passage">{PASSAGE}</div>', unsafe_allow_html=True)
    recorded = st.audio_input("Press the microphone to start, press stop when you finish",
                              label_visibility="collapsed")
    st.caption("Quiet room, normal distance, usual pace. 10 to 20 seconds is ideal, "
               "5 is the minimum.")
    with st.expander("Or upload a recording"):
        uploaded = st.file_uploader("WAV, MP3, M4A or WEBM, up to 20 MB",
                                    type=["wav", "mp3", "m4a", "webm"])
    audio = recorded or uploaded
    if audio is None:
        return

    st.subheader("Your result")
    status, out = analyse(audio)
    if status == 200:
        show_result(out, meta)
    elif status == 422:  # the speech check turned the clip away
        st.warning(out + " Try again in a quieter spot, reading the passage above.")
    else:
        st.error(out)


def findings_tab() -> None:
    metrics = load_metrics()
    st.write("We built a voice model for Parkinson's and then tried hard to catch it "
             "cheating. Here is what we found.")
    nums = headline_numbers(metrics)
    if nums:
        for col, n in zip(st.columns(len(nums)), nums):
            col.metric(n["label"], n["value"], help=n["help"])

    st.markdown("#### 1. The usual test flatters the model")
    st.write("If clips from the same person end up in both training and testing, the model "
             "can recognise the *person* instead of the disease. Splitting by person removes "
             "that shortcut, and the score falls.")
    rows = leakage_rows(metrics)
    if rows:
        df = pd.DataFrame(rows)
        bars = alt.Chart(df).mark_bar().encode(
            x=alt.X("auroc:Q", title="AUROC (0.5 = guessing, 1 = perfect)",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("split:N", title=None, sort=None, axis=None),
            row=alt.Row("dataset:N", title=None, header=alt.Header(labelAngle=0,
                                                                     labelAlign="left")),
            color=alt.Color("split:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(range=["#d6d0c1", "#0f766e"])),
            tooltip=["dataset", "split", alt.Tooltip("auroc:Q", format=".3f")],
        ).properties(height=70)
        st.altair_chart(bars, width="stretch")

    st.markdown("#### 2. On new people, the model is only modestly better than guessing")
    unseen = metrics.get("unseen_speakers_mdvr_kcl_random_forest", {})
    score = (f"scores {unseen['auroc_speaker']:.2f} AUROC per speaker"
             if "auroc_speaker" in unseen else "is only modestly better than guessing")
    st.write(f"Tested only on speakers it never heard, the deployed model {score}. The "
             "interval is wide because there were only 37 people. It mostly picks up more "
             "advanced Parkinson's; milder cases score close to healthy.")
    if FIGURE_PATH.exists():
        st.image(str(FIGURE_PATH), caption="Left: how well it separates groups on new "
                 "speakers. Right: whether its probabilities can be taken at face value.")

    st.markdown("#### 3. One dataset fooled every model")
    st.write("In a public Italian dataset, patients and healthy volunteers were recorded at "
             "different times with different settings. Models scored a perfect 1.0 there, "
             "but they were learning the recording setup, not the disease. We use it only as "
             "a test set and a warning example.")

    st.markdown("#### What this means")
    st.write("Voice may carry a real signal, but small datasets make it very easy to fool "
             "yourself. That is why this app shows a calibrated probability, says \"not "
             "enough confidence\" most of the time, and never gives a verdict.")


def about_tab(meta: dict) -> None:
    st.markdown("**What it is.** A research prototype built to test how voice models hold up "
                "on people and datasets they have never seen. Not a diagnosis, not clinically "
                "validated.")
    if meta:
        cv, bp = meta.get("cv", {}), meta.get("band_precision", {})
        st.markdown(f"**Trained on.** {meta.get('trained_on', 'unknown')} "
                    f"({meta.get('n_speakers', '?')} speakers).")
        if cv:
            st.markdown(f"**On speakers it had never heard.** AUROC {cv.get('auroc_window')} "
                        f"per 5 s window (95% CI {cv.get('window_ci95')}), "
                        f"{cv.get('auroc_speaker')} per speaker. 0.5 is chance.")
        if bp.get("higher_crossfit") is not None:
            never_lower = (" No cut was reliable enough to reassure anyone, so this version "
                           "never tells anyone they look healthy."
                           if meta.get("low", 0) <= 0 else "")
            st.markdown(f"**\"Higher\" band.** Right about {bp['higher_crossfit']:.0%} of the "
                        "time on unseen speakers, much less in some test groups." + never_lower)
    else:
        st.caption("Model details are unavailable right now.")
    st.markdown("**Not reliably tested.** Other languages, microphones or rooms. Expect lower "
                "performance there. In simulations, phone-call quality audio made the model no "
                "better than guessing, so record directly on your device. Age, sex and "
                "medication are not controlled.")
    st.markdown("**Privacy.** Your clip is sent to this app's own server and scored. Its "
                "temporary copies are then deleted, and it is not used for training. The "
                "upload stays in the app's memory while your session is open.")
    st.markdown(f"**Code, data sources and full results.** [GitHub]({REPO_URL})")
    if meta:
        with st.expander("Raw model details"):
            st.json(meta)


st.set_page_config(page_title="NeuroVoice", page_icon="🎙️", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="nv-hero"><div class="nv-title">NeuroVoice</div>'
            "<p>Can a voice recording point to Parkinson's? We tested it honestly.</p></div>"
            '<div class="nv-notice"><b>Research prototype. Not a diagnosis.</b> '
            "Talk to a doctor about any concerns.</div>", unsafe_allow_html=True)

meta = model_meta()
tab_try, tab_found, tab_about = st.tabs(["Try it", "What we found", "About"])
with tab_try:
    try_it_tab(meta)
with tab_found:
    findings_tab()
with tab_about:
    about_tab(meta)
