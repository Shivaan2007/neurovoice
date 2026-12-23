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
    band_view,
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
.nv-hero h1 {margin-bottom: .2rem}
.nv-hero p {color: #52606d; font-size: 1.05rem; margin-top: 0}
.nv-passage {font-family: Georgia, serif; font-size: 1.2rem; line-height: 1.7;
  padding: 1.1rem 1.3rem; border-left: 4px solid #3b5bdb; background: #f3f5f9;
  border-radius: 6px}
.nv-card {border-radius: 12px; padding: 1.2rem 1.4rem 1rem; margin: .6rem 0 1rem;
  border: 1px solid #d9dee7; background: #fafbfc}
.nv-card.nv-amber {border-color: #f0b429; background: #fffbea}
.nv-card.nv-green {border-color: #57ae5b; background: #f0fff4}
.nv-band {font-size: 1.45rem; font-weight: 650; margin: 0 0 2rem}
.nv-bar {position: relative; height: 10px; border-radius: 5px;
  background: linear-gradient(90deg, #d9e2ec, #bcccdc 60%, #f7c948)}
.nv-dot {position: absolute; top: -5px; width: 20px; height: 20px; margin-left: -10px;
  border-radius: 50%; background: #1f2933; border: 3px solid #fff;
  box-shadow: 0 1px 4px rgba(0,0,0,.35)}
.nv-cut {position: absolute; top: -6px; height: 22px; border-left: 2px dashed #7b8794}
.nv-cut-label {position: absolute; top: -26px; transform: translateX(-50%);
  font-size: .72rem; color: #7b8794; white-space: nowrap}
.nv-scale {display: flex; justify-content: space-between; font-size: .8rem;
  color: #7b8794; margin-top: .45rem}
.nv-summary {margin: .9rem 0 0}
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


def analyse(audio) -> tuple[bool, dict | str]:
    """POST the clip once; Streamlit reruns the script on every click, so cache by content."""
    data = audio.getvalue()
    key = hashlib.sha1(data).hexdigest()
    done = st.session_state.setdefault("results", {})
    if key not in done:
        with st.spinner("Listening to your clip... this can take up to a minute."):
            try:
                r = requests.post(f"{API}/predict",
                                  files={"file": (audio.name or "rec.wav", data)},
                                  timeout=TIMEOUT_S)
                done[key] = (True, r.json()) if r.ok else (False, error_detail(r))
            except requests.RequestException:
                # not cached: the service may just be starting up
                return False, "Could not reach the prediction service. Please try again."
    return done[key]


def show_result(res: dict, meta: dict) -> None:
    st.markdown(result_card_html(res["probability"], res["band"], meta.get("high")),
                unsafe_allow_html=True)
    if res["band"] == "higher":
        st.info(higher_reliability(meta))
    st.caption(res["notice"])
    st.caption("Your audio was deleted right after the prediction.")


def try_it_tab(meta: dict) -> None:
    st.subheader("1. Read this aloud")
    st.markdown(f'<div class="nv-passage">{PASSAGE}</div>', unsafe_allow_html=True)
    st.caption("This is the passage the people in the training data read. Use a quiet room, "
               "hold the phone or mic at a normal distance, and read at your usual pace. "
               "About 10 to 20 seconds is ideal; 5 is the minimum.")

    st.subheader("2. Record or upload")
    rec_tab, up_tab = st.tabs(["Record", "Upload a file"])
    with rec_tab:
        recorded = st.audio_input("Press the microphone, read the passage, press stop")
    with up_tab:
        uploaded = st.file_uploader("WAV, MP3, M4A or WEBM, up to 20 MB",
                                    type=["wav", "mp3", "m4a", "webm"])
    audio = recorded or uploaded
    if audio is None:
        st.caption("Only speech works: music, tones, noise and silence are turned away.")
        return

    st.subheader("3. Result")
    ok, out = analyse(audio)
    if ok:
        show_result(out, meta)
    elif "doesn't sound like someone reading aloud" in out:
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
                            scale=alt.Scale(range=["#bcccdc", "#3b5bdb"])),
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
                           f"never says \"{band_view('lower')['label'].lower()}\"."
                           if meta.get("low", 0) <= 0 else "")
            st.markdown(f"**\"Higher\" band.** Right about {bp['higher_crossfit']:.0%} of the "
                        "time on unseen speakers, much less in some test groups." + never_lower)
    else:
        st.caption("Model details are unavailable right now.")
    st.markdown("**Not reliably tested.** Other languages, microphones or rooms. Expect lower "
                "performance there. Age, sex and medication are not controlled.")
    st.markdown("**Privacy.** Your clip is sent to this app's own server, scored, and deleted "
                "right away. Nothing is stored or used for training.")
    st.markdown(f"**Code, data sources and full results.** [GitHub]({REPO_URL})")
    if meta:
        with st.expander("Raw model details"):
            st.json(meta)


st.set_page_config(page_title="NeuroVoice", page_icon="🎙️", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="nv-hero"><h1>NeuroVoice</h1><p>How far can a voice recording '
            "go in spotting Parkinson's, once you test it honestly?</p></div>",
            unsafe_allow_html=True)
st.warning("Research prototype. Not a diagnosis. Trained on English speech from 37 people "
           "in one dataset, with no clinical validation. Talk to a doctor with any concerns.")

meta = model_meta()
tab_try, tab_found, tab_about = st.tabs(["Try it", "What we found", "About"])
with tab_try:
    try_it_tab(meta)
with tab_found:
    findings_tab()
with tab_about:
    about_tab(meta)
