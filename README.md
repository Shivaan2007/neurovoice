# NeuroVoice

[![ci](https://github.com/Shivaan2007/neurovoice/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivaan2007/neurovoice/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**How well can a voice recording point to Parkinson's, once you test it honestly?** A research prototype that checks voice models on people and datasets they have never heard.

> **Not a diagnosis. Not clinically validated.** The model was trained on English speech from 37 people in one dataset and has not been reliably tested on other languages or recording setups.

**[Try the live demo](https://neurovoice-ckfzrx3ajm8vrgwbzsiuub.streamlit.app/)** (it sleeps when unused; if so, click to wake it and wait a minute).

**Jump to:** [Findings](#key-findings) · [How it works](#how-it-works) · [Run the app](#run-the-app) · [Results](#results) · [Can you trust it?](#can-you-trust-it) · [Reproduce](#reproduce) · [Limitations](#limitations-and-ethics)

## Key findings

| Question | Short answer |
|---|---|
| Can a high score be fake? | **Yes.** With the same people in training and testing the score is 0.972. With new people it is 0.738. |
| How good is it on new people? | **Modest.** 0.777 across 37 speakers, and it could plausibly be anywhere from 0.587 to 0.948. |
| Does it work on another dataset? | **We can't tell.** It scores 0.749 on Italian speech, but those recordings are flawed. |
| What does the app tell you? | **"Higher"** or **"not enough confidence"**. It never says you are healthy. |

Scores are AUROC: 0.5 is a coin flip, 1.0 is perfect.

![Held-out ROC and reliability curve](results/roc_calibration.png)

## How it works

```mermaid
flowchart LR
    A[Voice clip] --> B[Is it speech?]
    B --> C[Cut into 5 s pieces]
    C --> D[Measure 48 voice features]
    D --> E[Random Forest]
    E --> F[Average the pieces]
    F --> G[Higher / not enough confidence]
```

1. You read a short passage aloud (5 to 30 seconds).
2. A speech check turns away tones, music, noise and silence.
3. Each 5-second piece is described by 48 measurements, such as pitch and how steady the voice is.
4. A model estimates a probability for each piece, and the app averages them.
5. Above 0.6 the app says "higher". Otherwise it says it is not confident.

**Built with:** Python, scikit-learn, librosa, Praat (parselmouth), FastAPI, Streamlit, Docker, pytest, GitHub Actions.

## Run the app

Needs Python 3.12 and [ffmpeg](https://ffmpeg.org/).

macOS or Linux:

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000 &
streamlit run app/streamlit_app.py
```

Windows (PowerShell), with the last two commands in separate terminals:

```powershell
pip install -r requirements.txt
uvicorn api.main:app --port 8000
```

```powershell
streamlit run app/streamlit_app.py
```

Or with Docker:

```bash
docker build -t neurovoice .
docker run -p 7860:7860 neurovoice   # then open http://localhost:7860
```

On Streamlit Community Cloud, set the main file to `app/cloud.py` (it starts the API itself) and Python to 3.12; `packages.txt` installs ffmpeg.

Temporary copies of uploaded audio are deleted right after scoring, and it is not used for training. The app holds the upload in memory while your session is open. If the model files in `models/` are missing, the app returns a placeholder answer (0.5, "uncertain").

## Results

Words used here:

| Term | Meaning |
|---|---|
| AUROC | How well the model ranks patients above healthy people. 0.5 is chance, 1.0 is perfect. |
| Speaker-grouped split | Everyone in the test is someone the model never trained on. |
| Leakage | The same person in training and testing, which inflates the score. |
| 95% CI | The plausible range for a score, estimated by resampling speakers. |
| Brier score | How far the probabilities are from the truth. Lower is better. |

### 1. Leakage inflates scores

Random Forest, the best of the three models in each case.

| Dataset | Leaky split | Honest split (95% CI) | Inflation | File |
|---|---|---|---|---|
| MDVR-KCL, 5 s pieces of read text (37 speakers) | 0.972 | 0.738 (0.585-0.879) | 0.234 | [`segment_check.csv`](results/segment_check.csv) |
| UCI, 3 recordings per person (252 people) | 0.949 | 0.833 (0.781-0.882) | 0.116 | [`uci_leakage.csv`](results/uci_leakage.csv) |

More pieces per person means more leakage. All three models show the same direction.

### 2. The demo model, on new speakers

[`train_cv.csv`](results/train_cv.csv), MDVR-KCL.

| Model | Per 5 s piece (95% CI) | Per speaker (95% CI) | Brier |
|---|---|---|---|
| Logistic regression | 0.526 (0.359-0.696) | 0.577 (0.385-0.770) | 0.247 |
| SVM | 0.660 (0.496-0.826) | 0.729 (0.530-0.909) | 0.225 |
| **Random Forest (deployed)** | **0.716 (0.562-0.877)** | **0.777 (0.587-0.948)** | 0.204 |

### 3. How much to trust "higher"

| Measured on | How often "higher" was right |
|---|---|
| 5 s pieces, cut tuned and scored on the same data | 80% (too optimistic) |
| **5 s pieces, cut chosen on other speakers (quoted in the app)** | **74%** |
| Whole 10 s clips | 86% of 10 s clips (95% CI 0.633-0.990) |
| Whole 15 s clips | 87% of 15 s clips (0.608-1.000) |

- **Treat "higher" as a weak signal.** Across test groups of 4 to 7 speakers, it was right between 15% and 100% of the time.
- **The clip figures rest on only 11 to 14 flagged speakers**, and only about a third of the clips from people with Parkinson's were flagged. So the app keeps quoting 74%.
- **There is no "lower".** No cut was right 80% of the time for it.

<details>
<summary>Details: the band and calibration</summary>

The app says "higher" above 0.6, a cut tuned until it was right 80% of the time on held-out pieces (about 18.5% of windows, from 23 of 37 speakers). Sources: `results/threshold_crossfit.csv` and `results/clip_level_check.csv`.

Probabilities are calibrated (sigmoid, fit inside the training folds). This did not clearly help: the Brier score was 0.195 for the raw forest and 0.206 after calibration, while calibration error went from 0.099 to 0.090 (`results/calibration_before_after.csv`).

</details>

### 4. A dataset the model never saw

Trained on English (MDVR-KCL), tested on Italian read text. [`cross_dataset.csv`](results/cross_dataset.csv).

| Train → test | Per piece (95% CI) | Per speaker |
|---|---|---|
| MDVR-KCL → Italian, all speakers | 0.689 (0.571-0.796) | 0.658 |
| **MDVR-KCL → Italian, no young controls (headline)** | **0.749 (0.622-0.843)** | **0.749** |
| MDVR-KCL → Italian, no young controls, 16 kHz only | 0.749 (0.617-0.860) | 0.781 |
| Italian → MDVR-KCL | 0.617 (0.510-0.728) | 0.696 |

**This does not show the model recognises Parkinson's.** In the Italian set, patients and controls were not recorded the same way, so the model may be hearing the recording setup.

<details>
<summary>Details: why the Italian set is flawed, and other settings</summary>

- Every control was recorded at 16 kHz in 2017. All the 44.1 kHz files and the whole 2016 session are patients.
- Even with young controls removed and only 16 kHz files kept (36 speakers), every model scores 1.0, and one feature (mean of MFCC 8, mostly microphone and room) separates patients from controls. Real speech differences are not this clean.
- A classifier given the same features can tell which dataset a clip came from with 91.6% accuracy (95% CI 0.867-0.956), against 61.6% for always guessing the larger one (`results/dataset_classifier.csv`).
- We therefore use the Italian set only to show this problem and as a test set, never to train the demo model.
- Standardising each dataset by its own statistics gives 0.824 (0.713-0.908), but a single clip in the app cannot do that.
- Adding 20% of Italian speakers to training gives 0.987, which mostly reflects learning the recording flaw.

</details>

### 5. Changing the recording changes the score

The same held-out voices (first 30 s), changed on purpose. [`noise_robustness.csv`](results/noise_robustness.csv).

| Change to the recording | Per speaker AUROC | Difference from unchanged (95% CI) |
|---|---|---|
| Unchanged | 0.783 | |
| 12 dB quieter | 0.789 | -0.057 to +0.064 |
| Room echo (simulated) | 0.777 | -0.064 to +0.053 |
| MP3 compression | 0.711 | -0.170 to +0.003 |
| Faint noise (30 dB) | 0.688 | -0.262 to +0.044 |
| Clear noise (20 dB) | 0.655 | -0.370 to +0.120 |
| Loud noise (10 dB) | 0.613 | -0.437 to +0.118 |
| **Phone-call sound (300-3400 Hz)** | **0.440** | **-0.538 to -0.158** |

- **Phone-call audio breaks the model:** it does no better than guessing.
- **Noise and MP3 point downwards too,** but with 37 speakers those drops could be chance.
- These changes are simulated. They are not a test on real phones.
- The loud-noise and phone-call rows each include one clip that the app's speech check would reject.

## Can you trust it?

| What could fool us | How we tested | What we found |
|---|---|---|
| Same person in train and test | Split by speaker instead of at random | 0.972 → 0.738 (MDVR-KCL), 0.949 → 0.833 (UCI) |
| Recording setup | Classifier that guesses the dataset | 91.6% accurate: the features carry recording information |
| Noise, compression, phone sound | Change held-out clips on purpose | Phone-call sound breaks it; noise and MP3 may hurt |
| Age | Age-only baseline (Italian) | Age alone scores 0.74 with young controls, 0.56 without, so we exclude them |
| Sex | Sex-only model (UCI) | Not a shortcut there; unknown for MDVR-KCL |
| Cut tuned on test data | Choose it on some speakers, score on others | 80% falls to 74% |
| Disease severity | Break down by Hoehn & Yahr stage | Milder Parkinson's scores close to healthy |
| Medication | Not recorded in the audio datasets | Cannot be tested |
| Small numbers | Resample speakers | Wide ranges on every result |

<details>
<summary>Details: severity, sex and a comparison model</summary>

**Severity.** Among the 16 patients in MDVR-KCL, the average held-out probability is 0.366 at stage 2 (2 of 8 above 0.5), 0.621 at stage 3 (5 of 6) and 0.734 at stage 4 (2 of 2), against 0.329 for the 21 healthy controls (none above 0.5) (`results/severity_check.csv`). The groups are tiny, so treat this as a pattern to check.

**Sex.** UCI is imbalanced (57% of patients are men against 36% of healthy people), but sex alone scores 0.565 (95% CI 0.488-0.650, about chance), adding it changes nothing (0.833 against 0.832), and without it the model scores 0.811 for men and 0.835 for women (`results/uci_sex_check.csv`). In the Italian set, sex counts differ by class. MDVR-KCL has no sex labels.

**A heavier model.** wav2vec2 embeddings with logistic regression score 0.759 (0.617-0.881) per piece and 0.842 (0.667-0.973) per speaker, against 0.716 and 0.777 for our Random Forest. The ranges overlap heavily, so the app does not use it (`results/embeddings_mdvr.csv`).

</details>

## What we got wrong at Cal Hacks

This project rebuilds our unfinished Cal Hacks 12.0 prototype (Oct 2025), which claimed 87%. The code is lost, so we cannot say how that figure was measured. On the same kind of data, here is how far a flattering number falls:

| Test | AUROC |
|---|---|
| Same people in train and test | 0.972 |
| Split by speaker | 0.738 (95% CI 0.585-0.879), a drop of 0.23 |
| Per speaker, new people | 0.777 (95% CI 0.587-0.948) |
| A dataset never seen (recording-flawed, see above) | 0.749 (95% CI 0.622-0.843) |

The honest picture is roughly 0.7 to 0.78 with wide ranges, not near 90%. AUROC may not be the measure behind the old 87%, so this is not a like-for-like comparison.

## Data

| Dataset | Language | Used for |
|---|---|---|
| MDVR-KCL | English | Training the demo model |
| Italian Parkinson's Voice and Speech | Italian | Testing only |
| UCI Parkinson's Disease Classification | Turkish speakers | Leakage and sex checks |
| NeuroVoz | Spanish | Not obtained (future work) |

Sources and licences: [data card](docs/data_card.md). Model details: [model card](docs/model_card.md). Datasets are never committed.

## Reproduce

Put each dataset in `data/raw/<name>/` (`mdvr_kcl`, `uci`, `italian`), then:

```bash
make install
make reproduce          # MDVR-KCL and UCI: training, leakage demos, checks
make reproduce-italian  # Italian baseline and unseen-dataset test
make metrics            # collect every number into results/metrics.json
make reproduce-all      # all of the above
```

Retraining on a different machine can move a score in the third decimal: we have seen the deployed model's speaker AUROC come out as 0.774 instead of 0.777.

`pytest -q` runs the tests, including checks that the numbers quoted here match `results/`. The wav2vec2 comparison is optional: `pip install torch transformers`, then `python -m experiments.embeddings_mdvr`.

## Project layout

| Folder | What's in it |
|---|---|
| `neurovoice/` | Library: features, splits, training, prediction, speech check |
| `experiments/` | One script per study |
| `results/` | Their output tables and figures |
| `models/` | The deployed model |
| `api/`, `app/` | FastAPI service and Streamlit screen |
| `docs/`, `tests/` | Model card, data card, tests |

## Limitations and ethics

- **Not for diagnosis.** No clinical validation.
- **Small:** 37 training speakers, recorded on one phone in one room, in one language.
- **Sensitive to the recording:** phone-call audio in particular.
- **Not controlled:** age, sex and medication.
- **Milder Parkinson's** can look like a healthy voice to this model.
- **Privacy:** Temporary copies of uploaded audio are deleted right after scoring, and it is not used for training. The app holds the upload in memory while your session is open.

## Future work

- **A Spanish test (NeuroVoz).** The loader is written (`neurovoice/neurovoz.py`) but untested on real files; access needs a Data Usage Agreement.
- **Sex and age breakdowns on audio**, which MDVR-KCL does not allow.
- **Larger, matched groups** of speakers.
- **A test on real devices.** The recording-change test above is simulated.

## Team

Equal collaborators.

- **Shivaan Bhalla:** project scaffold (features, splits, evaluation, API and app skeleton, CI), the MDVR-KCL leakage demo, calibration, the cross-dataset test and confound checks (dataset classifier, sex balance, severity, cross-fitted band), error analysis and SHAP, the wav2vec2 comparison, the NeuroVoz loader, and the test that keeps README numbers in sync with `results/`.
- **Tejasv Agarwal:** training script and the deployed model (`neurovoice/train.py`), the UCI leakage demo, the Italian dataset reader and the recording-confound finding, the speech check, API and app hardening, pinned dependencies, and demo hosting.

## License

MIT for code. Datasets keep their own licenses.
