# NeuroVoice

[![ci](https://github.com/Shivaan2007/neurovoice/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivaan2007/neurovoice/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A Parkinson's voice screening-support research prototype that tests how well voice models hold up on speakers and datasets they've never seen.**

> Research prototype. Not a diagnosis, not clinically validated. The deployed model was trained on English speech from 37 people in one dataset and has not been reliably tested on other languages or recording setups.

## Key findings

- **Leakage is the biggest trap.** Splitting 5 s voice windows at random puts the same person in train and test and gives AUROC 0.972. Splitting by speaker gives 0.738 (95% CI 0.585-0.879).
- **Honest performance is modest.** On speakers it never saw, the deployed model reaches speaker-level AUROC 0.777 (95% CI 0.587-0.948) on 37 English speakers. The interval is wide because the cohort is small.
- **A second dataset is confounded.** In the Italian set, patients and controls were not recorded the same way (all 44.1 kHz files and the whole 2016 session are patients), and a single feature that mostly reflects the microphone and room separates them perfectly, so we do not trust its 1.0 scores. Recording differences are also visible between datasets: a classifier tells MDVR-KCL from Italian clips 91.6% of the time.
- **The app says less, on purpose.** Calibrated probabilities, a "higher" band that was right about 74% of the time on other speakers (not the 80% it was tuned to), and "not enough confidence" for everything else.

![Held-out ROC and reliability curve](results/roc_calibration.png)

## How it works

```mermaid
flowchart LR
    A[Audio clip] --> B[Speech check]
    B --> C[16 kHz mono, 5 s windows]
    C --> D[48 acoustic features: MFCC, pitch, jitter, shimmer, HNR]
    D --> E[Calibrated Random Forest]
    E --> F[Average over windows]
    F --> G[Band: higher / not enough confidence]
```

Evaluation uses speaker-grouped cross-validation, speaker-level bootstrap confidence intervals, an unseen-dataset test and confound checks (age, recording conditions, sex, threshold tuning, severity). Every number in this README is checked against `results/` by the test suite, so a stale number fails CI.

**Stack:** Python, scikit-learn, librosa, Praat (parselmouth), FastAPI, Streamlit, Docker, pytest, GitHub Actions.

## Results

Headline numbers come only from speaker-grouped and cross-dataset tests. Naive-split numbers are shown only to measure how much they inflate. AUROC: 0.5 is chance, 1.0 is perfect. CIs are 95%, bootstrapped over speakers.

**Leakage: the same people in train and test inflate scores** (Random Forest, best of LR / SVM / RF in each case)

| Dataset | Naive random split (leaks speakers) | Speaker-grouped split (95% CI) | Inflation | File |
|---|---|---|---|---|
| MDVR-KCL, 5 s windows of read text (37 speakers) | 0.972 | 0.738 (0.585-0.879) | 0.234 | [`results/segment_check.csv`](results/segment_check.csv) |
| UCI tabular, 3 recordings per subject (252 subjects) | 0.949 | 0.833 (0.781-0.882) | 0.116 | [`results/uci_leakage.csv`](results/uci_leakage.csv) |

Many windows per person leak more than three recordings per person. Every model in both files shows the same direction.

**Demo model: MDVR-KCL, held-out speakers only** ([`results/train_cv.csv`](results/train_cv.csv))

| Model | Window AUROC (95% CI) | Speaker-level AUROC (95% CI) | Brier |
|---|---|---|---|
| Logistic regression | 0.526 (0.359-0.696) | 0.577 (0.385-0.770) | 0.247 |
| SVM | 0.660 (0.496-0.826) | 0.729 (0.530-0.909) | 0.225 |
| **Random Forest (deployed)** | **0.716 (0.562-0.877)** | **0.777 (0.587-0.948)** | 0.204 |

Calibrated (sigmoid, nested inside speaker-grouped CV). The app says "higher" above 0.6, a cut tuned until it was right 80% of the time on the held-out windows it was fit on (about 18.5% of windows, from 23 of 37 speakers). That 80% is in-sample. When the cut is chosen on some speakers and checked on others, "higher" was right about 74% of the time overall, and between 15% and 100% depending on the fold, each fold resting on only 4 to 7 speakers (`results/threshold_crossfit.csv`). Treat "higher" as a weak signal. No cut reached 80% for "lower", so the model never says it; everything else is "not enough confidence". See [docs/model_card.md](docs/model_card.md).

Those figures are per 5 s window, but the app averages a whole clip before applying the cut. On held-out speakers, with the cut chosen on other speakers, "higher" was right for 86% of 10 s clips (95% CI 0.633-0.990) and 87% of 15 s clips (0.608-1.000), and it flagged only about a third of the clips from people with Parkinson's (`results/clip_level_check.csv`). This rests on 11 to 14 flagged speakers, so the app keeps quoting the lower 74%.

Calibration did not clearly help: in a before/after comparison the Brier score was 0.195 for the raw forest and 0.206 after calibration, while calibration error went from 0.099 to 0.090 (`results/calibration_before_after.csv`).

**Unseen dataset: trained on MDVR-KCL, tested on Italian read text** ([`results/cross_dataset.csv`](results/cross_dataset.csv))

| Train → test (Random Forest, raw features, zero-shot) | Window AUROC (95% CI) | Speaker-level AUROC |
|---|---|---|
| MDVR-KCL → Italian, all speakers | 0.689 (0.571-0.796) | 0.658 |
| **MDVR-KCL → Italian, no young controls (headline)** | 0.749 (0.622-0.843) | 0.749 |
| MDVR-KCL → Italian, no young controls, 16 kHz files only | 0.749 (0.617-0.860) | 0.781 |
| Italian → MDVR-KCL (model trained on the confounded Italian set) | 0.617 (0.510-0.728) | 0.696 |

The headline is the bold row: on a dataset the model never saw, window AUROC is 0.749 (95% CI 0.622-0.843), 0.749 per speaker, on 46 Italian speakers. **Do not read this as evidence the model recognises Parkinson's.** The Italian recordings are confounded (all 44.1 kHz files and the whole 2016 session are PD; every control is 16 kHz from 2017), and a classifier given the same features can tell MDVR-KCL clips from Italian clips with 91.6% accuracy (95% CI 0.867-0.956) against 61.6% for always guessing the larger dataset (`results/dataset_classifier.csv`), so recording differences are visible to the model. Other settings in the same file: standardising each dataset by its own statistics gives 0.824 (0.713-0.908) but needs statistics from the target dataset, which a single clip in the app cannot supply; adding 20% of Italian speakers to training reaches 0.987 AUROC, which mostly reflects how easily the Italian recording confound is learned (within-Italian scores are 1.0), not better generalisation. A third, Spanish-language dataset (NeuroVoz) is future work; see below.

## Why this project

This rebuild of our unfinished Cal Hacks prototype focuses on honest evaluation: speaker-level splits, unseen-dataset tests, confound checks, calibrated probabilities and stated limits.

## What we got wrong at Cal Hacks

Our Cal Hacks 12.0 (Oct 2025) prototype claimed 87%. The code is lost, so we cannot say how that figure was measured, and we do not claim it came from a random split. What we can show, on the same kind of data, is how easily a flattering number appears and how far it falls under honest testing:

- **Random split, same people in train and test:** AUROC 0.972 on 5 s windows of MDVR-KCL read text. A model can score well here just by recognising each speaker.
- **Split by speaker (the honest version):** 0.738 (95% CI 0.585-0.879), a drop of 0.23.
- **Speaker-level, unseen speakers:** 0.777 (95% CI 0.587-0.948) across 37 speakers, a very wide interval.
- **A dataset the model never saw:** 0.749 (95% CI 0.622-0.843) on Italian read text, but that dataset is recording-confounded, so we do not read it as a real gain (see above).

So the honest picture is an AUROC of roughly 0.7 to 0.78 with intervals that run from about 0.55 to 0.95, not a number near 90%. These are AUROCs, not necessarily the metric behind the old 87%, so this is not a like-for-like comparison, and we do not make one.

## What could fool us (validation checks)

| Check | How we test | Status |
|---|---|---|
| Age | Rerun without Italian young controls (19-29); age-only baseline | done (Italian): age alone scores 0.74 with young controls, 0.56 without |
| Recording conditions | Classifier predicting which dataset a clip came from | done: 91.6% accuracy vs 61.6% chance; Italian PD and controls also differ in recording |
| Segment leakage | 5 s windows of MDVR-KCL, grouped vs random split | done: 0.972 → 0.738 |
| Recording leakage | UCI, 3 recordings per subject, grouped vs random split | done: 0.949 → 0.833 |
| Sex balance | Sex counts per class; subgroup AUROC | done on UCI (sex is not a shortcut there); Italian counts only; no sex data for MDVR-KCL |
| Threshold tuned on test data | Choose the band cut on some speakers, score on others | done: "higher" 80% in-sample → 74% on other speakers |
| Disease severity | Break held-out MDVR-KCL speakers down by Hoehn & Yahr stage (from file names) | done: milder PD scores close to healthy controls |
| Medication state | Not recorded in MDVR-KCL or the Italian set | limitation |
| Small numbers | Speaker-level bootstrap CIs | done for all results above |

All numbers are collected in `results/metrics.json` (built by `experiments/export_metrics.py` from the results files).

**Age.** The Italian healthy group mixes 22 elderly (60-77) and 15 young (19-29) controls, while PD speakers are 40-80, so a model could learn "young voice = healthy". Age alone separates the groups with AUROC 0.74 when young controls are included and 0.56 without them, so the headline runs exclude them. The models still score 0.96 to 1.0 either way, which means age is not what drives that score; the recording differences below are.

**Recording conditions.** In the Italian set every control was recorded at 16 kHz in 2017, while all the 44.1 kHz files and the whole 2016 session are PD. Even with young controls removed and only 16 kHz files kept (36 speakers), every model reaches AUROC 1.0 and a single feature (mean of MFCC 8, which mostly reflects microphone and room) separates PD from healthy on its own. Real speech differences do not separate this cleanly, so those scores reflect how the files were made. We use the Italian set only to show the confound and as a test set, never to train the demo model. We also trained a classifier to guess which dataset a clip came from, using the same features and speaker-grouped CV: it is right 91.6% of the time (95% CI 0.867-0.956) against 61.6% for always guessing the larger dataset (`results/dataset_classifier.csv`). So the features carry recording information, and part of any cross-dataset drop or gain reflects recording differences, not Parkinson's.

**Segment and recording leakage.** Cutting MDVR-KCL read text into 5 s windows and splitting at random puts the same person in train and test: Random Forest AUROC 0.972 against 0.738 when split by speaker, a gap of 0.23. UCI, with 3 recordings per subject, shows the same direction at a smaller size (0.949 against 0.833). This shows one common way hackathon-style numbers get inflated; we do not claim it is what our original version did.

**Sex balance.** Italian speakers by sex (F/M): young controls 2/13, elderly controls 12/10, PD 9/16, so sex differs by class and could act as a shortcut. MDVR-KCL ships without age or sex, so we cannot check it there. UCI does record sex, and it is imbalanced too: 57% of PD subjects are men against 36% of healthy ones. We tested it there with a subject-grouped Random Forest: sex alone scores AUROC 0.565 (95% CI 0.488-0.650, about chance), adding the gender column changes nothing (0.833 against 0.832 without it), and without gender the model scores 0.811 for men and 0.835 for women (`results/uci_sex_check.csv`). So sex is not a shortcut on UCI. That does not carry over to the audio datasets, where we have no sex labels for MDVR-KCL.

**Threshold tuned on test data.** The "higher" cut of 0.6 was tuned until it was right 80% of the time on the held-out windows it is scored on. When the cut is chosen on some speakers and checked on others it is right about 74% of the time, and between 15% and 100% by fold, each fold resting on 4 to 7 speakers.

**Small numbers.** MDVR-KCL has 16 PD speakers. Every headline number carries a 95% interval from resampling speakers, and the intervals are wide (for example window AUROC 0.716, interval 0.562 to 0.877).

**Disease severity.** MDVR-KCL file names carry Hoehn & Yahr stage, the only subgroup label we have for the audio (age and sex are not released). Among the 16 PD speakers, the model's average held-out probability is 0.366 at stage 2 (2 of 8 above 0.5), 0.621 at stage 3 (5 of 6) and 0.734 at stage 4 (2 of 2), against 0.329 for the 21 healthy controls (none above 0.5) (`results/severity_check.csv`). So the model's score tracks severity, and milder Parkinson's sits close to the healthy range. The stage groups are tiny (8, 6 and 2 speakers), so treat this as a pattern to check, not a finding.

**Medication state.** None of the datasets we use records whether patients had taken their medication, so we cannot test its effect. It is a limitation.

## Data

MDVR-KCL (Zenodo), Italian Parkinson's Voice and Speech (IEEE DataPort), NeuroVoz (planned; access by request under a Data Usage Agreement, evaluation only), UCI Parkinson's Disease Classification. Common task: connected speech. See [docs/data_card.md](docs/data_card.md). Datasets are never committed.

## Methods

Audio is resampled to 16 kHz mono, trimmed, and cut into 5 s windows. Features per window: MFCC 1-13 (mean/std/delta), pyin pitch, RMS, spectral centroid, ZCR, plus Praat jitter, shimmer, HNR. As a comparison (not used by the app), wav2vec2-base embeddings mean-pooled per window with logistic regression score window AUROC 0.759 (0.617-0.881) and speaker AUROC 0.842 (0.667-0.973) on the same speaker-grouped CV, against 0.716 (0.562-0.877) and 0.777 (0.587-0.948) for the hand-built Random Forest; the intervals overlap heavily, so this is not a clear gain (`results/embeddings_mdvr.csv`; needs `pip install torch transformers`, not in `requirements.txt`). Logistic regression, SVM and Random Forest; `StratifiedGroupKFold` by speaker; scaling and calibration fit inside training folds only. The app scores each 5 s window of a clip and averages, the same way the model was trained.

## Reproduce

```bash
make install
make reproduce          # MDVR-KCL + UCI: manifest, train, leakage demos, sex check, error analysis, severity
make reproduce-italian  # needs the Italian data: its baseline, unseen-dataset test, dataset classifier
make metrics            # collects every number into results/metrics.json
make reproduce-all      # all three
```

Put each dataset in `data/raw/<name>/` first (`mdvr_kcl`, `uci`, `italian`, and `neurovoz` if you have access); see [docs/data_card.md](docs/data_card.md) for where to download them. Nothing in `data/` is ever committed. Optional extras: `python -m experiments.embeddings_mdvr` (needs `pip install torch transformers`) and `pytest -q` for the tests, which also check that every number in this README matches `results/`.

## Run the app

```bash
pip install -r requirements.txt  # needs ffmpeg installed
uvicorn api.main:app --port 8000 &
streamlit run app/streamlit_app.py
```

The app uses `models/model.joblib` (Random Forest trained on MDVR-KCL). If the model files are missing it falls back to a stub (0.5, "uncertain"). Clips must be 5 to 30 seconds. Before scoring, a speech check (`neurovoice/speech_check.py`) rejects clips that are clearly not someone talking, such as tones, music played at an even volume, noise or silence, because the model has never heard those. It accepted every real recording we have, PD and healthy, and rejected every synthetic non-speech sound we tried (`results/speech_check.csv`, from `python -m experiments.speech_check_calibration`); the limits were set on that same set, and a singing voice can still pass.

On Streamlit Community Cloud, set the main file to `app/cloud.py` (it starts the API itself) and Python to 3.12; `packages.txt` installs ffmpeg.

## Layout

`neurovoice/` library (manifest, features, splits, evaluate, train, predict), `experiments/` one-off studies, `results/` their output CSVs, `models/` the deployed model, `api/` FastAPI, `app/` Streamlit, `docs/`, `tests/`.

## Limitations and ethics

Small cohorts, one language in the deployed model (three across the datasets we study), different recording gear per dataset, medication state uncontrolled, no clinical validation. Not for diagnosis. Uploaded audio is deleted right after prediction. NeuroVoz weights are not shared until its license is confirmed.

## Future work

- **A Spanish-language test (NeuroVoz).** A loader is ready (`neurovoice/neurovoz.py`), written from the corpus paper's file layout. Access is by request under a Data Usage Agreement, and the data would be used for evaluation only.
- **Sex and age subgroups on audio.** MDVR-KCL ships without sex or age, so subgroup AUROC on the deployed model's data is not possible yet.
- **Larger, matched cohorts.** The biggest limit is 37 training speakers recorded on one phone in one room.

## Team

Equal collaborators.

- **Shivaan Bhalla:** project scaffold (features, splits, evaluation, API and app skeleton, CI), the MDVR-KCL leakage demo, calibration, the cross-dataset test and confound checks (dataset classifier, sex balance, severity, cross-fitted band), error analysis and SHAP, the wav2vec2 comparison, the NeuroVoz loader, and the test that keeps README numbers in sync with `results/`.
- **Tejasv Agarwal:** training script and the deployed model (`neurovoice/train.py`), the UCI leakage demo, the Italian dataset reader and the recording-confound finding, the speech check, API and app hardening, pinned dependencies, and the Hugging Face Space deploy.

## License

MIT for code. Datasets keep their own licenses.
