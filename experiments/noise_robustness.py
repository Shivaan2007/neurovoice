"""How much do noise, compression and other recording changes move the model's score?

Each held-out speaker's first 30 s (the app's longest clip) is changed on purpose, then
scored by a model trained on the other speakers' unchanged audio, with the same folds and
calibration as train.py. The changes are simulated, so this is not a test on real phones.

Output: results/noise_robustness.csv. Run: python -m experiments.noise_robustness
"""
import io
import json
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import butter, fftconvolve, sosfiltfilt
from sklearn.metrics import roc_auc_score

from neurovoice.config import MANIFEST_PATH, META_PATH, ROOT, SAMPLE_RATE, SEED
from neurovoice.evaluate import speaker_bootstrap_ci
from neurovoice.features import load_audio, window_features
from neurovoice.speech_check import NotSpeechError, check_speech
from neurovoice.splits import grouped_splits
from neurovoice.train import META_COLS, calibrated, load_windows, make_models

CLIP_SECONDS = 30


def add_noise(y, snr_db, seed=SEED):
    """White noise at the given signal-to-noise ratio."""
    noise = np.random.default_rng(seed).standard_normal(len(y))
    scale = np.sqrt(np.mean(y**2) / (np.mean(noise**2) * 10 ** (snr_db / 10)))
    return (y + scale * noise).astype(np.float32)


def quieter(y, db=12):
    return (y * 10 ** (-db / 20)).astype(np.float32)


def phone_band(y):
    """Keep only 300-3400 Hz, like a phone call."""
    sos = butter(4, [300, 3400], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def mp3(y):
    """Save as MP3 and read it back, at the same length."""
    buf = io.BytesIO()
    sf.write(buf, y, SAMPLE_RATE, format="MP3")
    buf.seek(0)
    out = sf.read(buf, dtype="float32")[0][:len(y)]
    return np.pad(out, (0, len(y) - len(out)))


def echo(y, rt60=0.4, seed=SEED):
    """A synthetic small-room echo: decaying noise added after the direct sound."""
    t = np.arange(int(rt60 * SAMPLE_RATE)) / SAMPLE_RATE
    ir = np.random.default_rng(seed).standard_normal(len(t)) * 10 ** (-3 * t / rt60)
    ir *= 0.5 / np.sqrt(np.sum(ir**2))  # echo energy is a quarter of the direct sound's
    ir[0] = 1.0
    out = fftconvolve(y, ir)[:len(y)]
    return (out * np.sqrt(np.mean(y**2) / np.mean(out**2))).astype(np.float32)


CONDITIONS = {
    "unchanged": lambda y: y,
    "noise, faint (30 dB)": lambda y: add_noise(y, 30),
    "noise, clear (20 dB)": lambda y: add_noise(y, 20),
    "noise, loud (10 dB)": lambda y: add_noise(y, 10),
    "12 dB quieter": quieter,
    "phone-call band": phone_band,
    "MP3 compression": mp3,
    "room echo": echo,
}


def score_speaker(path, model, names):
    """{condition: (mean window probability, rejected by the speech check)}."""
    warnings.filterwarnings("ignore")
    y = load_audio(path)[:CLIP_SECONDS * SAMPLE_RATE]
    out = {}
    for name, change in CONDITIONS.items():
        z = change(y)
        try:
            check_speech(z)
            rejected = False
        except NotSpeechError:
            rejected = True
        x = np.array([[f[k] for k in names] for f in window_features(z)])
        out[name] = (float(model.predict_proba(x)[:, 1].mean()), rejected)
    return out


def auroc_change_ci(y, p, base, n_boot=2000):
    """95% interval for AUROC(p) - AUROC(base), resampling the same speakers for both."""
    rng = np.random.default_rng(SEED)
    vals = []
    while len(vals) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], base[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return f"{lo:+.3f} to {hi:+.3f}"


def summarise(scores: pd.DataFrame, cut: float) -> pd.DataFrame:
    """One row per condition from per-speaker scores (speaker_id, label, condition, p)."""
    base = scores[scores.condition == "unchanged"].set_index("speaker_id").p
    rows = []
    for name, g in scores.groupby("condition", sort=False):
        g = g.set_index("speaker_id")
        y, p = g.label.to_numpy(), g.p.to_numpy()
        auc, lo, hi = speaker_bootstrap_ci(y, p, np.arange(len(y)))
        shift = g.p - base.loc[g.index]
        rows.append({
            "condition": name, "speakers": len(g),
            "auroc_speaker": round(auc, 3), "ci95": f"{lo:.3f}-{hi:.3f}",
            "change_ci95": auroc_change_ci(y, p, base.loc[g.index].to_numpy()),
            "mean_shift": round(float(shift.mean()), 3),
            "mean_abs_shift": round(float(shift.abs().mean()), 3),
            "band_changed": int(((g.p > cut) != (base.loc[g.index] > cut)).sum()),
            "pd_higher": int(((p > cut) & (y == 1)).sum()),
            "healthy_higher": int(((p > cut) & (y == 0)).sum()),
            "rejected_as_not_speech": int(g.rejected.sum()),
        })
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore")
    meta = json.loads(META_PATH.read_text())
    df = load_windows()
    names = [c for c in df.columns if c not in META_COLS]
    X = df[names].to_numpy(dtype=float)
    y, groups = df["label"].to_numpy(), df["speaker_id"].to_numpy()
    m = pd.read_csv(MANIFEST_PATH)
    m = m[(m.dataset == "mdvr_kcl") & (m.task == "read_text")]
    assert m.speaker_id.is_unique

    rows = []
    for tr, te in grouped_splits(X, y, groups, 5):
        model = calibrated(make_models()[meta["model"]], X[tr], y[tr], groups[tr])
        held = m[m.speaker_id.isin(groups[te])]
        results = Parallel(n_jobs=-1)(
            delayed(score_speaker)(str(ROOT / r.file), model, names) for r in held.itertuples())
        for r, res in zip(held.itertuples(), results):
            rows += [{"speaker_id": r.speaker_id, "label": r.label, "condition": c,
                      "p": p, "rejected": rej} for c, (p, rej) in res.items()]

    table = summarise(pd.DataFrame(rows), meta["high"])
    table.to_csv(ROOT / "results" / "noise_robustness.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
