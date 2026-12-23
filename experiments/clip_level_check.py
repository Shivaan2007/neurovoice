"""How often is "higher" right for a whole clip, which is what the app actually reports?

The cut was chosen on single 5 s windows, but the app averages every window of a clip
before comparing with the cut. Here, held-out window probabilities (nested speaker-grouped
CV) are grouped into consecutive clips of 5 to 30 s per speaker and averaged the same way.

  deployed cut  the 0.6 in meta.json, chosen using all speakers (in-sample)
  cross-fitted  the cut chosen on other speakers' windows, applied to held-out clips

Output: results/clip_level_check.csv. Run: python -m experiments.clip_level_check
"""
import json

import numpy as np
import pandas as pd

from neurovoice.config import META_PATH, ROOT, SEED
from neurovoice.features import WINDOW_SECONDS
from neurovoice.train import META_COLS, load_windows, oof_probabilities, pick_thresholds


def make_clips(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Consecutive, non-overlapping groups of k windows per speaker; leftovers are dropped."""
    d = df.sort_values(["speaker_id", "window"]).copy()
    d["clip"] = d.groupby("speaker_id").cumcount() // k
    g = d.groupby(["speaker_id", "clip"]).agg(y=("label", "first"), p=("p", "mean"),
                                              cut=("cut", "first"), n=("p", "size"))
    return g[g.n == k].reset_index()


def precision_ci(clips: pd.DataFrame, flag: np.ndarray, n_boot: int = 1000):
    """Share of flagged clips that are PD, with a 95% interval over resampled speakers."""
    spk = clips.speaker_id.to_numpy()
    y = clips.y.to_numpy()
    idx = {s: np.where(spk == s)[0] for s in np.unique(spk)}
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([idx[s] for s in rng.choice(list(idx), len(idx), replace=True)])
        if flag[i].any():
            vals.append(y[i][flag[i]].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(y[flag].mean()), float(lo), float(hi)


def crossfit_cuts(y, p, groups, n_folds=5):
    """The "higher" cut for each window, chosen without that window's speaker.
    Same speaker folds as train.crossfit_thresholds."""
    spk = np.unique(groups)
    np.random.default_rng(SEED).shuffle(spk)
    cut = np.zeros(len(y))
    for held in np.array_split(spk, n_folds):
        te = np.isin(groups, held)
        cut[te] = pick_thresholds(y[~te], p[~te], groups=groups[~te])[1]
    return cut


def evaluate_clips(df: pd.DataFrame, deployed_cut: float, sizes=range(1, 7)) -> pd.DataFrame:
    rows = []
    for k in sizes:
        clips = make_clips(df, k)
        for name, cut in [("deployed cut", np.full(len(clips), deployed_cut)),
                          ("cross-fitted", clips.cut.to_numpy())]:
            flag = clips.p.to_numpy() > cut
            prec, lo, hi = precision_ci(clips, flag) if flag.any() else (np.nan,) * 3
            pd_, hc = clips.y.to_numpy() == 1, clips.y.to_numpy() == 0
            rows.append({
                "clip_seconds": k * WINDOW_SECONDS, "cut": name, "n_clips": len(clips),
                "n_higher": int(flag.sum()),
                "higher_speakers": int(clips.speaker_id[flag].nunique()),
                "higher_precision": round(prec, 3), "precision_ci95": f"{lo:.3f}-{hi:.3f}",
                "pd_clips_flagged": round(float(flag[pd_].mean()), 3),
                "healthy_clips_flagged": round(float(flag[hc].mean()), 3),
            })
    return pd.DataFrame(rows)


def main():
    meta = json.loads(META_PATH.read_text())
    df = load_windows()
    names = [c for c in df.columns if c not in META_COLS]
    X = df[names].to_numpy(dtype=float)
    y, groups = df["label"].to_numpy(), df["speaker_id"].to_numpy()
    p = oof_probabilities(meta["model"], X, y, groups)
    df = df.assign(p=p, cut=crossfit_cuts(y, p, groups))
    table = evaluate_clips(df, meta["high"])
    table.to_csv(ROOT / "results" / "clip_level_check.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
