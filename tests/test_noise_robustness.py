import numpy as np
import pandas as pd

from experiments.noise_robustness import CONDITIONS, add_noise, summarise

TONE = (0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.float32)


def test_every_change_keeps_length_and_is_finite():
    for name, change in CONDITIONS.items():
        out = change(TONE)
        assert len(out) == len(TONE) and np.isfinite(out).all(), name


def test_noise_is_added_at_the_requested_level():
    noise = add_noise(TONE, 20) - TONE
    assert abs(10 * np.log10(np.mean(TONE**2) / np.mean(noise**2)) - 20) < 0.1


def test_summary_counts_shift_and_band_changes():
    rows = [{"speaker_id": s, "label": lab, "condition": c, "p": p, "rejected": False}
            for c, ps in [("unchanged", [0.7, 0.2]), ("changed", [0.5, 0.2])]
            for s, lab, p in zip("ab", [1, 0], ps)]
    t = summarise(pd.DataFrame(rows), 0.6).set_index("condition")
    assert t.band_changed["changed"] == 1 and t.mean_shift["changed"] == -0.1
    assert t.pd_higher["unchanged"] == 1
