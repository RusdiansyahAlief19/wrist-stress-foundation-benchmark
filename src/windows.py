"""Cut recordings into fixed-length windows that lie entirely inside one condition.

Rules (locked in PROTOCOL.md):
- window 60 s, step 30 s by default; the sensitivity run uses step 60 s (no overlap)
- a window is kept only if every label sample inside it is the same condition
- windows never cross a condition boundary, and fold boundaries are always between subjects
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TASKS = {
    # binary: stress vs non-stress (baseline + amusement), meditation dropped
    "binary": {1: 0, 3: 0, 2: 1},
    # three-class: baseline / stress / amusement
    "three_class": {1: 0, 2: 1, 3: 2},
    # Wearable Device Dataset (PhysioNet), cross-dataset test: stress vs baseline + rests
    # (codes 11 baseline, 12 stress, 13 rest; see src/physionet_wearable.py)
    "physionet_binary": {11: 0, 13: 0, 12: 1},
}


def _runs(label: np.ndarray):
    """Yield (value, start, end) for each run of identical labels."""
    change = np.flatnonzero(np.diff(label)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(label)]
    for s, e in zip(starts, ends):
        yield int(label[s]), int(s), int(e)


def make_windows(rec, task: str = "binary", win_s: float = 60.0, step_s: float = 30.0) -> pd.DataFrame:
    """One row per window: subject, condition, target y, start/end time (s), position features."""
    mapping = TASKS[task]
    rows = []
    for cond, s, e in _runs(rec.label):
        if cond not in mapping:
            continue
        t0, t1 = s / rec.label_hz, e / rec.label_hz
        t = t0
        while t + win_s <= t1 + 1e-9:
            rows.append({"subject": rec.subject, "condition": cond, "y": mapping[cond],
                         "t_start": t, "t_end": t + win_s})
            t += step_s
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["order"] = rec.condition_order()
    df["session_duration_s"] = rec.duration_s
    df["window_index"] = np.arange(len(df))
    return df


def slice_signal(rec, name: str, t_start: float, t_end: float) -> np.ndarray:
    fs = rec.rates[name]
    return rec.signals[name][int(round(t_start * fs)):int(round(t_end * fs))]


def build_window_table(recordings, task: str = "binary", win_s: float = 60.0,
                       step_s: float = 30.0) -> pd.DataFrame:
    parts = [make_windows(r, task, win_s, step_s) for r in recordings]
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)
