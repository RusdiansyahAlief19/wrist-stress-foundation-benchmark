"""Read wrist (Empatica E4) signals and labels from the WESAD pickles.

WESAD (Schmidt et al., ICMI 2018) stores one pickle per subject, `data/raw/WESAD/S<k>/S<k>.pkl`:
    data["signal"]["wrist"] = {"ACC": (n, 3) 32 Hz, "BVP": (n, 1) 64 Hz,
                               "EDA": (n, 1) 4 Hz, "TEMP": (n, 1) 4 Hz}
    data["label"] = (n,) at 700 Hz (the chest device rate), aligned with the wrist signals
    0 = transient, 1 = baseline, 2 = stress (TSST), 3 = amusement, 4 = meditation, 5-7 = ignore
Only the wrist signals are used in this project; chest signals are never read.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_HZ = 700
WRIST_HZ = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}
CONDITIONS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
# S1 and S12 are not in the public release (sensor malfunction), see the WESAD readme.
SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]


@dataclass
class Recording:
    subject: str
    signals: dict           # name -> np.ndarray, 1-D (ACC is (n, 3))
    rates: dict             # name -> Hz
    label: np.ndarray       # condition label at `label_hz`
    label_hz: int
    duration_s: float

    def condition_order(self) -> str:
        """'stress_first' if the TSST came before amusement, else 'amusement_first'.

        WESAD used two protocol versions; reporting results per version is one of the
        controls for schedule (window position) effects."""
        first = {c: np.argmax(self.label == c) if np.any(self.label == c) else np.inf
                 for c in (2, 3)}
        return "stress_first" if first[2] < first[3] else "amusement_first"


def load_subject(root: str | Path, subject_id: int) -> Recording:
    path = Path(root) / f"S{subject_id}" / f"S{subject_id}.pkl"
    with open(path, "rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    wrist = data["signal"]["wrist"]
    signals = {k: (np.asarray(wrist[k], float) if k == "ACC" else np.asarray(wrist[k], float).ravel())
               for k in WRIST_HZ}
    label = np.asarray(data["label"]).ravel().astype(int)
    return Recording(subject=f"S{subject_id}", signals=signals, rates=dict(WRIST_HZ),
                     label=label, label_hz=LABEL_HZ, duration_s=len(label) / LABEL_HZ)


def load_all(root: str | Path, subjects=SUBJECTS):
    return [load_subject(root, s) for s in subjects]
