"""Read the STRESS sessions of the Wearable Device Dataset (PhysioNet, v1.0.1) as WESAD-like recordings.

Hongn et al., "Wearable Device Dataset from Induced Stress and Structured Exercise Sessions",
PhysioNet (2025), doi:10.13026/he0v-tf17; Scientific Data 12 (2025), doi:10.1038/s41597-025-04845-9.

Layout: `Wearable_Dataset/STRESS/<subject>/{BVP,EDA,TEMP,ACC,tags}.csv` (Empatica E4). Each signal
file: row 1 = session start (UTC), row 2 = sample rate, then samples. `tags.csv`: one UTC time per
button press. Phase rules (which presses bound which segment, exclusions) are fixed in PROTOCOL.md,
Deviation 3, and implemented in `phase_segments` below.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wesad import WRIST_HZ, Recording

LABEL_HZ = 4
# condition codes, kept apart from the WESAD codes (1 baseline, 2 stress, 3 amusement, 4-7 other)
BASELINE, STRESS, REST = 11, 12, 13
CONDITIONS = {BASELINE: "baseline", STRESS: "stress", REST: "rest"}
TASK_BINARY = {BASELINE: 0, REST: 0, STRESS: 1}

EXCLUDED = {"f07": "PPG and temperature sensors covered (data_constraints.txt)"}
S02_CUT_S = 1548.0          # S02: duplicated copy of the signals starts here (data_constraints.txt)
V2_BASELINE_S = 180.0       # version 2: last 180 s before press 1

# (first press, second press, condition); presses numbered from 1 in time order
V1_SEGMENTS = [(1, 2, BASELINE), (3, 4, STRESS), (4, 5, REST), (5, 6, STRESS), (6, 7, REST),
               (7, 8, STRESS), (9, 10, STRESS), (11, 12, STRESS)]
V2_SEGMENTS = [(2, 3, STRESS), (3, 4, REST), (4, 5, STRESS), (6, 7, STRESS), (7, 8, REST),
               (8, 9, STRESS)]          # + baseline: the last 180 s before press 1
N_PRESSES = {"v1": 13, "v2": 9}


@dataclass
class PNRecording(Recording):
    version: str = "v1"

    def condition_order(self) -> str:
        return f"physionet_{self.version}"


def subjects(root: str | Path) -> list[str]:
    stress = Path(root) / "Wearable_Dataset" / "STRESS"
    names = sorted({p.name.split("_")[0] for p in stress.iterdir() if p.is_dir()})
    return [s for s in names if s not in EXCLUDED]


def _read_signal(path: Path):
    with open(path) as fh:
        start = pd.Timestamp(fh.readline().split(",")[0].strip())
        fs = float(fh.readline().split(",")[0])
    data = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)
    return start, fs, (data if data.shape[1] > 1 else data[:, 0])


def _read_tags(path: Path, start: pd.Timestamp) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.array([])
    times = [pd.Timestamp(x.strip()) for x in path.read_text().splitlines() if x.strip()]
    return np.array([(t - start).total_seconds() for t in times])


def _read_part(folder: Path):
    sig, start = {}, None
    for name, fs_expected in WRIST_HZ.items():
        st, fs, x = _read_signal(folder / f"{name}.csv")
        if fs != fs_expected:
            raise ValueError(f"{folder}/{name}.csv: {fs} Hz, expected {fs_expected}")
        start = st if start is None else start
        if st != start:
            raise ValueError(f"{folder}: signal files start at different times")
        sig[name] = x
    return start, sig, _read_tags(folder / "tags.csv", start)


def phase_segments(presses: np.ndarray, version: str) -> list[tuple[float, float, int]]:
    """(start s, end s, condition) for one session, from its button presses (seconds)."""
    if len(presses) != N_PRESSES[version]:
        raise ValueError(f"{len(presses)} presses, expected {N_PRESSES[version]} for {version}")
    p = np.r_[np.nan, presses]          # 1-based like the protocol figures
    rules = V1_SEGMENTS if version == "v1" else V2_SEGMENTS
    segs = [(p[a], p[b], c) for a, b, c in rules]
    if version == "v2":
        segs.insert(0, (max(0.0, p[1] - V2_BASELINE_S), p[1], BASELINE))
    for a, b, _ in segs:
        if not b > a:
            raise ValueError(f"presses not increasing: {presses}")
    return segs


def _place(sig_parts, offsets, total_s):
    """Put signal parts on one time line (seconds from the first part's start); gaps are NaN."""
    out = {}
    for name, fs in WRIST_HZ.items():
        n = int(round(total_s * fs))
        first = sig_parts[0][name]
        arr = np.full((n,) + first.shape[1:], np.nan)
        for part, off in zip(sig_parts, offsets):
            x = part[name]
            i0 = int(round(off * fs))
            m = min(len(x), n - i0)
            arr[i0:i0 + m] = x[:m]
        out[name] = arr
    return out


def load_subject(root: str | Path, subject: str) -> PNRecording:
    stress = Path(root) / "Wearable_Dataset" / "STRESS"
    version = "v1" if subject.startswith("S") else "v2"
    if subject == "f14":                        # baseline in f14_a, the rest in f14_b
        st_a, sig_a, _ = _read_part(stress / "f14_a")
        st_b, sig_b, tags_b = _read_part(stress / "f14_b")
        off_b = (st_b - st_a).total_seconds()
        dur_a = len(sig_a["EDA"]) / WRIST_HZ["EDA"]
        total = off_b + len(sig_b["EDA"]) / WRIST_HZ["EDA"]
        signals = _place([sig_a, sig_b], [0.0, off_b], total)
        segs = [(max(0.0, dur_a - V2_BASELINE_S), dur_a, BASELINE)]
        segs += [s for s in ((a + off_b, b + off_b, c) for a, b, c in phase_segments(tags_b, version))
                 if s[2] != BASELINE]
    else:
        _, sig, presses = _read_part(stress / subject)
        total = len(sig["EDA"]) / WRIST_HZ["EDA"]
        if subject == "S02":
            total = S02_CUT_S
        signals = _place([sig], [0.0], total)
        segs = phase_segments(presses, version)
    label = np.zeros(int(round(total * LABEL_HZ)), dtype=int)
    for a, b, c in segs:
        label[int(np.ceil(a * LABEL_HZ)):int(np.floor(b * LABEL_HZ))] = c
    return PNRecording(subject=subject, signals=signals, rates=dict(WRIST_HZ), label=label,
                       label_hz=LABEL_HZ, duration_s=total, version=version)


def load_all(root: str | Path, subject_list=None):
    return [load_subject(root, s) for s in (subject_list or subjects(root))]
