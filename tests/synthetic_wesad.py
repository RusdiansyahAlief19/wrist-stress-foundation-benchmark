"""Write small fake WESAD-format pickles (same keys, rates and label codes) for tests only."""
import pickle
from pathlib import Path

import numpy as np

RATES = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}


def make_subject(sid: int, root: Path, stress_first: bool, seed: int = 0, minutes=(6, 4, 3)):
    rng = np.random.default_rng(seed + sid)
    base, stress, amuse = (m * 60 for m in minutes)
    blocks = [(0, 30), (1, base), (0, 30)]
    blocks += [(2, stress), (0, 30), (3, amuse)] if stress_first else [(3, amuse), (0, 30), (2, stress)]
    blocks += [(0, 30), (4, 120)]
    total = sum(d for _, d in blocks)
    label = np.concatenate([np.full(d * 700, c) for c, d in blocks])
    cond_at = lambda fs: label[(np.arange(total * fs) * 700 // fs).astype(int)]
    sig = {}
    c = cond_at(64)
    hr = np.where(c == 2, 1.6, 1.15) + 0.05 * rng.standard_normal()       # beats per second
    phase = 2 * np.pi * np.cumsum(hr + 0.03 * rng.standard_normal(len(c))) / 64
    sig["BVP"] = (np.sin(phase) ** 3 * 50 + rng.standard_normal(len(c)) * 2)[:, None]
    c4 = cond_at(4)
    sig["EDA"] = (np.where(c4 == 2, 3.0, 1.5) + 0.2 * np.sin(np.arange(len(c4)) / 20)
                  + 0.05 * rng.standard_normal(len(c4)))[:, None]
    sig["TEMP"] = (33 + 0.1 * rng.standard_normal(len(c4)))[:, None]
    c32 = cond_at(32)
    sig["ACC"] = np.c_[rng.normal(0, 3, len(c32)), rng.normal(0, 3, len(c32)), rng.normal(64, 3, len(c32))]
    data = {"signal": {"wrist": sig, "chest": {}}, "label": label, "subject": f"S{sid}"}
    d = root / f"S{sid}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"S{sid}.pkl", "wb") as fh:
        pickle.dump(data, fh)


def make_dataset(root, subjects=(2, 3, 4, 5, 6, 7)):
    root = Path(root)
    for i, s in enumerate(subjects):
        make_subject(s, root, stress_first=(i % 2 == 0))
    return list(subjects)
