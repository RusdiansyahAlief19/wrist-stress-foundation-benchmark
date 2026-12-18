"""Time per 60 s window of the steps before the model: classic feature extraction and PaPaGei
preprocessing (PROTOCOL.md, Mobile). Complements export_onnx.py, which times only the models.

Runs in Python on this machine's CPU with one thread, on windows of the Wearable Device Dataset
(raw signals needed). A phone would run other code for these steps, so the numbers show the
relative cost of each step, not phone latency.

  python src/time_pipeline.py --cache data/processed/physionet_binary_w60_s30.csv \
      --root data/raw/physionet_wearable --results results
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread, as for the ONNX timings

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physionet_wearable as pw  # noqa: E402
from embed_papagei import window_segments  # noqa: E402
from features import acc_features, eda_features, hrv_features, rr_from_bvp, temp_features  # noqa: E402
from windows import slice_signal  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="PhysioNet window table")
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=100, help="windows to time (drawn with seed 0)")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    win = pd.read_csv(args.cache, usecols=["subject", "t_start", "t_end"])
    pick = win.sample(n=args.n, random_state=0).sort_values(["subject", "t_start"])
    steps = {"hrv_F1": [], "eda_cvxeda": [], "temp_acc": [], "papagei_preprocessing": []}
    first = True
    for subject, g in pick.groupby("subject", sort=True):
        rec = pw.load_subject(args.root, subject)
        for r in g.itertuples():
            sig = {k: slice_signal(rec, k, r.t_start, r.t_end) for k in ("BVP", "EDA", "TEMP", "ACC")}
            if first:                       # warm-up: imports and caches inside NeuroKit2 / cvxopt
                hrv_features(rr_from_bvp(sig["BVP"], rec.rates["BVP"]))
                eda_features(sig["EDA"], rec.rates["EDA"])
                window_segments(sig["BVP"], rec.rates["BVP"])
                first = False
            t0 = time.perf_counter()
            try:
                rr = rr_from_bvp(sig["BVP"], rec.rates["BVP"])
            except Exception:
                rr = np.array([])
            hrv_features(rr)
            t1 = time.perf_counter()
            eda_features(sig["EDA"], rec.rates["EDA"])
            t2 = time.perf_counter()
            temp_features(sig["TEMP"], rec.rates["TEMP"])
            acc_features(sig["ACC"])
            t3 = time.perf_counter()
            window_segments(sig["BVP"], rec.rates["BVP"])
            t4 = time.perf_counter()
            for k, d in zip(steps, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                steps[k].append(d * 1000)
    steps["classic_total_F3"] = list(np.add.reduce([steps["hrv_F1"], steps["eda_cvxeda"], steps["temp_acc"]]))
    out = {k: {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
               "max_ms": float(np.max(v))} for k, v in steps.items()}
    import neurokit2 as nk
    out["meta"] = {"n_windows": args.n, "dataset": "Wearable Device Dataset (PhysioNet v1.0.1)",
                   "machine": platform.processor() or platform.machine(), "threads": 1,
                   "python": platform.python_version(), "neurokit2": nk.__version__,
                   "note": "Python on a desktop CPU, not a phone; excludes reading the files",
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    for k, v in out.items():
        print(k, v)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    with open(Path(args.results) / "exp3_pipeline_timing.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
