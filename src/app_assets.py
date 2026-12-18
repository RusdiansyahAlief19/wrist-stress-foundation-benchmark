"""Inputs and reference outputs for the Android benchmark app (android/).

Writes into android/app/src/main/assets:
  classic_features.bin    F3 features of every Wearable Device Dataset window, float32 (n, 50)
  classic_reference.json  labels and stress probabilities of the two exported classic models,
                          computed here with ONNX Runtime (x86, one thread), for the on-phone check
  papagei_segments.bin    PaPaGei-S input of the 30 test windows of the int8 check, float32 (30, 6, 1, 1250)
  papagei_reference.bin   their float32 and int8 embeddings from ONNX Runtime on x86, float32 (2, 30, 512)
  demo.json               one subject's session for the demo screen: phase, true label, F3 features,
                          and z-scored traces for drawing (BVP: last 10 s of each window, EDA: all 60 s)
  manifest.json           shapes, sources and licence notes

The data come from the Wearable Device Dataset (Hongn et al., PhysioNet 2025, doi:10.13026/he0v-tf17),
which is under the Open Data Commons Attribution License v1.0. Only window features, preprocessed pulse
segments and downsampled traces are written, not the recordings. The PaPaGei-S ONNX files are not
copied: the app loads them from a file the user picks.

    python src/app_assets.py --cache data/cache/physionet_binary_w60_s30.csv \
        --root data/raw/physionet_wearable --models models/onnx --out android/app/src/main/assets
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import calibration_segments, ort_session  # noqa: E402
from features import FEATURE_SETS, select  # noqa: E402

PHASES = {11: "Baseline", 12: "Stress", 13: "Rest"}
# Points drawn per window: the pulse over the last 10 s (beats stay visible), skin conductance over all 60 s
DEMO_TRACES = {"BVP": (10, 320), "EDA": (60, 120)}


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


def downsample(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over n equal bins: keeps the shape of the trace for drawing."""
    edges = np.linspace(0, len(x), n + 1).astype(int)
    return np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="Wearable Device Dataset window table (physionet_binary_w60_s30.csv)")
    ap.add_argument("--root", required=True, help="Wearable Device Dataset root folder")
    ap.add_argument("--models", required=True, help="folder with the exported ONNX models")
    ap.add_argument("--out", default="android/app/src/main/assets")
    ap.add_argument("--demo-subject", default="f14",
                    help="subject replayed on the demo screen (f14: its MCC, 0.343, is close to the 0.345 of "
                         "all 1,603 windows, and it has both hits and misses)")
    ap.add_argument("--papagei-n", type=int, default=60, help="windows drawn as in export_onnx.py; the second half is used")
    args = ap.parse_args()

    import physionet_wearable as pw
    from windows import slice_signal

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = Path(args.models)
    table = pd.read_csv(args.cache)
    feats = select(table, FEATURE_SETS["F3_classic_all"])
    X = feats.to_numpy(np.float32)
    X.tofile(out / "classic_features.bin")

    reference = {"n_windows": int(len(X)), "n_features": int(X.shape[1]),
                 "feature_names": list(feats.columns), "models": {}}
    for m in ("LogisticRegression", "SVM"):
        name = f"stress_F3_{m}.onnx"
        (out / name).write_bytes((models / name).read_bytes())
        label, prob = ort_session((models / name).read_bytes()).run(None, {"features": X})
        reference["models"][name] = {"label": label.astype(int).tolist(),
                                     "p_stress": np.round(prob[:, 1].astype(float), 7).tolist()}
    (out / "classic_reference.json").write_text(json.dumps(reference))

    segs = calibration_segments(args.cache, args.root, args.papagei_n)
    test = np.ascontiguousarray(segs[len(segs) // 2:], dtype=np.float32)
    test.tofile(out / "papagei_segments.bin")
    emb = []
    for name in ("papagei_s_window.onnx", "papagei_s_window_int8.onnx"):
        sess = ort_session((models / name).read_bytes())
        emb.append(np.stack([sess.run(None, {"segments": s})[0] for s in test]))
    np.stack(emb).astype(np.float32).tofile(out / "papagei_reference.bin")

    g = table[table["subject"] == args.demo_subject].sort_values("t_start")
    rec = pw.load_subject(args.root, args.demo_subject)
    windows = []
    for i, r in zip(g.index, g.itertuples()):
        windows.append({
            "t_start": float(r.t_start), "phase": PHASES[int(r.condition)], "y": int(r.y),
            "features": [None if np.isnan(v) else float(v) for v in X[table.index.get_loc(i)]],
            **{k.lower(): np.round(downsample(zscore(slice_signal(rec, k, r.t_end - secs, r.t_end)), n), 3).tolist()
               for k, (secs, n) in DEMO_TRACES.items()}})
    (out / "demo.json").write_text(json.dumps({"subject": args.demo_subject, "window_s": 60, "step_s": 30,
                                               "trace_s": {k.lower(): v[0] for k, v in DEMO_TRACES.items()},
                                               "windows": windows}))

    manifest = {
        "classic_features.bin": {"dtype": "float32", "shape": list(X.shape), "byte_order": "little"},
        "papagei_segments.bin": {"dtype": "float32", "shape": list(test.shape), "byte_order": "little"},
        "papagei_reference.bin": {"dtype": "float32", "shape": [2, len(test), 512], "byte_order": "little",
                                  "rows": ["papagei_s_window.onnx", "papagei_s_window_int8.onnx"]},
        "reference_runtime": "ONNX Runtime on x86, one thread",
        "data_source": "Wearable Device Dataset v1.0.1 (Hongn et al., PhysioNet 2025, doi:10.13026/he0v-tf17), "
                       "Open Data Commons Attribution License v1.0",
        "demo_subject": args.demo_subject,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for f in sorted(out.iterdir()):
        print(f"{f.name:32s} {f.stat().st_size:>10,d} B")


if __name__ == "__main__":
    main()
