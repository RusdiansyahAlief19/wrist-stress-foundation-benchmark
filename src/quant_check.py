"""Does int8 quantisation of the PaPaGei-S encoder change the stress results? (PROTOCOL.md, Mobile)

Compares two embedding files of the same windows: the float32 PyTorch embeddings (E1) and those of
the int8 ONNX encoder from export_onnx.py (made with embed_papagei.py --onnx). Reports the cosine
similarity per window and LOSO MCC with logistic regression and SVM, same folds, tuning and seed
as everywhere else. Run on the Wearable Device Dataset (PhysioNet), whose raw BVP is in this
environment; the int8 encoder was calibrated on 30 unlabelled windows of the same dataset.

  python src/quant_check.py --cache data/processed/physionet_binary_w60_s30.csv \
      --emb-float data/processed/emb_papagei_physionet_w60_s30.csv \
      --emb-int8 data/processed/emb_papagei_physionet_w60_s30_int8.csv --results results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import PARAM_GRIDS, build_models  # noqa: E402
from run_experiments import feature_matrices, log, run_one  # noqa: E402
from stats_tests import mcnemar_test  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="feature cache of the windows (gives labels and subjects)")
    ap.add_argument("--emb-float", required=True)
    ap.add_argument("--emb-int8", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    table = pd.read_csv(args.cache)
    y, g = table["y"].to_numpy(), table["subject"].to_numpy()
    sets, _ = feature_matrices(table, {"float32": args.emb_float, "int8": args.emb_int8})
    a, b = sets["float32"].to_numpy(float), sets["int8"].to_numpy(float)
    cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    out = {"n_windows": int(len(table)), "n_subjects": int(table["subject"].nunique()),
           "cosine_int8_to_float32": {"min": float(cos.min()), "p05": float(np.percentile(cos, 5)),
                                      "median": float(np.median(cos)), "mean": float(cos.mean())},
           "loso": {}}
    for m in ("LogisticRegression", "SVM"):
        preds = {}
        for name, X in (("float32", a), ("int8", b)):
            t0 = time.time()
            pr = run_one(X, y, g, build_models(seed=0, n_jobs=1)[m], PARAM_GRIDS[m], "loso", 0, 2, args.n_jobs)
            preds[name] = pr.sort_values("row")["pred"].to_numpy()
            log(f"{m:18s} {name:7s} MCC={matthews_corrcoef(y, preds[name]):.3f} ({time.time() - t0:.0f} s)")
        p_mc = mcnemar_test(y, preds["float32"], preds["int8"])
        out["loso"][m] = {"mcc_float32": float(matthews_corrcoef(y, preds["float32"])),
                          "mcc_int8": float(matthews_corrcoef(y, preds["int8"])),
                          "windows_changed": int(np.sum(preds["float32"] != preds["int8"])),
                          "mcnemar": p_mc}
    out["meta"] = {"emb_float": Path(args.emb_float).name, "emb_int8": Path(args.emb_int8).name,
                   "emb_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                  for p in (args.emb_float, args.emb_int8)},
                   "python": platform.python_version(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(args.results).mkdir(parents=True, exist_ok=True)
    path = Path(args.results) / "exp3_int8_physionet_loso.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
