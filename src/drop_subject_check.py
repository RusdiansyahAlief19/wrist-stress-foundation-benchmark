"""Post-hoc check: cross-dataset MCC with one Wearable Device Dataset subject's test windows left
out, from the saved predictions (no refitting). Used for f13, whose EDA often drops to near
zero (poor electrode contact) although data_constraints.txt lists no problem for it. The subject
stays in the main analysis as PROTOCOL.md fixes; this only shows how much it moves the results.

  python src/drop_subject_check.py --subject f13 --results results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import matthews_corrcoef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    preds = pd.read_csv(Path(args.results) / "exp2_cross_dataset_predictions.csv.gz")
    rows = []
    for scheme in ("wesad_to_physionet", "physionet_loso"):   # schemes that test on this dataset
        for (fs, m), g in preds[preds["scheme"] == scheme].groupby(["feature_set", "model"]):
            kept = g[g["subject"] != args.subject]
            a, b = matthews_corrcoef(g["y"], g["pred"]), matthews_corrcoef(kept["y"], kept["pred"])
            rows.append({"scheme": scheme, "feature_set": fs, "model": m, "MCC_all": a,
                         f"MCC_without_{args.subject}": b, "difference": b - a})
    out = {"subject_left_out": args.subject, "rows": rows,
           "max_abs_difference": max(abs(r["difference"]) for r in rows),
           "note": "test windows of the subject removed after prediction; models not refitted"}
    path = Path(args.results) / f"exp2_without_{args.subject}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {path}; largest change in MCC {out['max_abs_difference']:.3f}")


if __name__ == "__main__":
    main()
