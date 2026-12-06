"""Print Markdown tables from a results JSON, so every number in README and paper comes from a file.

  python src/make_tables.py results/exp1_binary_w60_s30.json
"""
import json
import sys

import pandas as pd


def main(path: str):
    d = json.load(open(path))
    pooled = pd.DataFrame(d["pooled"])
    loso = pooled[pooled["scheme"] == "loso"].set_index(["feature_set", "model"])
    rnd = pooled[pooled["scheme"] == "random"].set_index(["feature_set", "model"])
    print(f"Task: {d['meta']['task']}, windows: {d['meta']['n_windows']}, "
          f"subjects: {d['meta']['n_subjects']}, protocol sha256: {d['meta']['protocol_sha256'][:12]}\n")
    print("| Representation | Best classifier (LOSO) | LOSO MCC [95% CI, subject bootstrap] "
          "| Random-split MCC | Leakage gap |")
    print("| --- | --- | --- | --- | --- |")
    for fs, g in loso.groupby(level=0):
        best = g["MCC"].idxmax()
        r = loso.loc[best]
        lo, hi = r["MCC_ci95_subject_bootstrap"]
        rm = rnd.loc[best, "MCC"] if best in rnd.index else float("nan")
        print(f"| {fs} | {best[1]} | {r['MCC']:.3f} [{lo:.3f}, {hi:.3f}] | {rm:.3f} | "
              f"{rm - r['MCC']:+.3f} |")


if __name__ == "__main__":
    main(sys.argv[1])
