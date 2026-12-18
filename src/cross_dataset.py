"""Cross-dataset test: WESAD <-> Wearable Device Dataset (PhysioNet). Rules: PROTOCOL.md, Deviation 3.

Schemes
  wesad_to_physionet : fit on all WESAD binary windows, predict every PhysioNet window
  physionet_to_wesad : the reverse
  physionet_loso     : LOSO inside PhysioNet (reference; logistic regression and SVM only)
Tuning: GridSearchCV (MCC) with GroupKFold(5) over the training dataset's subjects. Nothing is fitted
on the test dataset. Each run is saved as a checkpoint as soon as it finishes.

Usage
  python src/cross_dataset.py --physionet-root data/raw/physionet_wearable \
      --cache-dir <Drive>/processed --out-dir <Drive>/results \
      --embedding-wesad E1_papagei=<Drive>/processed/emb_papagei_binary_w60_s30_v2.csv \
      --embedding-physionet E1_papagei=<Drive>/processed/emb_papagei_physionet_w60_s30.csv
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
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import GridSearchCV, GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import class_scores, compute_metrics  # noqa: E402
from features import position_features, signal_features  # noqa: E402
from models import PARAM_GRIDS, build_models  # noqa: E402
from run_experiments import feature_matrices, log, run_one  # noqa: E402
from stats_tests import (delong_test, holm, mcnemar_test, paired_wilcoxon_holm,  # noqa: E402
                         subject_bootstrap_ci)
from windows import build_window_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALL_MODELS = ["LogisticRegression", "SVM", "RandomForest", "XGBoost"]
LOSO_MODELS = ["LogisticRegression", "SVM"]
CROSS = ["wesad_to_physionet", "physionet_to_wesad"]
COMPARISONS = [("E1_papagei", "F3_classic_all"), ("C_E1_papagei+F3", "F3_classic_all"),
               ("F3_classic_all", "P0_position")]


def physionet_table(root: str, cache: Path, win: float, step: float, rebuild=False) -> pd.DataFrame:
    if cache.exists() and not rebuild:
        log(f"PhysioNet features from cache {cache}")
        return pd.read_csv(cache)
    import physionet_wearable as pw
    recs = pw.load_all(root)
    w = build_window_table(recs, "physionet_binary", win, step)
    log(f"PhysioNet: {len(recs)} subjects, {len(w)} windows, classes {w['y'].value_counts().to_dict()}")
    t0 = time.time()
    table = pd.concat([w, position_features(w), signal_features(recs, w)], axis=1)
    log(f"PhysioNet signal features in {time.time() - t0:.0f} s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(cache)
    return table


def fit_predict(Xtr, ytr, gtr, Xte, model, grid, n_jobs):
    gs = GridSearchCV(clone(model), grid, scoring="matthews_corrcoef", cv=GroupKFold(5),
                      n_jobs=n_jobs, error_score="raise")
    gs.fit(Xtr, ytr, groups=gtr)
    return gs.predict(Xte), class_scores(gs.best_estimator_, Xte, 2), gs.best_params_


def run_all(data, sets, tags, args, ckpt_dir: Path) -> pd.DataFrame:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out = []
    plan = [(s, CROSS_MODELS) for s in CROSS] + [("physionet_loso", LOSO_MODELS)]
    for scheme, models in plan:
        if scheme not in args.schemes:
            continue
        src, dst = {"wesad_to_physionet": ("wesad", "physionet"),
                    "physionet_to_wesad": ("physionet", "wesad"),
                    "physionet_loso": ("physionet", "physionet")}[scheme]
        for fs in sets["wesad"]:
            if fs not in sets["physionet"]:
                continue
            for m in models:
                if m not in args.models:
                    continue
                ckpt = ckpt_dir / f"{scheme}__{tags[fs]}__{m}__seed0.csv.gz"
                t0 = time.time()
                if ckpt.exists():
                    pr, status = pd.read_csv(ckpt), "resumed"
                else:
                    model = build_models(seed=0, n_jobs=1)[m]
                    Xs, ys, gs = sets[src][fs], data[src]["y"].to_numpy(), data[src]["subject"].to_numpy()
                    if scheme == "physionet_loso":
                        pr = run_one(Xs, ys, gs, model, PARAM_GRIDS[m], "loso", 0, 2, args.n_jobs)
                        pr = pr.drop(columns=["fold"])
                    else:
                        pred, score, best = fit_predict(Xs, ys, gs, sets[dst][fs], model,
                                                        PARAM_GRIDS[m], args.n_jobs)
                        pr = pd.DataFrame({"row": np.arange(len(pred)), "y": data[dst]["y"].to_numpy(),
                                           "pred": pred.astype(int), "best_params": json.dumps(best),
                                           "score": score.astype(float)})
                    pr = pr.assign(scheme=scheme, feature_set=fs, model=m, seed=0, test_dataset=dst)
                    tmp = ckpt.with_name(ckpt.name + ".tmp")
                    pr.to_csv(tmp, index=False, compression="gzip")
                    tmp.replace(ckpt)
                    status = f"{time.time() - t0:.0f} s"
                meta = data[dst][["subject", "condition", "order", "t_start"]].reset_index(drop=True)
                pr = pr.drop(columns=[c for c in meta.columns if c in pr.columns]).join(meta, on="row")
                out.append(pr)
                log(f"{scheme:19s} {fs:18s} {m:18s} MCC={matthews_corrcoef(pr['y'], pr['pred']):.3f} ({status})")
    return pd.concat(out, ignore_index=True)


def summarise(preds: pd.DataFrame, n_boot: int) -> dict:
    s = {"pooled": [], "per_subject_mcc": {}, "wilcoxon_physionet_loso": {}, "paired_tests": []}
    for (scheme, fs, m), g in preds.groupby(["scheme", "feature_set", "model"]):
        met = compute_metrics(g["y"], g["pred"], g["score"])
        _, lo, hi = subject_bootstrap_ci(matthews_corrcoef, g["y"], g["pred"], g["subject"], n_boot=n_boot)
        row = {"scheme": scheme, "test_dataset": g["test_dataset"].iloc[0], "feature_set": fs, "model": m,
               **{k: met[k] for k in ("MCC", "AUC", "MacroF1", "BalancedAccuracy", "Accuracy", "n")},
               "MCC_ci95_subject_bootstrap": [lo, hi]}
        ps = g.groupby("subject").apply(lambda d: matthews_corrcoef(d["y"], d["pred"]), include_groups=False)
        s["per_subject_mcc"][f"{scheme}|{fs}|{m}"] = ps.round(6).to_dict()
        row["MCC_subject_mean"], row["MCC_subject_sd"] = float(ps.mean()), float(ps.std(ddof=1))
        s["pooled"].append(row)
    # LOSO reference inside PhysioNet: paired Wilcoxon over subjects, as on WESAD
    for m in LOSO_MODELS:
        per = {k.split("|")[1]: pd.Series(v) for k, v in s["per_subject_mcc"].items()
               if k.startswith("physionet_loso|") and k.endswith("|" + m)}
        if len(per) > 1:
            subj = sorted(set.intersection(*[set(v.index) for v in per.values()]))
            per = {k: v.loc[subj].to_numpy() for k, v in per.items()}
            s["wilcoxon_physionet_loso"][m] = {ref: paired_wilcoxon_holm(per, ref)
                                               for ref in ("P0_position", "F3_classic_all") if ref in per}
    # cross-dataset: McNemar (predictions) and DeLong (AUC) on the same test windows
    for scheme in CROSS:
        for m in ALL_MODELS:
            g = preds[(preds["scheme"] == scheme) & (preds["model"] == m)]
            by = {fs: d.sort_values("row") for fs, d in g.groupby("feature_set")}
            res = {}
            for a, b in COMPARISONS:
                if a in by and b in by:
                    y = by[a]["y"].to_numpy()
                    res[f"{a} vs {b}"] = {
                        "MCC_a": matthews_corrcoef(y, by[a]["pred"]), "MCC_b": matthews_corrcoef(y, by[b]["pred"]),
                        "mcnemar": mcnemar_test(y, by[a]["pred"].to_numpy(), by[b]["pred"].to_numpy()),
                        "delong": delong_test(y, by[a]["score"].to_numpy(), by[b]["score"].to_numpy())}
            if res:
                hm = holm({k: v["mcnemar"]["p"] for k, v in res.items()})
                hd = holm({k: v["delong"]["p"] for k, v in res.items()})
                for k, v in res.items():
                    v["mcnemar"]["p_holm"], v["delong"]["p_holm"] = hm[k], hd[k]
                    s["paired_tests"].append({"scheme": scheme, "model": m, "comparison": k, **v})
    return s


CROSS_MODELS = ALL_MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--physionet-root", default=str(ROOT / "data/raw/physionet_wearable"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--embedding-wesad", action="append", default=[], help="NAME=path.csv")
    ap.add_argument("--embedding-physionet", action="append", default=[], help="NAME=path.csv")
    ap.add_argument("--schemes", nargs="+", default=CROSS + ["physionet_loso"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--features-only", action="store_true", help="build the PhysioNet feature cache and stop")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    pn = physionet_table(args.physionet_root, cache / "physionet_binary_w60_s30.csv", 60.0, 30.0, args.rebuild)
    if args.features_only:
        return
    wesad_cache = cache / "wesad_binary_w60_s30.csv"
    if not wesad_cache.exists():
        raise SystemExit(f"{wesad_cache} missing: run the WESAD binary experiment first")
    data = {"wesad": pd.read_csv(wesad_cache), "physionet": pn}
    emb_w = dict(e.split("=", 1) for e in args.embedding_wesad)
    emb_p = dict(e.split("=", 1) for e in args.embedding_physionet)
    if set(emb_w) != set(emb_p):
        raise SystemExit("give the same embedding names for both datasets")
    sets, tags = {}, {}
    for name, emb in (("wesad", emb_w), ("physionet", emb_p)):
        fsets, t = feature_matrices(data[name], emb)
        sets[name] = {k: v.to_numpy(float) for k, v in fsets.items()}
        for k, v in fsets.items():       # same columns in the same order in both datasets
            tags.setdefault(k, []).append(t[k])
            if name == "physionet" and list(v.columns) != cols[k]:
                raise SystemExit(f"{k}: feature columns differ between datasets")
        if name == "wesad":
            cols = {k: list(v.columns) for k, v in fsets.items()}
    tags = {k: v[0] if v[0] == v[-1] else f"{v[0]}+{v[-1].rsplit('-', 1)[-1]}" for k, v in tags.items()}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = run_all(data, sets, tags, args, out / "checkpoints" / "exp2_cross_dataset")
    summary = summarise(preds, args.n_boot)
    stem = "exp2_cross_dataset"
    preds.to_csv(out / f"{stem}_predictions.csv.gz", index=False)
    pd.DataFrame(summary["pooled"]).to_csv(out / f"{stem}_summary.csv", index=False)
    import neurokit2 as nk
    import sklearn
    import xgboost
    protocol = ROOT / "PROTOCOL.md"
    summary["meta"] = {
        "win_s": 60.0, "step_s": 30.0, "schemes": args.schemes, "models": args.models,
        "n_windows": {k: int(len(v)) for k, v in data.items()},
        "n_subjects": {k: int(v["subject"].nunique()) for k, v in data.items()},
        "class_counts": {k: {int(a): int(b) for a, b in v["y"].value_counts().items()} for k, v in data.items()},
        "feature_sets": list(sets["wesad"]), "embeddings": {"wesad": emb_w, "physionet": emb_p},
        "checkpoint_tags": tags,
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__, "neurokit2": nk.__version__,
        "note": "WESAD feature cache and WESAD embeddings were computed on Colab; PhysioNet ones here",
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / f"{stem}.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    log(f"wrote {out / stem}.json")


if __name__ == "__main__":
    main()
