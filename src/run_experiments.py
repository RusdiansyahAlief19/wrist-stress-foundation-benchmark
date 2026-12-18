"""Experiments on WESAD wrist signals. Every number in the paper is copied from the files this writes.

Steps
  features  : cut windows and compute hand-crafted + position-only features (cached to data/processed)
  evaluate  : LOSO (main) and random window split (leakage audit), nested tuning, all feature sets
  stats     : per-subject MCC, subject-bootstrap CI, Wilcoxon-Holm vs P0 and vs F3, leakage gap

Usage
  python src/run_experiments.py --wesad-root data/raw/WESAD --task binary
  python src/run_experiments.py --wesad-root data/raw/WESAD --task three_class
  python src/run_experiments.py ... --embedding E1_papagei=data/processed/emb_papagei_binary.csv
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
from sklearn.model_selection import (GridSearchCV, GroupKFold, LeaveOneGroupOut,
                                     StratifiedKFold)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import class_scores, compute_metrics  # noqa: E402
from features import FEATURE_SETS, position_features, select, signal_features  # noqa: E402
from models import PARAM_GRIDS, STOCHASTIC, build_models  # noqa: E402
from stats_tests import paired_wilcoxon_holm, subject_bootstrap_ci  # noqa: E402
from windows import build_window_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = ["subject", "t_start"]


def log(msg: str):
    print(time.strftime("[%H:%M:%S] "), msg, flush=True)


# ------------------------------------------------------------------ features
def load_or_build_features(args) -> pd.DataFrame:
    cache = Path(args.cache_dir) / f"wesad_{args.task}_w{int(args.win)}_s{int(args.step)}.csv"
    if cache.exists() and not args.rebuild:
        log(f"features from cache {cache}")
        return pd.read_csv(cache)
    from wesad import SUBJECTS, load_all
    subjects = SUBJECTS if args.subjects is None else args.subjects
    log(f"loading {len(subjects)} subjects from {args.wesad_root}")
    recs = load_all(args.wesad_root, subjects)
    win = build_window_table(recs, args.task, args.win, args.step)
    log(f"{len(win)} windows; class counts {win['y'].value_counts().sort_index().to_dict()}")
    t0 = time.time()
    sig = signal_features(recs, win, eda_method=args.eda_method)
    log(f"signal features in {time.time() - t0:.0f} s")
    table = pd.concat([win, position_features(win), sig], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")   # write then rename, so a dropped Drive leaves no half file
    table.to_csv(tmp, index=False)
    tmp.replace(cache)
    return table


def _join_key(df: pd.DataFrame) -> pd.DataFrame:
    # window start times are multiples of 1/700 s; round to 1 ms so text round-trips match
    return pd.DataFrame({"subject": df["subject"].astype(str),
                         "t_ms": np.round(df["t_start"].astype(float) * 1000).astype(np.int64)})


def feature_matrices(table: pd.DataFrame, embeddings: dict):
    """Returns (feature sets, checkpoint tags). An embedding set's tag holds a hash of its file,
    so checkpoints made from a different embedding file are never reused."""
    sets = {name: select(table, groups) for name, groups in FEATURE_SETS.items()}
    tags = {name: name for name in sets}
    for name, path in embeddings.items():
        emb = pd.read_csv(path)
        cols = [c for c in emb.columns if c not in KEY]
        left = _join_key(table)
        right = pd.concat([_join_key(emb), emb[cols]], axis=1)
        merged = left.merge(right, on=["subject", "t_ms"], how="left", validate="one_to_one")
        missing = int(merged[cols].isna().all(axis=1).sum())
        if missing:
            raise SystemExit(f"ERROR {name}: {missing} of {len(table)} windows have no embedding "
                             f"in {path}. Re-extract the embeddings for this window table.")
        sets[name] = merged[cols].set_axis(table.index)
        sets[f"C_{name}+F3"] = pd.concat([sets["F3_classic_all"], sets[name]], axis=1)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]
        tags[name] = f"{name}-{digest}"
        tags[f"C_{name}+F3"] = f"C_{name}+F3-{digest}"
    return sets, tags


# ------------------------------------------------------------------ evaluation
def splits(scheme: str, y, groups, seed: int):
    if scheme == "loso":
        return list(LeaveOneGroupOut().split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def inner_cv(scheme: str, seed: int, n_train_subjects: int):
    # LOSO: tune on training subjects only, folds split by subject.
    # random: the naive practice being audited, folds split by window.
    if scheme == "loso":
        return GroupKFold(n_splits=min(5, n_train_subjects))
    return StratifiedKFold(3, shuffle=True, random_state=seed)


def run_one(X, y, groups, model, grid, scheme, seed, n_classes, n_jobs):
    rows = []
    for fold, (tr, te) in enumerate(splits(scheme, y, groups, seed)):
        gs = GridSearchCV(clone(model), grid, scoring="matthews_corrcoef",
                          cv=inner_cv(scheme, seed, len(np.unique(groups[tr]))), n_jobs=n_jobs, error_score="raise")
        fit_kw = {"groups": groups[tr]} if scheme == "loso" else {}
        gs.fit(X[tr], y[tr], **fit_kw)
        pred = gs.predict(X[te])
        score = class_scores(gs.best_estimator_, X[te], n_classes)
        for i, idx in enumerate(te):
            r = {"row": int(idx), "fold": fold, "y": int(y[idx]), "pred": int(pred[i]),
                 "best_params": json.dumps(gs.best_params_)}
            if n_classes == 2:
                r["score"] = float(score[i])
            else:
                for k in range(n_classes):
                    r[f"p{k}"] = float(score[i, k])
            rows.append(r)
    return pd.DataFrame(rows)


def evaluate(table, sets, tags, args, ckpt_dir: Path) -> pd.DataFrame:
    """Each (scheme, feature set, model, seed) run is saved as soon as it finishes, so an
    interrupted session resumes from the last finished run instead of starting over."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    y = table["y"].to_numpy()
    groups = table["subject"].to_numpy()
    n_classes = len(np.unique(y))
    out = []
    for scheme in args.schemes:
        for fs_name, Xdf in sets.items():
            X = Xdf.to_numpy(float)
            for m_name in args.models:
                seeds = args.seeds if m_name in STOCHASTIC else args.seeds[:1]
                for seed in seeds:
                    ckpt = ckpt_dir / f"{scheme}__{tags[fs_name]}__{m_name}__seed{seed}.csv.gz"
                    t0 = time.time()
                    if ckpt.exists():
                        pr = pd.read_csv(ckpt)
                        status = "resumed"
                    else:
                        model = build_models(seed=seed, n_jobs=1)[m_name]
                        pr = run_one(X, y, groups, model, PARAM_GRIDS[m_name], scheme, seed,
                                     n_classes, args.n_jobs)
                        pr = pr.assign(scheme=scheme, feature_set=fs_name, model=m_name,
                                       seed=seed)
                        tmp = ckpt.with_name(ckpt.name + ".tmp")
                        pr.to_csv(tmp, index=False, compression="gzip")
                        tmp.replace(ckpt)
                        status = f"{time.time() - t0:.0f} s"
                    out.append(pr)
                    mcc = matthews_corrcoef(pr["y"], pr["pred"])
                    log(f"{scheme:6s} {fs_name:22s} {m_name:18s} seed={seed} "
                        f"MCC={mcc:.3f} ({status})")
    preds = pd.concat(out, ignore_index=True)
    meta = table[["subject", "condition", "order", "t_start"]].reset_index(drop=True)
    return preds.join(meta, on="row")


# ------------------------------------------------------------------ statistics
def _score_arg(df, n_classes):
    return df["score"].to_numpy() if n_classes == 2 else df[[f"p{k}" for k in range(n_classes)]].to_numpy()


def summarise(preds: pd.DataFrame, args) -> dict:
    n_classes = preds["y"].nunique()
    summary = {"pooled": [], "per_subject_mcc": {}, "wilcoxon": {}, "leakage_gap": [],
               "by_protocol_order": []}
    keys = ["scheme", "feature_set", "model"]
    for (scheme, fs, m), g in preds.groupby(keys):
        per_seed = [compute_metrics(s["y"], s["pred"], _score_arg(s, n_classes))
                    for _, s in g.groupby("seed")]
        row = {"scheme": scheme, "feature_set": fs, "model": m, "n_seeds": len(per_seed)}
        for k in ("MCC", "MacroF1", "AUC", "BalancedAccuracy", "Accuracy"):
            vals = np.array([p[k] for p in per_seed], float)
            row[k] = float(np.nanmean(vals))
            row[k + "_seed_sd"] = float(np.nanstd(vals)) if len(vals) > 1 else 0.0
        if scheme == "loso":
            s0 = g[g["seed"] == g["seed"].min()]
            _, lo, hi = subject_bootstrap_ci(matthews_corrcoef, s0["y"], s0["pred"], s0["subject"],
                                             n_boot=args.n_boot)
            row["MCC_ci95_subject_bootstrap"] = [lo, hi]
            ps = (g.groupby(["seed", "subject"]).apply(lambda d: matthews_corrcoef(d["y"], d["pred"]),
                                                       include_groups=False)
                  .groupby("subject").mean())
            summary["per_subject_mcc"][f"{fs}|{m}"] = ps.round(6).to_dict()
            row["MCC_subject_mean"] = float(ps.mean())
            row["MCC_subject_sd"] = float(ps.std(ddof=1))
            for order, go in g.groupby("order"):
                summary["by_protocol_order"].append(
                    {"feature_set": fs, "model": m, "order": order,
                     "n_subjects": int(go["subject"].nunique()),
                     "MCC": float(np.mean([matthews_corrcoef(s["y"], s["pred"])
                                           for _, s in go.groupby("seed")]))})
        summary["pooled"].append(row)

    pooled = pd.DataFrame(summary["pooled"])
    if {"loso", "random"} <= set(pooled["scheme"]):
        piv = pooled.pivot_table(index=["feature_set", "model"], columns="scheme", values="MCC")
        for (fs, m), r in piv.iterrows():
            summary["leakage_gap"].append({"feature_set": fs, "model": m, "MCC_random": r["random"],
                                           "MCC_loso": r["loso"],
                                           "gap": float(r["random"] - r["loso"])})

    ps = summary["per_subject_mcc"]
    for m in args.models:
        per = {k.split("|")[0]: pd.Series(v) for k, v in ps.items() if k.endswith("|" + m)}
        if len(per) < 2:
            continue
        subj = sorted(set.intersection(*[set(s.index) for s in per.values()]))
        per = {k: v.loc[subj].to_numpy() for k, v in per.items()}
        summary["wilcoxon"][m] = {ref: paired_wilcoxon_holm(per, ref)
                                  for ref in ("P0_position", "F3_classic_all") if ref in per}
    return summary


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wesad-root", default=str(ROOT / "data/raw/WESAD"))
    ap.add_argument("--task", choices=["binary", "three_class"], default="binary")
    ap.add_argument("--win", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=30.0)
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--eda-method", default="cvxeda")
    ap.add_argument("--schemes", nargs="+", default=["loso", "random"])
    ap.add_argument("--models", nargs="+",
                    default=["LogisticRegression", "SVM", "RandomForest", "XGBoost"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--embedding", action="append", default=[],
                    help="NAME=path.csv with columns subject,t_start,<embedding dims>")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    table = load_or_build_features(args)
    embeddings = dict(e.split("=", 1) for e in args.embedding)
    sets, tags = feature_matrices(table, embeddings)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"exp1_{args.task}_w{int(args.win)}_s{int(args.step)}{args.tag}"
    # checkpoints are shared between tags for the same task/window: a run is identified by
    # scheme, feature set, model and seed, and its predictions do not depend on other sets
    ckpt_dir = out / "checkpoints" / f"exp1_{args.task}_w{int(args.win)}_s{int(args.step)}"
    preds = evaluate(table, sets, tags, args, ckpt_dir)
    summary = summarise(preds, args)

    preds.to_csv(out / f"{stem}_predictions.csv.gz", index=False)
    pd.DataFrame(summary["pooled"]).to_csv(out / f"{stem}_summary.csv", index=False)
    protocol = ROOT / "PROTOCOL.md"
    import sklearn
    import xgboost
    summary["meta"] = {
        "task": args.task, "win_s": args.win, "step_s": args.step, "eda_method": args.eda_method,
        "n_windows": int(len(table)), "n_subjects": int(table["subject"].nunique()),
        "class_counts": {int(k): int(v) for k, v in table["y"].value_counts().items()},
        "seeds": args.seeds, "models": args.models, "schemes": args.schemes,
        "feature_sets": list(sets), "embeddings": embeddings, "checkpoint_tags": tags,
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest() if protocol.exists() else None,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / f"{stem}.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    log(f"wrote {out / stem}.json")


if __name__ == "__main__":
    main()
