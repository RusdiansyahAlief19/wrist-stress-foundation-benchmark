"""Statistical tests for comparing two classifiers.

- delong_test      : paired DeLong test for two correlated ROC AUCs (Sun & Xu 2014 fast algorithm)
- mcnemar_test     : McNemar test on paired predictions (exact binomial when discordant < 25)
- bootstrap_ci     : percentile bootstrap confidence interval of a metric on a test set
- subject_bootstrap_ci : bootstrap CI that resamples subjects (not windows), for LOSO results
- paired_wilcoxon_holm : paired Wilcoxon per subject for several comparisons, Holm-corrected
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """Two-sided DeLong test, H0: AUC(s1) == AUC(s2) on the same samples."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    m, n = len(pos), len(neg)
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.r_[s[pos], s[neg]])
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    v10, v01 = np.array(v10), np.array(v01)
    cov = np.cov(v10) / m + np.cov(v01) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "z": 0.0, "p": 1.0}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def mcnemar_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """H0: both classifiers have the same error rate on these samples."""
    c1, c2 = (np.asarray(p1) == y), (np.asarray(p2) == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())   # only-1-correct, only-2-correct
    if b + c < 25:
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        stat = None
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p = stats.chi2.sf(stat, 1)
    return {"only_1_correct": b, "only_2_correct": c, "chi2": stat, "p": float(p)}


def bootstrap_ci(metric, y, *preds, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Percentile CI of metric(y, *preds). Returns (point, low, high)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    preds = [np.asarray(p) for p in preds]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals.append(metric(y[idx], *[p[idx] for p in preds]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, *preds)), float(lo), float(hi)


def subject_bootstrap_ci(metric, y, pred, groups, n_boot: int = 1000, seed: int = 42,
                         alpha: float = 0.05):
    """Percentile CI of metric(y, pred) where whole subjects are resampled with replacement.

    Windows of one subject are correlated, so resampling windows gives CIs that are too narrow.
    Returns (point, low, high)."""
    rng = np.random.default_rng(seed)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    subjects = np.unique(groups)
    idx_by_subject = {s: np.where(groups == s)[0] for s in subjects}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        idx = np.concatenate([idx_by_subject[s] for s in pick])
        vals.append(metric(y[idx], pred[idx]))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, pred)), float(lo), float(hi)


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (dict name -> p)."""
    names = sorted(pvalues, key=pvalues.get)
    m, running, out = len(names), 0.0, {}
    for i, n in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[n]))
        out[n] = running
    return out


def paired_wilcoxon_holm(per_subject: dict, reference: str) -> dict:
    """per_subject: name -> array of a metric per subject (same subject order for all).

    Compares every representation with `reference` using a two-sided paired Wilcoxon test,
    then Holm-corrects across the comparisons."""
    ref = np.asarray(per_subject[reference], float)
    raw, diffs = {}, {}
    for name, vals in per_subject.items():
        if name == reference:
            continue
        vals = np.asarray(vals, float)
        d = vals - ref
        diffs[name] = float(np.nanmean(d))
        ok = ~np.isnan(d)
        raw[name] = (float(stats.wilcoxon(vals[ok], ref[ok]).pvalue)
                     if ok.sum() > 0 and np.any(d[ok] != 0) else 1.0)
    adj = holm(raw) if raw else {}
    return {n: {"mean_diff_vs_" + reference: diffs[n], "p": raw[n], "p_holm": adj[n]} for n in raw}
