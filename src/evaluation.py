"""Classification metrics (adapted from the DBP project's evaluation.py).

Binary: 1 = stress, 0 = non-stress. Three-class: 0 baseline, 1 stress, 2 amusement.
Primary metric: MCC. Supporting: macro-F1, AUC, balanced accuracy."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """y_score: positive-class score (binary) or (n, k) class probabilities (multiclass)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(np.r_[y_true, y_pred])
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "BalancedAccuracy": balanced_accuracy_score(y_true, y_pred),
        "MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC": np.nan,
        "n": int(len(y_true)),
    }
    multiclass = (y_score is not None and np.ndim(y_score) == 2) or len(labels) > 2
    if y_score is not None and len(np.unique(y_true)) > 1:
        try:
            if multiclass:
                out["AUC"] = roc_auc_score(y_true, y_score, multi_class="ovr", average="macro",
                                           labels=np.arange(np.shape(y_score)[1]))
            else:
                out["AUC"] = roc_auc_score(y_true, y_score)
        except ValueError:
            pass
    if not multiclass:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out.update({"Precision": precision_score(y_true, y_pred, zero_division=0),
                    "Recall": recall_score(y_true, y_pred, zero_division=0),
                    "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
                    "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)})
    return out


def class_scores(clf, X, n_classes: int):
    """Positive-class score (binary) or class-score matrix (multiclass)."""
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
        return p[:, 1] if n_classes == 2 else p
    d = clf.decision_function(X)             # SVM without probability calibration
    if n_classes == 2:
        return d
    e = np.exp(d - d.max(axis=1, keepdims=True))   # softmax so rows sum to 1 for multiclass AUC
    return e / e.sum(axis=1, keepdims=True)
