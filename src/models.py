"""Four classifiers + hyperparameter grids (adapted from the DBP project's models.py).

Every model is a Pipeline(imputer -> scaler -> clf), so imputation and scaling are fitted only on the
training subjects of each fold (no leakage of test-subject statistics)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

STOCHASTIC = {"RandomForest", "XGBoost"}   # re-run with several seeds


def _pipe(clf):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("clf", clf)])


def build_models(seed: int = 42, n_jobs: int = -1):
    return {
        "LogisticRegression": _pipe(LogisticRegression(C=1.0, max_iter=5000,
                                                       class_weight="balanced")),
        "SVM": _pipe(SVC(kernel="rbf", C=1.0, gamma="scale",
                         class_weight="balanced", random_state=seed)),
        "RandomForest": _pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                     n_jobs=n_jobs, random_state=seed)),
        "XGBoost": _pipe(XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                       subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                       n_jobs=n_jobs, random_state=seed, verbosity=0)),
    }


PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.1, 1, 10]},
    "SVM": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 1e-2, 1e-3]},
    "RandomForest": {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 5]},
    "XGBoost": {"clf__max_depth": [3, 6], "clf__learning_rate": [0.05, 0.1]},
}
