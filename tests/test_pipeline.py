import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from features import hrv_features, position_features, signal_features  # noqa: E402
from stats_tests import holm, subject_bootstrap_ci  # noqa: E402
from synthetic_wesad import make_dataset  # noqa: E402
from wesad import load_all  # noqa: E402
from windows import build_window_table  # noqa: E402


@pytest.fixture(scope="module")
def recs(tmp_path_factory):
    root = tmp_path_factory.mktemp("wesad")
    subjects = make_dataset(root, subjects=(2, 3))
    return load_all(root, subjects)


def test_windows_stay_inside_one_condition(recs):
    w = build_window_table(recs, "binary", 60, 30)
    for _, r in w.iterrows():
        rec = next(x for x in recs if x.subject == r["subject"])
        lab = rec.label[int(r["t_start"] * 700):int(r["t_end"] * 700)]
        assert np.all(lab == r["condition"])
    assert set(w["condition"]) == {1, 2, 3}          # meditation and transients dropped
    assert set(w["y"]) == {0, 1}


def test_protocol_order_detected(recs):
    assert {r.condition_order() for r in recs} == {"stress_first", "amusement_first"}


def test_three_class_labels(recs):
    w = build_window_table(recs, "three_class", 60, 60)
    assert set(w["y"]) == {0, 1, 2}
    # step 60 -> no overlap
    for _, g in w.groupby(["subject", "condition"]):
        assert np.all(np.diff(g["t_start"]) >= 60 - 1e-9)


def test_hrv_known_series():
    rr = np.array([800, 810, 790, 805, 795, 800, 820, 780, 800, 810, 790, 800] * 5, float)
    f = hrv_features(rr)
    assert abs(f["NN_mean"] - rr.mean()) < 1e-9
    assert abs(f["HR_mean"] - np.mean(60000 / rr)) < 1e-9
    assert f["RMSSD"] > 0 and f["SD1"] > 0


def test_signal_features_separate_stress(recs):
    w = build_window_table(recs, "binary", 60, 30)
    f = signal_features(recs, w, eda_method="highpass")
    assert f.shape[0] == len(w)
    hr = f["HR_mean"].groupby(w["y"]).mean()
    assert hr[1] > hr[0] + 15                       # synthetic stress HR is ~96 vs ~69 bpm
    pos = position_features(w)
    assert (pos["elapsed_frac"].between(0, 1)).all()


def test_subject_bootstrap_and_holm():
    from sklearn.metrics import accuracy_score
    y = np.array([0, 1] * 50)
    g = np.repeat(np.arange(10), 10)
    point, lo, hi = subject_bootstrap_ci(accuracy_score, y, y, g, n_boot=50)
    assert point == lo == hi == 1.0
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)
